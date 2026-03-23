"""
Black-Scholes DQN Agent

This agent implements a value function parameterization inspired by the 
Black-Scholes formula. The key idea is to use the BS formula as a structural
prior for learning threshold-aware value functions.

The agent learns:
1. Q(s, a): Standard Q-function
2. U(s, a; K, H): Threshold-aware value function using BS parameterization

where U(s, a; K, H) = E[(G_t^{(H)} - K)^+ | s_t, a_t]

Training uses the TD-style update:
y_t = gamma * max_a' U(s', a'; (K - r) / gamma, H - 1)  for H > 0 and non-terminal
y_t = (-K)^+                                             for H = 0 or terminal state
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import os
import sys

file_dir = os.path.dirname(__file__)
sys.path.append(file_dir)
from FunctionApproximator import FunctionApproximator
from network.dqn_network import QNetwork, create_qnn
from network.bs_network import QNetworkWithBS, create_bs_qnn
from network.operations import compute_q_acted, soft_update, hard_update
from Agent import Agent


class BSDQN(FunctionApproximator):
    """
    Black-Scholes DQN: Combines standard Q-learning with BS-style value parameterization.
    Always uses target network for stability.
    """
    
    def __init__(self, params):
        super(BSDQN, self).__init__(params)
        
        self.use_tanh = self.usetanh == 1
        self.statescale = params['statescale']
        
        # Set device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Discount factor - MUST be set before creating networks
        self.gamma = params.get('gamma', 0.99)
        
        # BS-specific parameters
        self.bs_h1 = params.get('bs_h1', 64)
        self.bs_h2 = params.get('bs_h2', 64)
        self.max_log_scale = params.get('max_log_scale', 1.0)
        self.max_r_delta = params.get('max_r_delta', 0.5)
        # Note: base_r is derived from gamma inside the BS encoder
        self.residual_scale = params.get('residual_scale', 1.0)
        self.sigma_min = params.get('sigma_min', 0.01)
        self.sigma_max = params.get('sigma_max', 5.0)
        self.max_K_delta = params.get('max_K_delta', 10.0)  # Bounded additive adjustment for K
        
        # Horizon and threshold sampling ranges
        self.max_horizon = params.get('max_horizon', 200)  # Max H to sample
        self.min_horizon = params.get('min_horizon', 1)
        self.K_min = params.get('K_min', -10.0)  # Min threshold
        self.K_max = params.get('K_max', 10.0)   # Max threshold
        
        # Training mode: 'stop_grad' or 'backprop'
        # stop_grad: Q gradients are stopped when updating U
        # backprop: U loss backpropagates into Q network
        self.u_train_mode = params.get('u_train_mode', 'stop_grad')
        
        # Action selection mode: 'u_greedy', 'q_greedy', or 'combined'
        # u_greedy: Use U with large H, low K for action selection
        # q_greedy: Use Q only (U is auxiliary)
        # combined: Use both Q and U
        self.action_mode = params.get('action_mode', 'q_greedy')
        self.action_H = params.get('action_H', 100)  # H for action selection
        self.action_K = params.get('action_K', -100.0)  # K for action selection (very low)
        
        # Learning rate for U network
        # self.u_learning_rate = params.get('u_learning_rate', self.learning_rate)
        
        # Loss weighting
        self.u_loss_weight = params.get('u_loss_weight', 1.0)
        
        # Create combined Q + BS network
        self.network = create_bs_qnn(
            self.stateDim, self.actionDim, self.n_h1, self.n_h2,
            self.use_tanh, self.device,
            self.bs_h1, self.bs_h2, self.max_log_scale, self.max_r_delta,
            self.gamma, self.residual_scale, self.sigma_min, self.sigma_max,
            self.max_K_delta
        )
        
        # Target network (always used)
        self.target_network = create_bs_qnn(
            self.stateDim, self.actionDim, self.n_h1, self.n_h2,
            self.use_tanh, self.device,
            self.bs_h1, self.bs_h2, self.max_log_scale, self.max_r_delta,
            self.gamma, self.residual_scale, self.sigma_min, self.sigma_max,
            self.max_K_delta
        )
        
        # Copy weights to target
        hard_update(self.target_network, self.network)
        
        # Single optimizer for all parameters
        # If stop_grad mode, we detach Q when passing to U (handled in train())
        self.optimizer = optim.Adam(self.network.parameters(), lr=self.learning_rate)
    
    def compute_Qtarget(self, sp, r, gamma):
        """Compute Q-target using target network."""
        with torch.no_grad():
            sp_tensor = torch.FloatTensor(sp).to(self.device)
            q_values = self.target_network.forward_q(sp_tensor)
            max_q = torch.max(q_values, dim=1)[0].cpu().numpy()
        qtarget = r + gamma * max_q
        return qtarget
    
    def compute_Utarget(self, sp, r, gamma, K, H):
        """
        Compute U-target using target network.
        
        For non-terminal (gamma > 0) and H > 0:
            y_t = gamma * max_a' U(s', a'; (K - r) / gamma, H - 1)
        
        For terminal (gamma = 0) or H = 0:
            y_t = max(0, -K)
        
        This is because at terminal or with no remaining horizon, the expected
        truncated return is 0, so U = E[(0 - K)^+] = max(0, -K).
        """
        batch_size = sp.shape[0]
        
        with torch.no_grad():
            sp_tensor = torch.FloatTensor(sp).to(self.device)
            K_tensor = torch.FloatTensor(K).to(self.device)
            gamma_tensor = torch.FloatTensor(gamma).to(self.device)
            
            # Bootstrap only when BOTH H > 0 AND gamma > 0 (non-terminal)
            # Otherwise, no more rewards can be collected
            bootstrap_mask = ((H > 0) & (gamma > 0)).astype(np.float32)
            bootstrap_mask_tensor = torch.FloatTensor(bootstrap_mask).to(self.device)
            
            # Terminal/base case: target is max(0, -K)
            terminal_targets = F.relu(-K_tensor)
            
            # Bootstrap case: H > 0 and non-terminal
            # K' = (K - r) / gamma, H' = H - 1
            # Only compute for non-terminal transitions (gamma > 0)
            safe_gamma = np.where(gamma > 0, gamma, 1.0)  # Avoid division by zero
            K_next = (K - r) / safe_gamma
            H_next = np.maximum(H - 1, 0)
            
            K_next_tensor = torch.FloatTensor(K_next).to(self.device)
            H_next_tensor = torch.FloatTensor(H_next).to(self.device)
            
            # Get Q values for computing U (from target network)
            Q_all = self.target_network.forward_q(sp_tensor)
            
            # Compute U for all actions using target network
            U_all = self.target_network.forward_u_all(sp_tensor, K_next_tensor, H_next_tensor, Q_all)
            
            # Max over actions
            max_U = torch.max(U_all, dim=1)[0]
            
            # Bootstrap targets: gamma * max U
            bootstrap_targets = gamma_tensor * max_U
            
            # Combine: use bootstrap when H > 0 and non-terminal, else use terminal target
            targets = bootstrap_mask_tensor * bootstrap_targets + (1 - bootstrap_mask_tensor) * terminal_targets
        
        return targets.cpu().numpy()
    
    def take_action(self, state):
        """Select action based on configured action mode."""
        if len(state.shape) < 2:
            state = state[None, :]
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state / self.statescale).to(self.device)
            
            if self.action_mode == 'q_greedy':
                # Use Q only
                q_values = self.network.forward_q(state_tensor)
                act = torch.argmax(q_values, dim=1).cpu().numpy()
            
            elif self.action_mode == 'u_greedy':
                # Use U with large H and very low K (to approximate continuation value)
                batch_size = state_tensor.shape[0]
                K_tensor = torch.full((batch_size,), self.action_K, device=self.device)
                H_tensor = torch.full((batch_size,), self.action_H, device=self.device)
                
                Q_all = self.network.forward_q(state_tensor)
                U_all = self.network.forward_u_all(state_tensor, K_tensor, H_tensor, Q_all)
                act = torch.argmax(U_all, dim=1).cpu().numpy()
            
            elif self.action_mode == 'combined':
                # Combine Q and U (simple average)
                batch_size = state_tensor.shape[0]
                q_values = self.network.forward_q(state_tensor)
                K_tensor = torch.full((batch_size,), self.action_K, device=self.device)
                H_tensor = torch.full((batch_size,), self.action_H, device=self.device)
                U_all = self.network.forward_u_all(state_tensor, K_tensor, H_tensor, q_values)
                
                combined = q_values + U_all
                act = torch.argmax(combined, dim=1).cpu().numpy()
            else:
                # Default to Q greedy
                q_values = self.network.forward_q(state_tensor)
                act = torch.argmax(q_values, dim=1).cpu().numpy()
        
        return act[0]
    
    def sample_K_H(self, batch_size):
        """
        Sample K and H values for training.
        Each transition in the batch gets its own (K, H) pair.
        """
        # Sample K uniformly in [K_min, K_max]
        K = np.random.uniform(self.K_min, self.K_max, batch_size)
        
        # Sample H using log-uniform for better coverage of different timescales
        # This gives more weight to shorter horizons while still sampling long ones
        log_H = np.random.uniform(
            np.log(max((self.min_horizon),1)), 
            np.log(self.max_horizon), 
            batch_size
        )
        H = np.floor(np.exp(log_H)).astype(np.float32)
        H = np.clip(H, self.min_horizon, self.max_horizon)
        
        return K.astype(np.float32), H.astype(np.float32)
    
    def train(self, s, a, sp, r, gamma):
        """
        Train both Q and U networks together with combined loss.
        
        Combined loss = Q_loss + u_loss_weight * U_loss
        
        If stop_grad mode: Q is detached when passed to U (U loss doesn't affect Q weights)
        If backprop mode: U loss backpropagates through Q
        """
        batch_size = s.shape[0]
        
        # Prepare tensors
        s_tensor = torch.FloatTensor(s / self.statescale).to(self.device)
        a_tensor = torch.LongTensor(a).to(self.device)
        sp_scaled = sp / self.statescale
        r_scaled = r / self.reward_scale
        
        # ==================== Compute targets ====================
        qtarget = self.compute_Qtarget(sp_scaled, r_scaled, gamma)
        qtarget_tensor = torch.FloatTensor(qtarget).to(self.device)
        
        # Sample K, H for each transition in the batch
        K, H = self.sample_K_H(batch_size)
        utarget = self.compute_Utarget(sp_scaled, r_scaled, gamma, K, H)
        utarget_tensor = torch.FloatTensor(utarget).to(self.device)
        
        # Prepare action one-hot for U network
        action_onehot = torch.zeros(batch_size, self.actionDim, device=self.device)
        action_onehot.scatter_(1, a_tensor.unsqueeze(1), 1.0)
        K_tensor = torch.FloatTensor(K).to(self.device)
        H_tensor = torch.FloatTensor(H).to(self.device)
        
        # ==================== Compute Q values and loss ====================
        q_values = self.network.forward_q(s_tensor)
        q_acted = compute_q_acted(q_values, a_tensor, self.actionDim)
        q_loss = F.mse_loss(q_acted, qtarget_tensor)
        
        # ==================== Compute U values and loss ====================
        # For stop_grad mode: detach Q so U loss doesn't affect Q weights
        # For backprop mode: U loss backprops through Q
        if self.u_train_mode == 'stop_grad':
            q_for_u = q_acted.detach()
        else:
            q_for_u = q_acted
        
        u_pred = self.network.forward_u(s_tensor, action_onehot, q_for_u, K_tensor, H_tensor)
        u_loss = F.mse_loss(u_pred, utarget_tensor)
        
        # ==================== Combined loss and single update ====================
        total_loss = q_loss + self.u_loss_weight * u_loss
        
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        
        # ==================== Update target network ====================
        if self.update_count % self.update_target_frequency == 0:
            hard_update(self.target_network, self.network)
        self.update_count += 1
    
    def save_model(self, path):
        """Save model weights."""
        save_dict = {
            'network': self.network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict()
        }
        torch.save(save_dict, path)
    
    def load_model(self, path):
        """Load model weights."""
        checkpoint = torch.load(path)
        self.network.load_state_dict(checkpoint['network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])


class BSDQNAgent(Agent):
    """
    Agent wrapper for BSDQN.
    """
    
    def __init__(self, params):
        super(BSDQNAgent, self).__init__(params)
        
        # Create BSDQN function approximator
        self.agent_function = BSDQN(params)
    
    def custermized_log(self, logger):
        """Custom logging for BS-DQN specific metrics."""
        pass  # Can add BS-specific logging here if needed
    
    def take_action(self, state):
        """Take action with epsilon-greedy exploration."""
        if np.random.uniform(0.0, 1.0) < self.epsilon or not self.start_learning:
            action = np.random.randint(self.actionDim)
        else:
            action = self.agent_function.take_action(state)
        return action
    
    def update(self, s, a, sp, r, episodeEnd, info):
        """Update agent with new transition."""
        if self.notTrain:
            return
        
        gamma = self.gamma if not episodeEnd else 0.0
        self.linear_decay_epsilon()
        self.replaybuffer.add(s, a, sp, r, gamma)
        self.n_samples += 1
        
        if self.replaybuffer.getSize() >= self.warm_up_steps and \
           self.n_samples % self.trainFrequency == 0:
            self.start_learning = True
            
            for pn in range(self.planningSteps):
                bs, ba, bsp, br, bgamma = self.replaybuffer.sample_batch(self.batchSize)
                self.agent_function.train(bs, ba, bsp, br, bgamma)
