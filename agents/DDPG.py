import os
import sys
file_dir = os.path.dirname(__file__)
sys.path.append(file_dir)
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from FunctionApproximator import FunctionApproximator
from network.actor_critic_network import ActorNetwork, CriticNetwork, soft_update, hard_update
from Agent import Agent


class DDPG(FunctionApproximator):
    def __init__(self, params):
        # NOTE the first assignment
        super(DDPG, self).__init__(params)
        # use the same setting as used in the paper
        self.actor_lr = params['alpha']
        self.critic_lr = params['critic_factor'] * params['alpha']
        self.use_tanh = self.usetanh == 1
        
        # Set device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if 'NoTarget' in self.agent_name:
            self.computeQtargets = self.computeQtargets_wotar
        else:
            self.computeQtargets = self.computeQtargets_wtar

        # Create actor networks
        self.actor = ActorNetwork(self.stateDim, self.actionDim, self.actionBound, 
                                  self.n_h1, self.n_h2, self.use_tanh).to(self.device)
        self.target_actor = ActorNetwork(self.stateDim, self.actionDim, self.actionBound, 
                                         self.n_h1, self.n_h2, self.use_tanh).to(self.device)
        
        # Create critic networks
        self.critic = CriticNetwork(self.stateDim, 1, self.actionDim, 
                                    self.n_h1, self.n_h2, self.use_tanh).to(self.device)
        self.target_critic = CriticNetwork(self.stateDim, 1, self.actionDim, 
                                           self.n_h1, self.n_h2, self.use_tanh).to(self.device)
        
        # Initialize target networks with same weights
        hard_update(self.target_actor, self.actor)
        hard_update(self.target_critic, self.critic)
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.critic_lr)

    def take_action(self, state):
        """Return an action to take for each state"""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action = self.actor(state_tensor)
        return action.cpu().numpy()[0]

    def computeQtargets_wtar(self, state_tp, reward, gamma):
        """Compute Q-targets with target networks"""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state_tp).to(self.device)
            target_actions = self.target_actor(state_tensor)
            qvalues = self.target_critic(state_tensor, target_actions)
        qtargets = reward + gamma * qvalues.squeeze().cpu().numpy()
        return qtargets

    def computeQtargets_wotar(self, state_tp, reward, gamma):
        """Compute Q-targets without target networks"""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state_tp).to(self.device)
            actions = self.actor(state_tensor)
            qvalues = self.critic(state_tensor, actions)
        qtargets = reward + gamma * qvalues.squeeze().cpu().numpy()
        return qtargets

    def train(self, state, action, state_tp, reward, gamma):
        qtargets = self.computeQtargets(state_tp, reward / self.reward_scale, gamma)
        
        if len(action.shape) < 2:
            action = action.reshape((-1, self.actionDim))
        
        # Convert to tensors
        state_tensor = torch.FloatTensor(state).to(self.device)
        action_tensor = torch.FloatTensor(action).to(self.device)
        qtargets_tensor = torch.FloatTensor(qtargets).to(self.device)
        
        # Update critic
        self.critic_optimizer.zero_grad()
        q_values = self.critic(state_tensor, action_tensor)
        critic_loss = F.mse_loss(q_values.squeeze(), qtargets_tensor)
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # Update actor
        self.actor_optimizer.zero_grad()
        actor_actions = self.actor(state_tensor)
        actor_loss = -self.critic(state_tensor, actor_actions).mean()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Soft update target networks
        if 'NoTarget' not in self.agent_name:
            soft_update(self.target_actor, self.actor, self.tau)
            soft_update(self.target_critic, self.critic, self.tau)
        
        return None
    
    def save_model(self, path):
        """Save model weights"""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'target_actor': self.target_actor.state_dict(),
            'target_critic': self.target_critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
        }, path)
    
    def load_model(self, path):
        """Load model weights"""
        checkpoint = torch.load(path)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.target_actor.load_state_dict(checkpoint['target_actor'])
        self.target_critic.load_state_dict(checkpoint['target_critic'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])


class DDPGAgent(Agent):
    def __init__(self, params):
        super(DDPGAgent, self).__init__(params)
        self.max_reward = 0.0
        self.n_episode = 0.
        self.noise_t = np.zeros(self.actionDim)

    def take_action(self, state):
        if not self.start_learning:
            return np.random.uniform(-self.actionBound, self.actionBound, self.actionDim)
        action = self.agent_function.take_action(state)
        self.noise_t += np.random.normal(0, 0.2, self.actionDim) - self.noise_t * 0.15
        action = action + self.noise_t
        return np.clip(action, -self.actionBound, self.actionBound)

    '''here we use and store option, not primal actions, so primal action is not directly used for training'''
    '''they passed a in this function is the primal action, not option'''
    def update(self, s, a, sp, r, episodeEnd, info):
        gamma = self.gamma if not episodeEnd else 0.0
        if episodeEnd:
            self.n_episode += 1.
        self.replaybuffer.add(s, a, sp, r, gamma)
        self.n_samples += 1
        if self.replaybuffer.getSize() >= self.warm_up_steps:
            self.start_learning = True
            for _ in range(self.planningSteps):
                bs, ba, bsp, br, bgamma = self.replaybuffer.sample_batch(self.batchSize)
                self.agent_function.train(bs, ba, bsp, br, bgamma)