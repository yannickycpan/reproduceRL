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
from network.operations import compute_q_acted, soft_update, hard_update
from Agent import Agent
from sparseutils import get_grad_interferences


class DQN(FunctionApproximator):
    def __init__(self, params):
        super(DQN, self).__init__(params)

        self.use_tanh = self.usetanh == 1
        self.statescale = params['statescale']
        
        # Set device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if 'NoTarget' in self.agent_name:
            self.update_target_frequency = 1
            self.compute_Qtarget = self.compute_Qtarget_wotar
        else:
            self.compute_Qtarget = self.compute_Qtarget_wtar

        # Create Q-network and target Q-network
        self.q_network = create_qnn(self.stateDim, self.actionDim, self.n_h1, self.n_h2, 
                                    self.use_tanh, self.device)
        self.target_q_network = create_qnn(self.stateDim, self.actionDim, self.n_h1, self.n_h2, 
                                           self.use_tanh, self.device)
        
        # Copy weights to target network
        hard_update(self.target_q_network, self.q_network)
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)

    def compute_Qtarget_wtar(self, sp, r, gamma):
        """Compute Q-target with target network"""
        with torch.no_grad():
            sp_tensor = torch.FloatTensor(sp).to(self.device)
            q_values = self.target_q_network(sp_tensor)
            max_q = torch.max(q_values, dim=1)[0].cpu().numpy()
        qtarget = r + gamma * max_q
        return qtarget

    def compute_Qtarget_wotar(self, sp, r, gamma):
        """Compute Q-target without target network"""
        with torch.no_grad():
            sp_tensor = torch.FloatTensor(sp).to(self.device)
            q_values = self.q_network(sp_tensor)
            max_q = torch.max(q_values, dim=1)[0].cpu().numpy()
        qtarget = r + gamma * max_q
        return qtarget

    def take_action(self, state):
        if len(state.shape) < 2 or (self.use_atari_nn and len(state.shape) < 4):
            state = state[None, :]
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state / self.statescale).to(self.device)
            q_values = self.q_network(state_tensor)
            act = torch.argmax(q_values, dim=1).cpu().numpy()
        return act[0]

    def train(self, s, a, sp, r, gamma):
        qtarget = self.compute_Qtarget(sp / self.statescale, r / self.reward_scale, gamma)
        
        # Convert to tensors
        s_tensor = torch.FloatTensor(s / self.statescale).to(self.device)
        a_tensor = torch.LongTensor(a).to(self.device)
        qtarget_tensor = torch.FloatTensor(qtarget).to(self.device)
        
        # Forward pass
        q_values = self.q_network(s_tensor)
        q_acted = compute_q_acted(q_values, a_tensor, self.actionDim)
        
        # Compute loss and backprop
        loss = F.mse_loss(q_acted, qtarget_tensor)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        if self.update_count % self.update_target_frequency == 0 and 'NoTarget' not in self.agent_name:
            hard_update(self.target_q_network, self.q_network)
        self.update_count += 1

    def get_params_grad_interference(self, replaybuffer, batchSize):
        s, a, sp, r, g = replaybuffer.sample_batch(batchSize)
        vecs_all = []
        vecs_2nd = []
        qtarget = self.compute_Qtarget(sp / self.statescale, r / self.reward_scale, g)
        
        for i in range(s.shape[0]):
            s_tensor = torch.FloatTensor(s[[i], :] / self.statescale).to(self.device)
            a_tensor = torch.LongTensor(a[[i]]).to(self.device)
            qtarget_tensor = torch.FloatTensor(qtarget[[i]]).to(self.device)
            
            self.optimizer.zero_grad()
            q_values = self.q_network(s_tensor)
            q_acted = compute_q_acted(q_values, a_tensor, self.actionDim)
            loss = F.mse_loss(q_acted, qtarget_tensor)
            loss.backward()
            
            # Get flattened gradients
            grads = []
            for param in self.q_network.parameters():
                if param.grad is not None:
                    grads.append(param.grad.view(-1).cpu().numpy())
            vec_all = np.concatenate(grads)
            
            # Get 2nd layer gradients (fc2)
            vec_2nd = self.q_network.fc2.weight.grad.view(-1).cpu().numpy()
            
            vecs_all.append(vec_all)
            vecs_2nd.append(vec_2nd)
            
        vecs_all = np.vstack(vecs_all)
        vecs_2nd = np.vstack(vecs_2nd)
            # print('the shape is ========================= ', vecs_2nd.shape, vecs_all.shape)
        gradallparams_dict = get_grad_interferences(vecs_all)
        grad2ndparams_dict = get_grad_interferences(vecs_2nd, '2ndlayer')
        gradallparams_dict.update(grad2ndparams_dict)
        return gradallparams_dict
    
    def save_model(self, path):
        """Save model weights"""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_q_network': self.target_q_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }, path)
    
    def load_model(self, path):
        """Load model weights"""
        checkpoint = torch.load(path)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_q_network.load_state_dict(checkpoint['target_q_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])


class DQNAgent(Agent):
    def __init__(self, params):
        super(DQNAgent, self).__init__(params)

        '''init DQN'''
        self.agent_function = DQN(params)

    def custermized_log(self, logger):
        if 'GradDot' not in logger.logger_dict:
            for key in ['GradDot', 'NegGradDot', 'NegGradDotProp', 'InstanceGradSparse']:
                logger.logger_dict[key] = []
                logger.logger_dict[key + '2ndlayer'] = []
        if self.replaybuffer.getSize() >= self.batchSize:
            gradinfodict \
                = self.agent_function.get_params_grad_interference(self.replaybuffer, self.batchSize)
            for key in gradinfodict:
                logger.logger_dict[key].append(gradinfodict[key])
            # print(' the overlap and instance are :: ==================== ', gradinfodict)

    def take_action(self, state):
        if np.random.uniform(0.0, 1.0) < self.epsilon or not self.start_learning:
            action = np.random.randint(self.actionDim)
        else:
            action = self.agent_function.take_action(state)
        return action

    def update(self, s, a, sp, r, episodeEnd, info):
        if self.notTrain:
            return
        gamma = self.gamma if not episodeEnd else 0.0
        self.linear_decay_epsilon()
        self.replaybuffer.add(s, a, sp, r, gamma)
        self.n_samples += 1

        if self.replaybuffer.getSize() >= self.warm_up_steps and self.n_samples % self.trainFrequency == 0:
            self.start_learning = True

            for pn in range(self.planningSteps):
                bs, ba, bsp, br, bgamma = self.replaybuffer.sample_batch(self.batchSize)
                self.agent_function.train(bs, ba, bsp, br, bgamma)