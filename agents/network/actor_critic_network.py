import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ActorNetwork(nn.Module):
    """Actor network for DDPG - outputs continuous actions"""
    def __init__(self, n_input, n_output, bound, n_hidden1=400, n_hidden2=300, use_tanh=False):
        super(ActorNetwork, self).__init__()
        self.bound = bound
        self.activation = nn.Tanh() if use_tanh else nn.ReLU()
        
        self.fc1 = nn.Linear(n_input, n_hidden1)
        self.fc2 = nn.Linear(n_hidden1, n_hidden2)
        self.fc3 = nn.Linear(n_hidden2, n_output)
        
        # Initialize output layer with small weights
        nn.init.uniform_(self.fc3.weight, -0.003, 0.003)
        nn.init.uniform_(self.fc3.bias, -0.003, 0.003)
    
    def forward(self, x):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        action = self.bound * torch.tanh(self.fc3(x))
        return action


class CriticNetwork(nn.Module):
    """Critic network for DDPG - estimates Q(s,a)"""
    def __init__(self, n_input, n_output, action_dim, n_hidden1=400, n_hidden2=300, use_tanh=False):
        super(CriticNetwork, self).__init__()
        self.activation = nn.Tanh() if use_tanh else nn.ReLU()
        
        # State goes through first layer
        self.fc1 = nn.Linear(n_input, n_hidden1)
        # Action is concatenated with state hidden, then goes to second layer
        self.fc2 = nn.Linear(n_hidden1 + action_dim, n_hidden2)
        self.fc3 = nn.Linear(n_hidden2, n_output)
        
        # Initialize output layer with small weights
        nn.init.uniform_(self.fc3.weight, -0.003, 0.003)
        nn.init.uniform_(self.fc3.bias, -0.003, 0.003)
    
    def forward(self, state, action):
        state_hidden1 = self.activation(self.fc1(state))
        # Concatenate state hidden with action
        hidden1 = torch.cat([state_hidden1, action], dim=1)
        hidden2 = self.activation(self.fc2(hidden1))
        value = self.fc3(hidden2)
        return value


class CriticNetworkSparseByReg(nn.Module):
    """Critic network with sparsity regularization"""
    def __init__(self, n_input, n_output, action_dim, n_hidden1=400, n_hidden2=300, use_tanh=False, regtype=1):
        super(CriticNetworkSparseByReg, self).__init__()
        self.activation = nn.Tanh() if use_tanh else nn.ReLU()
        self.regtype = regtype
        
        self.fc1 = nn.Linear(n_input, n_hidden1)
        self.fc2 = nn.Linear(n_hidden1 + action_dim, n_hidden2)
        self.fc3 = nn.Linear(n_hidden2, n_output)
        
        nn.init.uniform_(self.fc3.weight, -0.003, 0.003)
        nn.init.uniform_(self.fc3.bias, -0.003, 0.003)
    
    def forward(self, state, action):
        state_hidden1 = self.activation(self.fc1(state))
        hidden1 = torch.cat([state_hidden1, action], dim=1)
        hidden2 = self.activation(self.fc2(hidden1))
        value = self.fc3(hidden2)
        
        # Compute phi loss for regularization
        if self.regtype == 1:
            phi_loss = torch.mean(torch.sum(torch.abs(hidden2), dim=1))
        else:
            phi_loss = torch.mean(torch.sum(hidden2 ** 2, dim=1))
        
        return value, phi_loss, hidden2


class CriticFTANetwork(nn.Module):
    """Critic network with FTA (Fuzzy Tile Activation)"""
    def __init__(self, n_input, n_output, action_dim, n_hidden1=400, n_hidden2=300, use_tanh=False, sparse_act_func=None):
        super(CriticFTANetwork, self).__init__()
        self.activation = nn.Tanh() if use_tanh else nn.ReLU()
        self.sparse_act_func = sparse_act_func
        
        self.fc1 = nn.Linear(n_input, n_hidden1)
        self.fc2 = nn.Linear(n_hidden1 + action_dim, n_hidden2)
        self.fc3 = nn.Linear(n_hidden2, n_output)
        
        nn.init.uniform_(self.fc3.weight, -0.003, 0.003)
        nn.init.uniform_(self.fc3.bias, -0.003, 0.003)
    
    def forward(self, state, action):
        hidden1 = self.activation(self.fc1(state))
        concat_input = torch.cat([hidden1, action], dim=1)
        if self.sparse_act_func is not None:
            sparse_phi = self.sparse_act_func(self.fc2(concat_input))
        else:
            sparse_phi = self.activation(self.fc2(concat_input))
        value = self.fc3(sparse_phi)
        return value, sparse_phi


class ActorFTANetwork(nn.Module):
    """Actor network with FTA (Fuzzy Tile Activation)"""
    def __init__(self, n_input, n_output, bound, n_hidden1=400, n_hidden2=300, use_tanh=False, sparse_act_func=None):
        super(ActorFTANetwork, self).__init__()
        self.bound = bound
        self.activation = nn.Tanh() if use_tanh else nn.ReLU()
        self.sparse_act_func = sparse_act_func
        
        self.fc1 = nn.Linear(n_input, n_hidden1)
        self.fc2 = nn.Linear(n_hidden1, n_hidden2)
        self.fc3 = nn.Linear(n_hidden2, n_output)
        
        nn.init.uniform_(self.fc3.weight, -0.003, 0.003)
        nn.init.uniform_(self.fc3.bias, -0.003, 0.003)
    
    def forward(self, x):
        hidden1 = self.activation(self.fc1(x))
        if self.sparse_act_func is not None:
            sparse_phi = self.sparse_act_func(self.fc2(hidden1))
        else:
            sparse_phi = self.activation(self.fc2(hidden1))
        action = self.bound * torch.tanh(self.fc3(sparse_phi))
        return action, sparse_phi


# Factory functions to create networks
def create_actor_nn(n_input, n_output, bound, n_hidden1=400, n_hidden2=300, use_tanh=False, device='cpu'):
    """Create an actor network"""
    network = ActorNetwork(n_input, n_output, bound, n_hidden1, n_hidden2, use_tanh).to(device)
    return network


def create_critic_nn(n_input, n_output, action_dim, n_hidden1=400, n_hidden2=300, use_tanh=False, device='cpu'):
    """Create a critic network"""
    network = CriticNetwork(n_input, n_output, action_dim, n_hidden1, n_hidden2, use_tanh).to(device)
    return network


def create_critic_nn_sparsebyreg(n_input, n_output, action_dim, n_hidden1=400, n_hidden2=300, 
                                  use_tanh=False, regtype=1, device='cpu'):
    """Create a critic network with sparsity regularization"""
    network = CriticNetworkSparseByReg(n_input, n_output, action_dim, n_hidden1, n_hidden2, use_tanh, regtype).to(device)
    return network


def create_critic_fta_nn_vanilla(n_input, n_output, action_dim, n_hidden1=400, n_hidden2=300, 
                                  use_tanh=False, sparse_act_func=None, device='cpu'):
    """Create a critic network with FTA activation"""
    network = CriticFTANetwork(n_input, n_output, action_dim, n_hidden1, n_hidden2, use_tanh, sparse_act_func).to(device)
    return network


def create_actor_fta_nn(n_input, n_output, bound, n_hidden1=400, n_hidden2=300, 
                        use_tanh=False, sparse_act_func=None, device='cpu'):
    """Create an actor network with FTA activation"""
    network = ActorFTANetwork(n_input, n_output, bound, n_hidden1, n_hidden2, use_tanh, sparse_act_func).to(device)
    return network


def soft_update(target, source, tau):
    """Soft update target network parameters: target = tau*source + (1-tau)*target"""
    for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(tau * source_param.data + (1.0 - tau) * target_param.data)


def hard_update(target, source):
    """Hard update target network parameters: target = source"""
    for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(source_param.data)