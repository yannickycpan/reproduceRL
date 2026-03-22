import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class QNetwork(nn.Module):
    """Q-Network for DQN"""
    def __init__(self, n_input, n_output, n_hidden1, n_hidden2, use_tanh=False):
        super(QNetwork, self).__init__()
        self.activation = nn.Tanh() if use_tanh else nn.ReLU()
        
        self.fc1 = nn.Linear(n_input, n_hidden1)
        self.fc2 = nn.Linear(n_hidden1, n_hidden2)
        self.fc3 = nn.Linear(n_hidden2, n_output)
        
        # Initialize output layer with small weights (like TF version)
        nn.init.uniform_(self.fc3.weight, -0.003, 0.003)
        nn.init.uniform_(self.fc3.bias, -0.003, 0.003)
    
    def forward(self, x):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        q_values = self.fc3(x)
        return q_values
    
    def get_max_q_and_action(self, x):
        q_values = self.forward(x)
        max_q, max_action = torch.max(q_values, dim=1)
        return max_q, max_action, q_values


class QNetworkSparse(nn.Module):
    """Q-Network with sparse input for DQN"""
    def __init__(self, n_input, n_output, n_hidden1, n_hidden2, use_tanh=False, sparse_act_func=None):
        super(QNetworkSparse, self).__init__()
        self.activation = nn.Tanh() if use_tanh else nn.ReLU()
        self.sparse_act_func = sparse_act_func
        
        self.fc1 = nn.Linear(n_input, n_hidden1)
        self.fc2 = nn.Linear(n_hidden1, n_hidden2)
        self.fc3 = nn.Linear(n_hidden2, n_output)
        
        nn.init.uniform_(self.fc3.weight, -0.003, 0.003)
        nn.init.uniform_(self.fc3.bias, -0.003, 0.003)
    
    def forward(self, x):
        sparse_state = x
        if self.sparse_act_func is not None:
            sparse_state = self.sparse_act_func(x)
        x = self.activation(self.fc1(sparse_state))
        x = self.activation(self.fc2(x))
        q_values = self.fc3(x)
        return q_values, sparse_state


class QNetworkSparseByReg(nn.Module):
    """Q-Network with sparsity regularization"""
    def __init__(self, n_input, n_output, n_hidden1, n_hidden2, use_tanh=False, regtype=1):
        super(QNetworkSparseByReg, self).__init__()
        self.activation = nn.Tanh() if use_tanh else nn.ReLU()
        self.regtype = regtype
        
        self.fc1 = nn.Linear(n_input, n_hidden1)
        self.fc2 = nn.Linear(n_hidden1, n_hidden2)
        self.fc3 = nn.Linear(n_hidden2, n_output)
        
        nn.init.uniform_(self.fc3.weight, -0.003, 0.003)
        nn.init.uniform_(self.fc3.bias, -0.003, 0.003)
    
    def forward(self, x):
        x = self.activation(self.fc1(x))
        hidden2 = self.activation(self.fc2(x))
        q_values = self.fc3(hidden2)
        
        # Compute phi loss for regularization
        if self.regtype == 1:
            phi_loss = torch.mean(torch.sum(torch.abs(hidden2), dim=1))
        else:
            phi_loss = torch.mean(torch.sum(hidden2 ** 2, dim=1))
        
        return q_values, phi_loss, hidden2
    
    def get_max_q_and_action(self, x):
        q_values, phi_loss, hidden2 = self.forward(x)
        max_q, max_action = torch.max(q_values, dim=1)
        return max_q, max_action, q_values, phi_loss, hidden2


class FTAQNetwork(nn.Module):
    """Q-Network with FTA (Fuzzy Tile Activation)"""
    def __init__(self, n_input, n_output, n_hidden1, n_hidden2, use_tanh=False, sparse_act_func=None):
        super(FTAQNetwork, self).__init__()
        self.activation = nn.Tanh() if use_tanh else nn.ReLU()
        self.sparse_act_func = sparse_act_func
        
        self.fc1 = nn.Linear(n_input, n_hidden1)
        self.fc2 = nn.Linear(n_hidden1, n_hidden2)
        self.fc3 = nn.Linear(n_hidden2, n_output)
        
        nn.init.uniform_(self.fc3.weight, -0.003, 0.003)
        nn.init.uniform_(self.fc3.bias, -0.003, 0.003)
    
    def forward(self, x):
        x = self.activation(self.fc1(x))
        if self.sparse_act_func is not None:
            sparse_phi = self.sparse_act_func(self.fc2(x))
        else:
            sparse_phi = self.activation(self.fc2(x))
        q_values = self.fc3(sparse_phi)
        return q_values, sparse_phi
    
    def get_max_q_and_action(self, x):
        q_values, sparse_phi = self.forward(x)
        max_q, max_action = torch.max(q_values, dim=1)
        return max_q, max_action, q_values, sparse_phi


# Factory functions to create networks (maintaining similar interface to original TF code)
def create_qnn(n_input, n_output, n_hidden1, n_hidden2, use_tanh=False, device='cpu'):
    """Create a Q-network and return it"""
    network = QNetwork(n_input, n_output, n_hidden1, n_hidden2, use_tanh).to(device)
    return network


def create_qnn_inputsparse(n_input, n_output, n_hidden1, n_hidden2, use_tanh=False, 
                           sparse_act_func=None, device='cpu'):
    """Create a Q-network with sparse input"""
    print(' sparse input feature is used ============================== ')
    network = QNetworkSparse(n_input, n_output, n_hidden1, n_hidden2, use_tanh, sparse_act_func).to(device)
    return network


def create_qnn_sparsebyreg(n_input, n_output, n_hidden1, n_hidden2, use_tanh=False, 
                           regtype=1, device='cpu'):
    """Create a Q-network with sparsity regularization"""
    network = QNetworkSparseByReg(n_input, n_output, n_hidden1, n_hidden2, use_tanh, regtype).to(device)
    return network


def create_fta_qnn(n_input, n_output, n_hidden1, n_hidden2, use_tanh=False, 
                   sparse_act_func=None, device='cpu'):
    """Create a Q-network with FTA activation"""
    network = FTAQNetwork(n_input, n_output, n_hidden1, n_hidden2, use_tanh, sparse_act_func).to(device)
    return network