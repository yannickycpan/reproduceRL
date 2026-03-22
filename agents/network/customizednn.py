import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoLayerMLP(nn.Module):
    """A simple two-layer MLP"""
    def __init__(self, n_input, n_hidden1, n_hidden2, activation=nn.ReLU):
        super(TwoLayerMLP, self).__init__()
        self.fc1 = nn.Linear(n_input, n_hidden1)
        self.fc2 = nn.Linear(n_hidden1, n_hidden2)
        self.activation = activation()
    
    def forward(self, x):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        return x


class TwoLayerMLPWithAction(nn.Module):
    """Two-layer MLP that takes action as additional input to second layer"""
    def __init__(self, n_input, action_dim, n_hidden1, n_hidden2, activation=nn.ReLU):
        super(TwoLayerMLPWithAction, self).__init__()
        self.fc1 = nn.Linear(n_input, n_hidden1)
        self.fc2 = nn.Linear(n_hidden1 + action_dim, n_hidden2)
        self.activation = activation()
    
    def forward(self, state, action):
        x = self.activation(self.fc1(state))
        x = torch.cat([x, action], dim=1)
        x = self.activation(self.fc2(x))
        return x


class AtariConvNet(nn.Module):
    """CNN for Atari games (Nature DQN architecture)"""
    def __init__(self, n_channels=4, output_dim=256):
        super(AtariConvNet, self).__init__()
        self.conv1 = nn.Conv2d(n_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.fc = nn.Linear(3136, output_dim)
    
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc(x))
        return x


class MinAtariConvNet(nn.Module):
    """CNN for MinAtar games (smaller games)"""
    def __init__(self, n_channels, n_h1, kernel_size=3, num_filters=16):
        super(MinAtariConvNet, self).__init__()
        self.conv1 = nn.Conv2d(n_channels, num_filters, kernel_size=kernel_size, stride=1)
        
        def size_linear_unit(size, kernel_size=kernel_size, stride=1):
            return (size - (kernel_size - 1) - 1) // stride + 1
        
        self.linear_input_size = size_linear_unit(10) * size_linear_unit(10) * num_filters
        self.fc = nn.Linear(self.linear_input_size, n_h1)
    
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc(x))
        return x


class MinAtariConvNetLarge(nn.Module):
    """Larger CNN for MinAtar games"""
    def __init__(self, n_channels, n_h1, n_h2, kernel_size=5, num_filters=32):
        super(MinAtariConvNetLarge, self).__init__()
        self.conv1 = nn.Conv2d(n_channels, num_filters, kernel_size=kernel_size, stride=1)
        
        def size_linear_unit(size, kernel_size=kernel_size, stride=1):
            return (size - (kernel_size - 1) - 1) // stride + 1
        
        self.linear_input_size = size_linear_unit(10) * size_linear_unit(10) * num_filters
        self.fc1 = nn.Linear(self.linear_input_size, n_h1)
        self.fc2 = nn.Linear(n_h1, n_h2)
    
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = x.view(x.size(0), -1)
        print(' fc1 size is ===================================', x.shape)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return x


def get_minatari_phi_network(n_channels, n_h1, n_h2=0, device='cpu'):
    """Create MinAtari feature network"""
    if n_h2 == 0:
        network = MinAtariConvNet(n_channels, n_h1).to(device)
    else:
        network = MinAtariConvNetLarge(n_channels, n_h1, n_h2).to(device)
    return network


def get_atari_phi_network(n_channels=4, output_dim=256, device='cpu'):
    """Create Atari feature network"""
    network = AtariConvNet(n_channels, output_dim).to(device)
    return network
