"""
Black-Scholes Style Network for RL Value Function Parameterization

This module provides neural network architectures that use the Black-Scholes formula
as a structural prior for parameterizing value functions in reinforcement learning.

The key idea is to use the BS formula as a parametric mapping that captures
threshold/aspiration-level behavior and uncertainty around targets.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


# Standard normal CDF using error function
def standard_normal_cdf(x):
    """Compute standard normal CDF using error function."""
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def bs_call_price(S, K, r, T, sigma, eps=1e-8):
    """
    Compute Black-Scholes call option price.
    
    NOTE: Standard BS requires S, K > 0. This function is for reference.
    For RL with arbitrary K, use bs_call_price_rl instead.
    """
    # Clamp inputs for numerical stability
    T = torch.clamp(T, min=eps)
    sigma = torch.clamp(sigma, min=eps)
    S = torch.clamp(S, min=eps)
    K = torch.clamp(K, min=eps)
    
    sqrt_T = torch.sqrt(T)
    sigma_sqrt_T = sigma * sqrt_T
    
    d1 = (torch.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma_sqrt_T + eps)
    d2 = d1 - sigma_sqrt_T
    
    N_d1 = standard_normal_cdf(d1)
    N_d2 = standard_normal_cdf(d2)
    
    call_price = S * N_d1 - K * torch.exp(-r * T) * N_d2
    call_price = F.relu(call_price)
    
    return call_price


def bs_call_price_rl(S, K, r, T, sigma, eps=1e-6):
    """
    BS-style call price adapted for RL where K can be any real number.
    
    Computes E[(S_T - K)^+] under lognormal assumption for S_T.
    
    Key insight: For C = E[(S_T - K)^+]
    - When K <= 0: The option is deep in the money, C ≈ S - K (always exercised)
      We ignore risk-free growth since it doesn't make sense in RL context.
    - When K > 0: Use standard BS formula
    
    Note: In RL, T is "horizon" in steps, not years. We normalize by dividing by
    a scale factor to keep r*T reasonable.
    """
    # Normalize T to prevent exp(r*T) explosion
    # T in RL is "steps" which could be 100+, but BS expects T in years ~1
    T_scale = 100.0  # Normalize so T=100 -> T_normalized=1
    T_normalized = torch.clamp(T / T_scale, min=eps, max=10.0)
    
    sigma = torch.clamp(sigma, min=eps, max=10.0)
    S = torch.clamp(S, min=eps)
    
    # Clamp r and ensure r*T_normalized doesn't explode
    r_clamped = torch.clamp(r, min=-2.0, max=2.0)
    rT = r_clamped * T_normalized
    rT = torch.clamp(rT, min=-10.0, max=10.0)  # exp(10) ≈ 22000, manageable
    
    discount = torch.exp(-rT)
    growth = torch.exp(rT)
    
    # Case 1: K > 0 - use standard BS
    K_pos = torch.clamp(K, min=eps)
    
    sqrt_T = torch.sqrt(T_normalized)
    sigma_sqrt_T = sigma * sqrt_T
    
    log_ratio = torch.log(S / K_pos)
    log_ratio = torch.clamp(log_ratio, min=-20.0, max=20.0)
    
    d1 = (log_ratio + (r_clamped + 0.5 * sigma ** 2) * T_normalized) / (sigma_sqrt_T + eps)
    d1 = torch.clamp(d1, min=-10.0, max=10.0)
    d2 = d1 - sigma_sqrt_T
    d2 = torch.clamp(d2, min=-10.0, max=10.0)
    
    N_d1 = standard_normal_cdf(d1)
    N_d2 = standard_normal_cdf(d2)
    
    call_price_pos_K = S * N_d1 - K_pos * discount * N_d2
    call_price_pos_K = F.relu(call_price_pos_K)
    
    # Case 2: K <= 0 - option always in the money
    # Simplified: C = S - K (ignoring growth which can explode)
    # This is the intrinsic value, which is what we care about in RL
    call_price_neg_K = S - K
    
    # Blend: use pos_K formula when K > 0, neg_K formula when K <= 0
    pos_K_mask = (K > eps).float()
    call_price = pos_K_mask * call_price_pos_K + (1 - pos_K_mask) * call_price_neg_K
    
    return call_price


class BSEncoder(nn.Module):
    """
    Encoder network that outputs BS formula parameters.
    
    Takes state, action encoding, Q value, K (threshold), H (horizon) as input
    and outputs encoded parameters for the BS formula.
    
    Key design: Bounded multiplicative corrections
    - enc_S = S0 * exp(max_log_scale * tanh(z_S))  -> S stays in [S0/e^m, S0*e^m]
    - enc_T = T0 * exp(max_log_scale * tanh(z_T))  -> T stays in [T0/e^m, T0*e^m]
    - enc_K uses additive bounded adjustment (K can be negative/zero)
    - enc_r = base_r + max_r_delta * tanh(z_r)
    
    base_r is derived from gamma: r = -ln(gamma)
    This connects the financial discount rate to the RL discount factor.
    """
    
    def __init__(self, state_dim, action_dim, n_hidden1=64, n_hidden2=64,
                 max_log_scale=1.0, max_r_delta=0.5, gamma=0.99,
                 residual_scale=1.0, sigma_min=0.01, sigma_max=5.0,
                 max_K_delta=10.0):
        super(BSEncoder, self).__init__()
        
        # Input: [state, action_onehot, Q, K, H]
        # For discrete actions, we use one-hot encoding
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Input dimension: state + action_onehot + Q + K + H
        input_dim = state_dim + action_dim + 3  # +3 for Q, K, H
        
        self.fc1 = nn.Linear(input_dim, n_hidden1)
        self.fc2 = nn.Linear(n_hidden1, n_hidden2)
        # Output: z_S, z_K, z_T, z_r, z_sigma, z_res
        self.fc3 = nn.Linear(n_hidden2, 6)
        
        # Scaling parameters
        self.max_log_scale = max_log_scale
        self.max_r_delta = max_r_delta
        self.max_K_delta = max_K_delta  # Additive bound for K adjustment
        self.residual_scale = residual_scale
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        
        # Derive base_r from gamma: r = -ln(gamma)
        # This connects financial discount to RL discount
        # gamma^T = e^(-r*T), so r = -ln(gamma)
        self.gamma = gamma
        self.base_r = -math.log(gamma) if gamma > 0 else 0.0
        
        # Small epsilon for numerical stability
        self.eps = 1e-6
        
        # Initialize output layer with small weights
        nn.init.uniform_(self.fc3.weight, -0.01, 0.01)
        nn.init.zeros_(self.fc3.bias)
    
    def forward(self, state, action_onehot, Q, K, H):
        """
        Forward pass through the encoder.
        
        Uses bounded multiplicative corrections:
        - enc_S = S0 * exp(max_log_scale * tanh(z))  for S (always positive)
        - enc_T = T0 * exp(max_log_scale * tanh(z))  for T (always positive)
        - enc_K = K + max_K_delta * tanh(z)  for K (can be any real)
        - enc_r = base_r + max_r_delta * tanh(z)  for r
        
        Args:
            state: State tensor [batch, state_dim]
            action_onehot: One-hot action tensor [batch, action_dim]
            Q: Q-value estimate [batch, 1] or [batch]
            K: Threshold [batch, 1] or [batch]
            H: Horizon [batch, 1] or [batch]
        
        Returns:
            enc_S, enc_K, enc_T, enc_r, enc_sigma, residual
        """
        # Ensure proper shapes
        if Q.dim() == 1:
            Q = Q.unsqueeze(1)
        if K.dim() == 1:
            K = K.unsqueeze(1)
        if H.dim() == 1:
            H = H.unsqueeze(1)
        
        # Concatenate inputs
        x = torch.cat([state, action_onehot, Q, K, H], dim=1)
        
        # Forward through network
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        out = self.fc3(x)
        
        Q_squeezed = Q.squeeze(1)
        K_input = K.squeeze(1)
        H_input = H.squeeze(1)
        
        # ========== S (underlying asset price) ==========
        # S0 derived from |Q|, always positive
        # S0 = softplus(|Q|) + eps ensures positivity
        S0 = F.softplus(torch.abs(Q_squeezed)) + self.eps
        # Bounded multiplicative: enc_S in [S0/e^m, S0*e^m]
        enc_S = S0 * torch.exp(self.max_log_scale * torch.tanh(out[:, 0]))
        
        # ========== K (strike price / threshold) ==========
        # K can be any real number in RL, including negative
        # Use bounded additive adjustment: enc_K in [K - max_K_delta, K + max_K_delta]
        enc_K = K_input + self.max_K_delta * torch.tanh(out[:, 1])
        
        # ========== T (time to maturity / horizon) ==========
        # T0 derived from H, must be positive
        # Clamp H to ensure positivity, then apply multiplicative correction
        T0 = torch.clamp(H_input, min=self.eps)
        enc_T = T0 * torch.exp(self.max_log_scale * torch.tanh(out[:, 2]))
        
        # ========== r (discount rate) ==========
        # base_r = -ln(gamma), bounded additive adjustment
        enc_r = self.base_r + self.max_r_delta * torch.tanh(out[:, 3])
        
        # ========== sigma (volatility) ==========
        # Must be positive, use sigmoid to bound in [sigma_min, sigma_max]
        enc_sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(out[:, 4])
        
        # ========== Residual ==========
        # Captures non-BS effects, unbounded but scaled
        residual = self.residual_scale * out[:, 5]
        
        return enc_S, enc_K, enc_T, enc_r, enc_sigma, residual


class BSValueNetwork(nn.Module):
    """
    Black-Scholes style value network U(s, a; K, H).
    
    Combines the BS encoder with the BS formula to produce
    a threshold-aware value estimate.
    """
    
    def __init__(self, state_dim, action_dim, n_hidden1=64, n_hidden2=64,
                 max_log_scale=1.0, max_r_delta=0.5, gamma=0.99,
                 residual_scale=1.0, sigma_min=0.01, sigma_max=5.0,
                 max_K_delta=10.0):
        super(BSValueNetwork, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        self.encoder = BSEncoder(
            state_dim, action_dim, n_hidden1, n_hidden2,
            max_log_scale, max_r_delta, gamma,
            residual_scale, sigma_min, sigma_max, max_K_delta
        )
        
    def forward(self, state, action_onehot, Q, K, H):
        """
        Compute U(s, a; K, H) using BS formula.
        
        Args:
            state: State tensor [batch, state_dim]
            action_onehot: One-hot action tensor [batch, action_dim]
            Q: Q-value estimate [batch] or [batch, 1]
            K: Threshold [batch] or [batch, 1]
            H: Horizon [batch] or [batch, 1]
        
        Returns:
            U: Threshold-aware value estimate [batch]
        """
        enc_S, enc_K, enc_T, enc_r, enc_sigma, residual = self.encoder(
            state, action_onehot, Q, K, H
        )
        
        # Compute BS call price (RL version handles negative K)
        C = bs_call_price_rl(enc_S, enc_K, enc_r, enc_T, enc_sigma)
        
        # Add residual (captures non-BS effects)
        U = C + residual
        
        return U
    
    def forward_all_actions(self, state, Q_all, K, H):
        """
        Compute U(s, a; K, H) for all actions.
        
        Args:
            state: State tensor [batch, state_dim]
            Q_all: Q-values for all actions [batch, action_dim]
            K: Threshold [batch] or [batch, 1]
            H: Horizon [batch] or [batch, 1]
        
        Returns:
            U_all: Value estimates for all actions [batch, action_dim]
        """
        batch_size = state.shape[0]
        U_all = []
        
        for a in range(self.action_dim):
            action_onehot = torch.zeros(batch_size, self.action_dim, device=state.device)
            action_onehot[:, a] = 1.0
            Q = Q_all[:, a]
            U = self.forward(state, action_onehot, Q, K, H)
            U_all.append(U)
        
        return torch.stack(U_all, dim=1)


class QNetworkWithBS(nn.Module):
    """
    Combined Q-network and BS value network.
    
    This network outputs both Q(s,a) and can compute U(s,a;K,H)
    using the BS-style parameterization.
    """
    
    def __init__(self, state_dim, action_dim, n_hidden1=64, n_hidden2=64,
                 use_tanh=False, bs_hidden1=64, bs_hidden2=64,
                 max_log_scale=1.0, max_r_delta=0.5, gamma=0.99,
                 residual_scale=1.0, sigma_min=0.01, sigma_max=5.0,
                 max_K_delta=10.0):
        super(QNetworkWithBS, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Q-network
        self.activation = nn.Tanh() if use_tanh else nn.ReLU()
        self.q_fc1 = nn.Linear(state_dim, n_hidden1)
        self.q_fc2 = nn.Linear(n_hidden1, n_hidden2)
        self.q_fc3 = nn.Linear(n_hidden2, action_dim)
        
        nn.init.uniform_(self.q_fc3.weight, -0.003, 0.003)
        nn.init.uniform_(self.q_fc3.bias, -0.003, 0.003)
        
        # BS value network
        self.bs_network = BSValueNetwork(
            state_dim, action_dim, bs_hidden1, bs_hidden2,
            max_log_scale, max_r_delta, gamma,
            residual_scale, sigma_min, sigma_max, max_K_delta
        )
    
    def forward_q(self, state):
        """Compute Q(s, a) for all actions."""
        x = self.activation(self.q_fc1(state))
        x = self.activation(self.q_fc2(x))
        q_values = self.q_fc3(x)
        return q_values
    
    def forward_u(self, state, action_onehot, Q, K, H):
        """Compute U(s, a; K, H) for a specific action."""
        return self.bs_network(state, action_onehot, Q, K, H)
    
    def forward_u_all(self, state, K, H, Q_all=None):
        """
        Compute U(s, a; K, H) for all actions.
        
        If Q_all is None, computes Q values internally.
        """
        if Q_all is None:
            Q_all = self.forward_q(state)
        return self.bs_network.forward_all_actions(state, Q_all, K, H)


def create_bs_qnn(state_dim, action_dim, n_h1, n_h2, use_tanh, device,
                  bs_h1=64, bs_h2=64, max_log_scale=1.0, max_r_delta=0.5,
                  gamma=0.99, residual_scale=1.0, sigma_min=0.01, sigma_max=5.0,
                  max_K_delta=10.0):
    """Factory function to create a QNetworkWithBS."""
    network = QNetworkWithBS(
        state_dim, action_dim, n_h1, n_h2, use_tanh,
        bs_h1, bs_h2, max_log_scale, max_r_delta, gamma,
        residual_scale, sigma_min, sigma_max, max_K_delta
    ).to(device)
    return network
