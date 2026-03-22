import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


def create_logpi_gaussian(act_mu, act_sigma, actions, action_dim):
    """Compute log probability of actions under Gaussian policy"""
    const_term = action_dim * math.log(2. * math.pi)
    sigma_logdet = torch.sum(torch.log(torch.sqrt(act_sigma)), dim=1)
    action_diff = act_mu - actions
    exp_term = torch.sum((action_diff ** 2) / act_sigma, dim=1)
    logpi_dist = -0.5 * (const_term + sigma_logdet + exp_term)
    pi_dist = torch.exp(logpi_dist)
    neg_log_prob = -logpi_dist
    entropy = 0.5 * sigma_logdet
    return pi_dist, neg_log_prob, entropy


def decor_loss(phi, scalor=1./64.):
    """Decorrelation loss for representation learning"""
    phi_bar = torch.mean(phi, dim=0, keepdim=True)
    cov_mat = scalor * torch.matmul((phi - phi_bar).t(), phi - phi_bar)
    diag_key = torch.diag(torch.diag(cov_mat))
    off_diag = cov_mat - diag_key
    return torch.mean(off_diag ** 2)


def neg_sample_pd_loss(A, batch_size, dim):
    """Negative sample positive definite loss for 3D tensor"""
    device = A.device
    randx = torch.randn(batch_size, dim, 1, device=device) * 0.1
    loss = torch.mean(F.relu(-torch.sum(randx * torch.matmul(A, randx), dim=1)))
    return loss


def neg_sample_pd_loss_2d(A, n, dim):
    """Negative sample positive definite loss for 2D tensor"""
    device = A.device
    randx = torch.randn(n, dim, device=device) * 0.1
    loss = torch.mean(F.relu(-torch.sum(randx * torch.matmul(randx, A), dim=1)))
    return loss


def orth_reg_loss(F_mat, dim):
    """Orthogonality regularization loss"""
    device = F_mat.device
    return torch.mean(torch.sum((torch.matmul(F_mat, F_mat.t()) - torch.eye(dim, device=device)) ** 2))


def rotation_reg_loss(F_mat, dim):
    """Rotation regularization loss"""
    return orth_reg_loss(F_mat, dim) + torch.mean((torch.det(F_mat) - 1.) ** 2)


def skew_sym_loss(F_mat):
    """Skew-symmetric loss"""
    return torch.mean((F_mat + F_mat.t()) ** 2)


def huber_loss(mat, kappa):
    """Huber loss"""
    condition = (torch.abs(mat) <= kappa).float()
    huber_loss_mat = 0.5 * (mat ** 2) * condition + kappa * (torch.abs(mat) - 0.5 * kappa) * (1.0 - condition)
    return huber_loss_mat


def compute_q_acted(q_values, action_indices, action_dim):
    """
    Extract Q-values for taken actions.
    
    Args:
        q_values: tensor of shape [batch, action_dim]
        action_indices: tensor of shape [batch] with action indices
        action_dim: number of actions
    
    Returns:
        q_acted: tensor of shape [batch] with Q-values for taken actions
    """
    # Create one-hot encoding
    action_one_hot = F.one_hot(action_indices.long(), action_dim).float()
    q_acted = torch.sum(q_values * action_one_hot, dim=1)
    return q_acted


def extract_3d_tensor(tensor, indexes):
    """
    Extract from a 3D tensor certain line along 2nd axis.
    Example usage: in quantile regression, the output has size b * k * n, 
    we want each sample's best qvalue quantiles.
    """
    batch_size = tensor.shape[0]
    row_inds = torch.arange(batch_size, device=tensor.device)
    extracted = tensor[row_inds, indexes]
    return extracted


def extracted_2d_tensor(tensor, indexes):
    """Extract the indexes elements along the second dim of tensor"""
    batch_size = tensor.shape[0]
    row_inds = torch.arange(batch_size, device=tensor.device)
    extracted = tensor[row_inds, indexes]
    return extracted


def soft_update(target_net, source_net, tau):
    """Soft update target network: target = tau * source + (1 - tau) * target"""
    for target_param, source_param in zip(target_net.parameters(), source_net.parameters()):
        target_param.data.copy_(tau * source_param.data + (1.0 - tau) * target_param.data)


def hard_update(target_net, source_net):
    """Hard update target network: target = source"""
    for target_param, source_param in zip(target_net.parameters(), source_net.parameters()):
        target_param.data.copy_(source_param.data)


def compute_td_loss(q_values, actions, q_targets, action_dim):
    """Compute TD loss for DQN"""
    q_acted = compute_q_acted(q_values, actions, action_dim)
    loss = F.mse_loss(q_acted, q_targets)
    return loss


def compute_critic_loss_with_reg(critic_output, value_targets, additional_loss1=0.0, regweight1=0.0, 
                                  additional_loss2=0.0, regweight2=0.0):
    """Compute critic loss with optional regularization"""
    critic_loss = F.mse_loss(critic_output.squeeze(), value_targets)
    if regweight1 > 0:
        critic_loss = critic_loss + regweight1 * additional_loss1
    if regweight2 > 0:
        critic_loss = critic_loss + regweight2 * additional_loss2
    return critic_loss


def compute_model_loss(next_state_pred, next_reward_pred, next_gamma_pred,
                       next_state_target, next_reward_target, next_gamma_target,
                       s_w=1.0, r_w=1.0, gamma_w=1.0):
    """Compute model-based learning loss"""
    state_loss = s_w * torch.mean(torch.sum((next_state_target - next_state_pred) ** 2, dim=1))
    reward_loss = r_w * F.mse_loss(next_reward_pred.squeeze(), next_reward_target)
    if next_gamma_pred is not None:
        gamma_loss = gamma_w * F.mse_loss(torch.exp(next_gamma_target), torch.exp(next_gamma_pred.squeeze()))
        print(' gamma loss is used ======================================== ')
    else:
        gamma_loss = 0.
    total_loss = state_loss + reward_loss + gamma_loss
    return total_loss


def listshape2vec(list_tensors):
    """Flatten list of tensors to single vector"""
    return torch.cat([t.reshape(-1) if t is not None else torch.tensor([0.]) 
                      for t in list_tensors], dim=0)


def reshape2vars(vector, sizelist, shapelist):
    """Reshape vector back to list of tensors with original shapes"""
    shaped_tensors = []
    count = 0
    for idx in range(len(shapelist)):
        shaped_tensors.append(vector[count:count + sizelist[idx]].reshape(shapelist[idx]))
        count += sizelist[idx]
    return shaped_tensors


def quantile_loss(num_quantiles, kappa, q_quantiles, tau_hat, target_quantiles):
    """Compute quantile regression loss for distributional RL"""
    # target_quantiles: [batch, num_quantiles]
    # q_quantiles: [batch, num_quantiles]
    target_test = target_quantiles.unsqueeze(1)  # [batch, 1, num_quantiles]
    q_quantiles_test = q_quantiles.unsqueeze(2)  # [batch, num_quantiles, 1]
    
    # u_mat is [batch, num_quantiles, num_quantiles]
    u_mat = target_test - q_quantiles_test
    huber_loss_u_mat = huber_loss(u_mat, kappa)
    dirac_umat = torch.abs(tau_hat - (u_mat < 0.0).float())
    final_loss_mat = dirac_umat * huber_loss_u_mat
    final_loss = torch.mean(torch.sum(torch.mean(final_loss_mat, dim=2), dim=1))
    return final_loss, target_test, q_quantiles_test, u_mat