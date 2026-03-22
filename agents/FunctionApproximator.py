import torch
import torch.nn as nn
import datetime
import os
import sys
import numpy as np
file_dir = os.path.dirname(__file__)
sys.path.append(file_dir)
from utils.statistics import update_stats


class FunctionApproximator(object):
    def __init__(self, params):
        self.seed = params['seed']
        
        # Set random seeds for reproducibility
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)

        self.learning_rate = params['alpha']
        self.model_learning_rate = params['model_learning_rate']
        self.meta_learning_rate = params['meta_learning_rate']
        self.env_name = params['envName']
        self.agent_name = params['name']
        self.useTrueModel = params['useTrueModel']
        self.learn_env_model = not self.useTrueModel
        self.reward_scale = params['reward_scale']

        self.batchSize = params['batchSize']

        ''' for HC MBRL '''
        self.noise_scale = params['noiseScale']
        self.ga_learning_rate = params['gaAlpha']
        self.maxgaloops = params['maxgaloops']
        self.num_sc_samples = params['numSCsamples']
        self.useTargetHC = params['useTargetHC']
        self.avg_addrate = 0.0

        ''' for batch Policy Gradient method '''
        self.use_gae = params['useGAE']
        self.kl_delta = params['klDelta']
        self.ppo_clip_ratio = params['ppoClipRatio']

        ''' other common settings '''
        self.n_h1 = params['n_h1']
        self.n_h2 = params['n_h2']

        self.usetanh = params['usetanh']

        # target network moving rate
        self.tau = params['tau']

        self.stateDim = params['stateDim']
        self.actionDim = params['actionDim']
        self.actionBound = params['actionBound']

        self.use_atari_nn = params['useAtari']

        self.update_target_frequency = params['targetUpdateFrequency']
        self.auxiUpdateFrequency = params['auxiUpdateFrequency']
        self.num_gradient_steps = params['numGradientSteps']
        self.update_count = 0
        self.n_binary = 0

        self.count = 0

        self.shapelist = []
        self.sizelist = []
        self.n_total_vars = 0
        
        # Device for PyTorch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print('target update frequency and train frequency are and usetanh are ============ ',
              self.update_target_frequency, params['trainFrequency'], self.usetanh)

        # Model-based RL settings (if needed)
        if self.learn_env_model:
            self.model_n_h1 = params['model_n_h1']
            self.model_n_h2 = params['model_n_h2']
            # Note: Model-based learning can be implemented with PyTorch if needed
            # For now, we just store the parameters
            print('Model-based learning settings stored but not yet implemented in PyTorch')

    def init_vars_stats(self, model):
        """Initialize variable statistics from a PyTorch model"""
        for param in model.parameters():
            self.n_total_vars += int(np.prod(param.shape))
            self.shapelist.append(param.shape)
            self.sizelist.append(int(np.prod(param.shape)))

    def update_fisher_statistics(self, grad_s):
        self.mu_grad_s, self.fisher_s_first, self.fisher_s \
                = update_stats(grad_s, self.mu_grad_s, self.fisher_s_first, self.count)
        self.count += 1

    def compute_action_value(self, scopename):
        raise NotImplementedError

    def define_loss(self, scopename):
        raise NotImplementedError

    def train(self, s, a, sp, r, gamma):
        raise NotImplementedError

    def take_action(self, state):
        raise NotImplementedError

    def train_env_model(self, s, a, sp, r, gamma, diff_weight=None):
        """Train environment model - to be implemented in PyTorch if needed"""
        raise NotImplementedError("Model-based training not yet implemented in PyTorch")

    def get_reward(self, s, a, sp):
        return None

    def model_query(self, s, a):
        """Query environment model - to be implemented in PyTorch if needed"""
        raise NotImplementedError("Model query not yet implemented in PyTorch")
    
    def save_model(self, path):
        """Save model - to be implemented by subclasses"""
        raise NotImplementedError
    
    def load_model(self, path):
        """Load model - to be implemented by subclasses"""
        raise NotImplementedError
