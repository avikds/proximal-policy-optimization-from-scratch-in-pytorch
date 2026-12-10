"""
Proximal Policy Optimization from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - GaussianPolicy
import math
import torch
import torch.nn as nn

def mlp(in_dim, out_dim, hidden=64):
    """
    Build a three-layer MLP with two hidden layers.

    Architecture:
        Linear(in_dim, hidden) -> Tanh
        Linear(hidden, hidden) -> Tanh
        Linear(hidden, out_dim)
    """
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, out_dim)
    )


def gaussian_log_prob(mean, log_std, actions):
    """
    Compute the log-density of actions under independent Gaussian distributions.

    The log-probabilities are summed over the last (action) dimension.

    Args:
        mean: Gaussian means, shape (B, act_dim).
        log_std: Log standard deviations, broadcastable to mean's shape.
        actions: Sampled actions, shape (B, act_dim).

    Returns:
        Tensor of shape (B,), containing the summed log-probabilities.
    """
    std = torch.exp(log_std)

    # Compute the log-probability for each action dimension.
    log_probs = (
        -0.5 * ((actions - mean) / std) ** 2
        - log_std
        - 0.5 * math.log(2.0 * math.pi)
    )

    # Sum over the action dimensions.
    return log_probs.sum(dim=-1)


class GaussianPolicy(nn.Module):
    """
    Gaussian policy for continuous action spaces.

    The policy consists of:
        - A neural network predicting the Gaussian mean.
        - A state-independent, learnable log standard deviation.

    The standard deviation is independent of the observation.
    """

    def __init__(self, obs_dim, act_dim, hidden=64):
        super().__init__()

        # Neural network that predicts the action mean.
        self.mean_net = mlp(obs_dim, act_dim, hidden)

        # Learnable, state-independent log standard deviation.
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, obs):
        """
        Return the Gaussian mean and log standard deviation.

        Args:
            obs: Observations, shape (B, obs_dim).

        Returns:
            mean: Shape (B, act_dim).
            log_std: Shape (B, act_dim).
        """
        mean = self.mean_net(obs)

        # Expand log_std to match the mean's shape without creating a view
        # of the learnable parameter.
        log_std = torch.zeros_like(mean) + self.log_std

        return mean, log_std

    def log_prob(self, obs, actions):
        """
        Calculate the log-probability of given actions.

        Args:
            obs: Observations, shape (B, obs_dim).
            actions: Actions, shape (B, act_dim).

        Returns:
            Log-probabilities, shape (B,).
        """
        mean, log_std = self.forward(obs)

        return gaussian_log_prob(mean, log_std, actions)

    def sample(self, obs, generator=None):
        """
        Sample actions from the Gaussian policy using reparameterization.

        Args:
            obs: Observations, shape (B, obs_dim).
            generator: Optional PyTorch random number generator.

        Returns:
            Sampled actions, shape (B, act_dim).
        """
        mean, log_std = self.forward(obs)

        # Generate standard Gaussian noise.
        noise = torch.randn(
            mean.shape,
            generator=generator,
            device=mean.device,
            dtype=mean.dtype
        )

        # Reparameterized Gaussian sampling.
        return mean + torch.exp(log_std) * noise

# Step 2 - gaussian_kl
def gaussian_kl(mean_old, log_std_old, mean, log_std):
    """
    Compute the KL divergence KL[old || new] between two diagonal Gaussian
    distributions, summed over the action dimensions.

    Args:
        mean_old: Old policy means, shape (B, act_dim).
        log_std_old: Old policy log standard deviations, shape (B, act_dim).
        mean: New policy means, shape (B, act_dim).
        log_std: New policy log standard deviations, shape (B, act_dim).

    Returns:
        Tensor of shape (B,), containing the KL divergence for each row.
    """

    # Compute the squared ratio of old and new standard deviations.
    variance_ratio = (2.0 * (log_std_old - log_std)).exp()

    # Compute the squared difference between the policy means,
    # normalized by the variance of the new policy.
    mean_difference = (mean_old - mean).square() * (-2.0 * log_std).exp()

    # Analytical KL divergence for diagonal Gaussian distributions.
    kl = (
        log_std - log_std_old
        + 0.5 * (variance_ratio + mean_difference)
        - 0.5
    )

    # Sum over action dimensions to obtain one KL value per batch row.
    return kl.sum(dim=-1)

