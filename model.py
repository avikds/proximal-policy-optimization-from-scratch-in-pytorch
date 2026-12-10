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

# Step 3 - collect_segments
def collect_segments(env, obs, policy, value_fn, T, generator=None):
    """
    Collect T-step rollout segments from N parallel actors.

    At each timestep, the old policy selects actions for all actors.
    The function records observations, actions, log-probabilities,
    rewards, episode termination flags, and value estimates.

    Args:
        env: Vectorized environment containing N parallel actors.
        obs: Initial observations, shape (N, obs_dim).
        policy: Gaussian policy with sample() and log_prob() methods.
        value_fn: Value function returning V(s) with shape (N,).
        T: Number of timesteps to collect per actor.
        generator: Optional PyTorch random number generator.

    Returns:
        batch: Dictionary containing stacked rollout tensors:
            obs:       (T, N, obs_dim)
            actions:   (T, N, act_dim)
            log_probs: (T, N)
            rewards:   (T, N)
            dones:     (T, N)
            values:    (T + 1, N)

        obs: Final observations after collecting the segment.
    """

    # Store rollout data for each timestep.
    observations = []
    actions = []
    log_probs = []
    rewards = []
    dones = []
    values = []

    # Collect rollouts without computing gradients.
    with torch.no_grad():

        for _ in range(T):

            # Convert current observations into a float32 tensor.
            o = torch.as_tensor(obs, dtype=torch.float32)

            # Sample actions from the old policy.
            a = policy.sample(o, generator=generator)

            # Calculate action log-probabilities under the old policy.
            log_p = policy.log_prob(o, a)

            # Estimate the value of the current observations.
            v = value_fn(o)

            # Record the current observations, actions,
            # log-probabilities, and value estimates.
            observations.append(o)
            actions.append(a)
            log_probs.append(log_p)
            values.append(v)

            # Execute the sampled actions in the vectorized environment.
            obs, r, d = env.step(a.cpu().numpy())

            # Record rewards and episode termination flags.
            rewards.append(torch.as_tensor(r, dtype=torch.float32))
            dones.append(torch.as_tensor(d, dtype=torch.float32))

        # Evaluate the final observations to obtain bootstrap values.
        final_obs = torch.as_tensor(obs, dtype=torch.float32)
        final_values = value_fn(final_obs)

        # Append the value estimate of the state after the segment.
        values.append(final_values)

    # Stack collected data along the timestep dimension.
    batch = {
        "obs": torch.stack(observations),
        "actions": torch.stack(actions),
        "log_probs": torch.stack(log_probs),
        "rewards": torch.stack(rewards),
        "dones": torch.stack(dones),
        "values": torch.stack(values),
    }

    # Return the collected batch and observations for the next segment.
    return batch, obs

# Step 4 - truncated_gae
def truncated_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """
    Compute truncated Generalized Advantage Estimates (GAE).

    The calculation proceeds backwards through the rollout segment,
    using the final value estimate for bootstrapping and preventing
    advantages from propagating across episode boundaries.

    Args:
        rewards: Rewards, shape (T, N).
        values: Value estimates, shape (T + 1, N).
                The final row contains the value of the state
                following the rollout segment.
        dones: Episode termination flags, shape (T, N).
               A value of 1 indicates an episode ended.
        gamma: Discount factor.
        lam: GAE lambda parameter.

    Returns:
        advantages: Tensor of shape (T, N) containing GAE estimates.
    """

    # Number of timesteps in the rollout segment.
    T = rewards.shape[0]

    # Initialize the advantage tensor.
    advantages = torch.zeros_like(rewards)

    # Initialize the running advantage for the backward calculation.
    gae = torch.zeros_like(rewards[0])

    # Calculate generalized advantages backwards through time.
    for t in reversed(range(T)):

        # Prevent value bootstrapping across episode boundaries.
        non_terminal = 1.0 - dones[t]

        # Calculate the temporal-difference residual.
        delta = (
            rewards[t]
            + gamma * values[t + 1] * non_terminal
            - values[t]
        )

        # Recursive GAE calculation.
        # The termination mask also prevents carrying advantages
        # from a subsequent episode into the current episode.
        gae = delta + gamma * lam * non_terminal * gae

        # Store the advantage for the current timestep.
        advantages[t] = gae

    return advantages

# Step 5 - surrogate_objective
def surrogate_objective(log_prob, old_log_prob, advantages, eps=None):
    """
    Compute the unclipped or clipped PPO surrogate objective.

    The objective is maximized and averaged over the minibatch.

    Args:
        log_prob: Current policy log-probabilities, shape (B,).
        old_log_prob: Old policy log-probabilities, shape (B,).
        advantages: Estimated advantages, shape (B,).
        eps: Clipping parameter. If None, computes the unclipped
             probability-ratio objective.

    Returns:
        Scalar tensor containing the mean surrogate objective.
    """

    # Calculate the probability ratio between the current and old policies.
    ratio = torch.exp(log_prob - old_log_prob)

    # Unclipped probability-ratio objective.
    if eps is None:
        return (ratio * advantages).mean()

    # Clip the probability ratio to the interval [1 - eps, 1 + eps].
    clipped_ratio = torch.clamp(
        ratio,
        min=1.0 - eps,
        max=1.0 + eps
    )

    # Calculate the clipped surrogate objective.
    # Taking the minimum produces the pessimistic objective.
    unclipped_objective = ratio * advantages
    clipped_objective = clipped_ratio * advantages

    return torch.minimum(
        unclipped_objective,
        clipped_objective
    ).mean()

# Step 6 - kl_penalty_objective
def kl_penalty_objective(log_prob, old_log_prob, advantages, kl, beta):
    """
    Compute the KL-penalized PPO surrogate objective.

    The objective is the mean of the probability-ratio surrogate
    minus the KL divergence penalty.

    Args:
        log_prob: Current policy log-probabilities, shape (B,).
        old_log_prob: Old policy log-probabilities, shape (B,).
        advantages: Estimated advantages, shape (B,).
        kl: Per-sample KL divergence between old and new policies,
            shape (B,).
        beta: Scalar coefficient controlling the KL penalty.

    Returns:
        Scalar tensor containing the mean KL-penalized objective.
    """

    # Calculate the probability ratio between the current and old policies.
    ratio = torch.exp(log_prob - old_log_prob)

    # Calculate the probability-ratio surrogate objective.
    surrogate = ratio * advantages

    # Subtract the KL divergence penalty.
    penalized_objective = surrogate - beta * kl

    # Average across the minibatch.
    return penalized_objective.mean()


def update_beta(beta, d, d_targ):
    """
    Adapt the KL penalty coefficient for the next policy update.

    According to the paper's adaptive rule:
        - Halve beta if measured KL is below d_targ / 1.5.
        - Double beta if measured KL exceeds 1.5 * d_targ.
        - Otherwise, keep beta unchanged.

    Args:
        beta: Current KL penalty coefficient.
        d: Measured mean KL divergence from the latest update.
        d_targ: Target KL divergence.

    Returns:
        Updated beta coefficient.
    """

    # Reduce the penalty coefficient when KL divergence is too small.
    if d < d_targ / 1.5:
        return beta / 2.0

    # Increase the penalty coefficient when KL divergence is too large.
    elif d > 1.5 * d_targ:
        return beta * 2.0

    # Keep the coefficient unchanged when KL is within the target range.
    return beta

