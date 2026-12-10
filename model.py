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

# Step 7 - ppo_update
def ppo_update(policy, value_net, optimizer, batch, kind, eps=0.2, beta=1.0, d_targ=None, epochs=10,
               minibatch=64, gamma=0.99, lam=0.95, generator=None):
    """
    Perform one PPO policy update using multiple epochs of minibatch Adam.

    Supports three surrogate objectives:
        - "none": Unclipped probability-ratio objective (L^CPI).
        - "clip": Clipped surrogate objective (L^CLIP).
        - "kl": KL-penalized objective (L^KLPEN).

    Both the policy and value networks are optimized using the
    supplied optimizer.

    Args:
        policy: Gaussian policy network.
        value_net: Value function network.
        optimizer: Optimizer containing parameters of both networks.
        batch: Rollout batch returned by collect_segments().
        kind: Surrogate objective, either "none", "clip", or "kl".
        eps: PPO clipping parameter.
        beta: KL penalty coefficient.
        d_targ: Target KL divergence for adaptive beta adjustment.
        epochs: Number of optimization epochs.
        minibatch: Number of samples per minibatch.
        gamma: Discount factor used by GAE.
        lam: GAE lambda parameter.
        generator: Optional PyTorch random number generator.

    Returns:
        Dictionary containing Python floats:
            "kl": Mean KL divergence after the update.
            "clip_frac": Fraction of samples outside the clipping range.
            "beta": KL penalty coefficient for the next update.
    """

    # Validate the selected surrogate objective.
    if kind not in ("none", "clip", "kl"):
        raise ValueError("kind must be 'none', 'clip', or 'kl'.")

    # ---------------------------------------------------------
    # 1. Calculate advantages and value targets.
    # ---------------------------------------------------------

    advantages = truncated_gae(
        batch["rewards"],
        batch["values"],
        batch["dones"],
        gamma=gamma,
        lam=lam
    )

    # Value targets are the sum of advantages and old value estimates.
    targets = advantages + batch["values"][:-1]

    # ---------------------------------------------------------
    # 2. Flatten the rollout samples from (T, N) to (NT,).
    # ---------------------------------------------------------

    obs = batch["obs"].reshape(-1, batch["obs"].shape[-1])
    actions = batch["actions"].reshape(-1, batch["actions"].shape[-1])

    old_log_prob = batch["log_probs"].reshape(-1)
    advantages = advantages.reshape(-1)
    targets = targets.reshape(-1)

    # Total number of rollout samples.
    n = obs.shape[0]

    # ---------------------------------------------------------
    # 3. Save the old policy parameters before optimization.
    # ---------------------------------------------------------

    with torch.no_grad():
        old_mean, old_log_std = policy(obs)

    # ---------------------------------------------------------
    # 4. Perform K epochs of minibatch optimization.
    # ---------------------------------------------------------

    for _ in range(epochs):

        # Shuffle the rollout samples for each optimization epoch.
        perm = torch.randperm(n, generator=generator)

        for start in range(0, n, minibatch):

            # Select the current minibatch.
            b = perm[start:start + minibatch]

            # Compute the new policy's Gaussian parameters.
            mean, log_std = policy(obs[b])

            # Calculate new policy log-probabilities.
            log_prob = gaussian_log_prob(
                mean,
                log_std,
                actions[b]
            )

            # -------------------------------------------------
            # Select the appropriate surrogate objective.
            # -------------------------------------------------

            if kind == "none":

                # Unclipped probability-ratio objective.
                objective = surrogate_objective(
                    log_prob,
                    old_log_prob[b],
                    advantages[b]
                )

            elif kind == "clip":

                # Clipped PPO surrogate objective.
                objective = surrogate_objective(
                    log_prob,
                    old_log_prob[b],
                    advantages[b],
                    eps=eps
                )

            else:  # kind == "kl"

                # Calculate per-sample KL divergence.
                kl = gaussian_kl(
                    old_mean[b],
                    old_log_std[b],
                    mean,
                    log_std
                )

                # KL-penalized surrogate objective.
                objective = kl_penalty_objective(
                    log_prob,
                    old_log_prob[b],
                    advantages[b],
                    kl,
                    beta
                )

            # -------------------------------------------------
            # Calculate the value function loss.
            # -------------------------------------------------

            value_pred = value_net(obs[b]).squeeze(-1)

            value_loss = (
                (value_pred - targets[b]) ** 2
            ).mean()

            # -------------------------------------------------
            # Optimize both networks.
            # -------------------------------------------------

            optimizer.zero_grad()

            # Maximize the policy objective while minimizing
            # the value function's mean squared error.
            loss = value_loss - objective

            loss.backward()

            optimizer.step()

    # ---------------------------------------------------------
    # 5. Evaluate the updated policy on all rollout samples.
    # ---------------------------------------------------------

    with torch.no_grad():

        # Obtain updated Gaussian policy parameters.
        new_mean, new_log_std = policy(obs)

        # Calculate the updated policy's log-probabilities.
        new_log_prob = gaussian_log_prob(
            new_mean,
            new_log_std,
            actions
        )

        # Calculate the probability ratios.
        ratio = torch.exp(new_log_prob - old_log_prob)

        # Calculate mean KL divergence from old policy to new policy.
        d = gaussian_kl(
            old_mean,
            old_log_std,
            new_mean,
            new_log_std
        ).mean().item()

        # Calculate the fraction of samples outside the clipping range.
        clip_frac = (
            (ratio - 1.0).abs() > eps
        ).float().mean().item()

    # ---------------------------------------------------------
    # 6. Adapt the KL penalty coefficient for the next update.
    # ---------------------------------------------------------

    if kind == "kl" and d_targ is not None:
        beta = update_beta(beta, d, d_targ)

    # Return Python floats as required.
    return {
        "kl": float(d),
        "clip_frac": float(clip_frac),
        "beta": float(beta)
    }

# Step 8 - train_ppo
def train_ppo(env_name, kind, eps=0.2, beta=1.0, d_targ=None, total_steps=20480, n_actors=4, T=128, epochs=10,
              minibatch=64, lr=3e-4, seed=0):
    """
    Train a continuous-control agent using Proximal Policy Optimization.

    The training loop alternates between collecting rollout segments
    from parallel actors and updating the policy and value networks.

    Args:
        env_name: Name of the continuous-control environment.
        kind: PPO surrogate objective ("none", "clip", or "kl").
        eps: Clipping parameter for the clipped objective.
        beta: Initial KL penalty coefficient.
        d_targ: Target KL divergence for adaptive beta adjustment.
        total_steps: Total environment steps to perform.
        n_actors: Number of parallel environment actors.
        T: Number of rollout timesteps per actor per iteration.
        epochs: Number of optimization epochs per iteration.
        minibatch: Minibatch size for policy updates.
        lr: Adam learning rate.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary containing:
            "returns": Completed episode returns.
            "stats": PPO update statistics for each iteration.
            "policy": Trained Gaussian policy.
            "value_net": Trained value network.
    """

    # ---------------------------------------------------------
    # 1. Initialize random seeds and the environment.
    # ---------------------------------------------------------

    torch.manual_seed(seed)

    # Create a dedicated random number generator.
    gen = torch.Generator().manual_seed(seed)

    # Create the vectorized environment with parallel actors.
    env = make_env(env_name, n_actors, seed)

    # ---------------------------------------------------------
    # 2. Initialize the policy and value networks.
    # ---------------------------------------------------------

    policy = GaussianPolicy(
        env.obs_dim,
        env.act_dim
    )

    value_net = mlp(
        env.obs_dim,
        1
    )

    # Create one optimizer containing parameters of both networks.
    optimizer = torch.optim.Adam(
        list(policy.parameters()) + list(value_net.parameters()),
        lr=lr
    )

    # ---------------------------------------------------------
    # 3. Reset the environment and initialize training records.
    # ---------------------------------------------------------

    obs = env.reset()

    stats = []

    # Number of PPO updates required to cover the requested steps.
    num_updates = total_steps // (n_actors * T)

    # ---------------------------------------------------------
    # 4. Run the actor-critic training loop.
    # ---------------------------------------------------------

    for _ in range(num_updates):

        # Collect T-step rollout segments from all parallel actors.
        batch, obs = collect_segments(
            env,
            obs,
            policy,
            lambda o: value_net(o).squeeze(-1),
            T,
            generator=gen
        )

        # Optimize the policy and value networks using the collected data.
        update_stats = ppo_update(
            policy,
            value_net,
            optimizer,
            batch,
            kind,
            eps=eps,
            beta=beta,
            d_targ=d_targ,
            epochs=epochs,
            minibatch=minibatch,
            generator=gen
        )

        # Preserve the updated KL penalty coefficient for the next iteration.
        beta = update_stats["beta"]

        # Store the statistics of the current PPO update.
        stats.append(update_stats)

    # ---------------------------------------------------------
    # 5. Return the training results and trained networks.
    # ---------------------------------------------------------

    return {
        "returns": env.episode_returns,
        "stats": stats,
        "policy": policy,
        "value_net": value_net
    }

# Step 9 - SharedActorCritic
class SharedActorCritic(nn.Module):
    """
    Actor-critic network with shared hidden layers.

    The shared trunk extracts features from observations.
    Two separate heads use these features to produce:
        - Policy logits for discrete actions.
        - State-value estimates.
    """

    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()

        # Shared feature-extraction network.
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh()
        )

        # Policy head: produces logits for each discrete action.
        self.pi_head = nn.Linear(hidden, n_actions)

        # Value head: produces a scalar state-value estimate.
        self.v_head = nn.Linear(hidden, 1)

    def forward(self, obs):
        """
        Compute policy logits and state-value estimates.

        Args:
            obs: Observations, shape (B, obs_dim).

        Returns:
            logits: Policy logits, shape (B, n_actions).
            values: State-value estimates, shape (B,).
        """

        # Extract shared features.
        features = self.trunk(obs)

        # Compute outputs from the separate policy and value heads.
        logits = self.pi_head(features)
        values = self.v_head(features).squeeze(-1)

        return logits, values

    def log_prob(self, obs, actions):
        """
        Calculate log-probabilities of selected discrete actions.

        Args:
            obs: Observations, shape (B, obs_dim).
            actions: Integer action indices, shape (B,).

        Returns:
            Log-probabilities, shape (B,).
        """

        # Obtain policy logits.
        logits, _ = self.forward(obs)

        # Compute log-probabilities using log-softmax.
        log_probs = torch.log_softmax(logits, dim=-1)

        # Select the log-probability corresponding to each action.
        return log_probs.gather(
            dim=-1,
            index=actions.long().unsqueeze(-1)
        ).squeeze(-1)

    def value(self, obs):
        """
        Return state-value estimates.

        Args:
            obs: Observations, shape (B, obs_dim).

        Returns:
            State-value estimates, shape (B,).
        """

        _, values = self.forward(obs)

        return values

    def sample(self, obs, generator=None):
        """
        Sample one discrete action for each observation.

        Actions are sampled from the categorical policy distribution.

        Args:
            obs: Observations, shape (B, obs_dim).
            generator: Optional PyTorch random number generator.

        Returns:
            Sampled integer actions, shape (B,).
        """

        # Obtain policy logits.
        logits, _ = self.forward(obs)

        # Convert logits into action probabilities.
        probs = torch.softmax(logits, dim=-1)

        # Sample one action for each observation.
        actions = torch.multinomial(
            probs,
            num_samples=1,
            generator=generator
        )

        return actions.squeeze(-1)

# Step 10 - combined_objective
import torch.nn.functional as F


def combined_objective(net, obs, actions, old_log_prob, advantages,
                       value_targets, eps, c1=1.0, c2=0.01):
    """
    Compute the combined PPO objective for a shared actor-critic network.

    The objective combines:
        - Clipped policy surrogate objective.
        - Value function loss.
        - Policy entropy bonus.

    Both policy and value heads share the same feature-extraction network.

    Args:
        net: SharedActorCritic network.
        obs: Observations, shape (B, obs_dim).
        actions: Discrete actions, shape (B,).
        old_log_prob: Old policy log-probabilities, shape (B,).
        advantages: Estimated advantages, shape (B,).
        value_targets: Value function targets, shape (B,).
        eps: PPO clipping parameter.
        c1: Coefficient for the value function loss.
        c2: Coefficient for the entropy bonus.

    Returns:
        objective: Scalar tensor containing the combined objective.
        parts: Dictionary containing the individual objective terms
               as Python floats: "clip", "vf", and "entropy".
    """

    # ---------------------------------------------------------
    # 1. Forward pass through the shared actor-critic network.
    # ---------------------------------------------------------

    logits, values = net(obs)

    # ---------------------------------------------------------
    # 2. Calculate current policy log-probabilities.
    # ---------------------------------------------------------

    # Compute log-probabilities for all discrete actions.
    all_log_probs = F.log_softmax(logits, dim=-1)

    # Select the log-probability corresponding to each sampled action.
    log_probs = all_log_probs.gather(
        dim=-1,
        index=actions.long().unsqueeze(-1)
    ).squeeze(-1)

    # ---------------------------------------------------------
    # 3. Calculate the clipped policy surrogate objective.
    # ---------------------------------------------------------

    clip_objective = surrogate_objective(
        log_probs,
        old_log_prob,
        advantages,
        eps=eps
    )

    # ---------------------------------------------------------
    # 4. Calculate the value function loss.
    # ---------------------------------------------------------

    value_loss = ((values - value_targets) ** 2).mean()

    # ---------------------------------------------------------
    # 5. Calculate the policy entropy bonus.
    # ---------------------------------------------------------

    # Convert policy logits into action probabilities.
    probs = torch.softmax(logits, dim=-1)

    # Calculate categorical entropy for each observation.
    entropy = -(probs * all_log_probs).sum(dim=-1).mean()

    # ---------------------------------------------------------
    # 6. Combine all three objective components.
    # ---------------------------------------------------------

    objective = (
        clip_objective
        - c1 * value_loss
        + c2 * entropy
    )

    # Store individual terms as Python floats for diagnostics.
    parts = {
        "clip": float(clip_objective.detach().item()),
        "vf": float(value_loss.detach().item()),
        "entropy": float(entropy.detach().item())
    }

    return objective, parts

# Step 11 - train_shared
def train_shared(env_name="cartpole", total_steps=40960, n_actors=8, T=128, epochs=3, minibatch=256, lr=2.5e-4,
                 eps=0.1, c1=1.0, c2=0.01, gamma=0.99, lam=0.95, seed=0):
    """
    Train a discrete-action PPO agent using a shared actor-critic network.

    The policy and value function share their hidden layers.
    The learning rate and PPO clipping parameter are linearly
    annealed throughout training.

    Args:
        env_name: Name of the discrete-action environment.
        total_steps: Total number of environment steps.
        n_actors: Number of parallel environment actors.
        T: Rollout segment length per actor.
        epochs: Number of optimization epochs per iteration.
        minibatch: Minibatch size for optimization.
        lr: Initial Adam learning rate.
        eps: Initial PPO clipping parameter.
        c1: Value function loss coefficient.
        c2: Entropy bonus coefficient.
        gamma: Discount factor.
        lam: GAE lambda parameter.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary containing:
            "returns": Completed episode returns.
            "log": Training statistics for every iteration.
            "net": Trained shared actor-critic network.
    """

    # ---------------------------------------------------------
    # 1. Initialize random seeds and the environment.
    # ---------------------------------------------------------

    torch.manual_seed(seed)

    # Create a dedicated random number generator.
    gen = torch.Generator().manual_seed(seed)

    # Create the vectorized environment.
    env = make_env(env_name, n_actors, seed)

    # Initialize the shared policy-value network.
    net = SharedActorCritic(
        env.obs_dim,
        env.act_dim
    )

    # Create an Adam optimizer for all network parameters.
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=lr,
        foreach=True
    )

    # Reset the environment.
    obs = env.reset()

    # ---------------------------------------------------------
    # 2. Calculate the number of PPO training iterations.
    # ---------------------------------------------------------

    U = total_steps // (n_actors * T)

    # Store training statistics.
    log = []

    # ---------------------------------------------------------
    # 3. Perform PPO training with linear annealing.
    # ---------------------------------------------------------

    for u in range(U):

        # Calculate the remaining training fraction.
        alpha = 1.0 - u / U

        # Linearly anneal the learning rate and clipping parameter.
        current_lr = lr * alpha
        current_eps = eps * alpha

        # Update the learning rate for every optimizer parameter group.
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        # -----------------------------------------------------
        # Collect rollout segments from parallel actors.
        # -----------------------------------------------------

        batch, obs = collect_segments(
            env,
            obs,
            net,
            net.value,
            T,
            generator=gen
        )

        # -----------------------------------------------------
        # Calculate advantages and value targets.
        # -----------------------------------------------------

        advantages = truncated_gae(
            batch["rewards"],
            batch["values"],
            batch["dones"],
            gamma=gamma,
            lam=lam
        )

        # Calculate the value targets.
        value_targets = advantages + batch["values"][:-1]

        # -----------------------------------------------------
        # Flatten the T x N rollout samples.
        # -----------------------------------------------------

        flat_obs = batch["obs"].reshape(
            -1, batch["obs"].shape[-1]
        )

        flat_actions = batch["actions"].reshape(-1)
        old_log_prob = batch["log_probs"].reshape(-1)
        advantages = advantages.reshape(-1)
        value_targets = value_targets.reshape(-1)

        # Total number of flattened rollout samples.
        n = flat_obs.shape[0]

        # -----------------------------------------------------
        # Optimize the shared network using minibatch Adam.
        # -----------------------------------------------------

        for _ in range(epochs):

            # Generate a fresh random permutation for this epoch.
            perm = torch.randperm(
                n,
                generator=gen
            )

            # Divide the samples into minibatches.
            for start in range(0, n, minibatch):

                b = perm[start:start + minibatch]

                # Compute the combined PPO objective.
                objective, parts = combined_objective(
                    net,
                    flat_obs[b],
                    flat_actions[b],
                    old_log_prob[b],
                    advantages[b],
                    value_targets[b],
                    current_eps,
                    c1=c1,
                    c2=c2
                )

                # Clear previously accumulated gradients.
                optimizer.zero_grad()

                # Maximize the objective by minimizing its negative.
                loss = -objective

                # Backpropagate through the shared network.
                loss.backward()

                # Update the network parameters.
                optimizer.step()

        # -----------------------------------------------------
        # 4. Record statistics for the current iteration.
        # -----------------------------------------------------

        log.append({
            "alpha": alpha,
            "lr": current_lr,
            "eps": current_eps,
            **parts
        })

    # ---------------------------------------------------------
    # 5. Return training results and the trained network.
    # ---------------------------------------------------------

    return {
        "returns": env.episode_returns,
        "log": log,
        "net": net
    }

# Step 12 - surrogate_along_update
import copy


def surrogate_along_update(policy_old, policy_new, obs, actions, advantages, factors, eps=0.2):
    """
    Evaluate PPO surrogate objectives along the parameter interpolation
    between an old policy and an updated policy.

    For each interpolation factor f, construct a policy with parameters:

        theta_f = theta_old + f * (theta_new - theta_old)

    Evaluate the KL divergence, unclipped objective, clipped term,
    and complete clipped objective at each interpolated policy.

    Neither the original policy nor the updated policy is modified.

    Args:
        policy_old: Original GaussianPolicy network.
        policy_new: Updated GaussianPolicy network with matching architecture.
        obs: Observations, shape (B, obs_dim).
        actions: Actions, shape (B, act_dim).
        advantages: Advantage estimates, shape (B,).
        factors: Iterable of interpolation factors.
        eps: PPO clipping parameter.

    Returns:
        Dictionary containing four lists of Python floats:
            "kl": Mean KL divergence from old to interpolated policy.
            "cpi": Unclipped probability-ratio objective.
            "clip_term": Mean clipped-ratio objective.
            "clip": Complete PPO clipped surrogate objective.
    """

    # Store the results for each interpolation factor.
    results = {
        "kl": [],
        "cpi": [],
        "clip_term": [],
        "clip": []
    }

    # Obtain the original policy parameters.
    old_state = policy_old.state_dict()

    # Obtain the updated policy parameters.
    new_state = policy_new.state_dict()

    # Calculate the old policy distribution and log-probabilities.
    with torch.no_grad():

        mean_old, log_std_old = policy_old(obs)

        old_log_prob = gaussian_log_prob(
            mean_old,
            log_std_old,
            actions
        )

        # Evaluate each point along the parameter interpolation path.
        for f in factors:

            # Create an independent copy of the old policy.
            interpolated_policy = copy.deepcopy(policy_old)

            # Interpolate every entry in the state dictionary.
            interpolated_state = {
                key: old_state[key] + f * (new_state[key] - old_state[key])
                for key in old_state
            }

            # Load the interpolated parameters into the copied policy.
            interpolated_policy.load_state_dict(interpolated_state)

            # Compute the interpolated policy's Gaussian parameters.
            mean, log_std = interpolated_policy(obs)

            # Calculate the interpolated policy's log-probabilities.
            log_prob = gaussian_log_prob(
                mean,
                log_std,
                actions
            )

            # -------------------------------------------------
            # 1. Calculate KL divergence: KL[old || interpolated].
            # -------------------------------------------------

            kl = gaussian_kl(
                mean_old,
                log_std_old,
                mean,
                log_std
            ).mean()

            # -------------------------------------------------
            # 2. Calculate the probability ratio.
            # -------------------------------------------------

            ratio = torch.exp(log_prob - old_log_prob)

            # -------------------------------------------------
            # 3. Calculate the unclipped CPI objective.
            # -------------------------------------------------

            cpi = surrogate_objective(
                log_prob,
                old_log_prob,
                advantages
            )

            # -------------------------------------------------
            # 4. Calculate the clipped-ratio term alone.
            # -------------------------------------------------

            clipped_ratio = torch.clamp(
                ratio,
                min=1.0 - eps,
                max=1.0 + eps
            )

            clip_term = (clipped_ratio * advantages).mean()

            # -------------------------------------------------
            # 5. Calculate the complete PPO clipped objective.
            # -------------------------------------------------

            clip = surrogate_objective(
                log_prob,
                old_log_prob,
                advantages,
                eps=eps
            )

            # Store the measurements as Python floats.
            results["kl"].append(float(kl.item()))
            results["cpi"].append(float(cpi.item()))
            results["clip_term"].append(float(clip_term.item()))
            results["clip"].append(float(clip.item()))

    return results

# Step 13 - normalized_scores
import numpy as np


def run_score(episode_returns, last=20):
    """
    Calculate the mean total reward of the last completed episodes.

    If fewer than `last` episodes are available, all available
    episode returns are used.

    Args:
        episode_returns: Sequence of completed episode returns.
        last: Number of most recent episodes to average.

    Returns:
        Mean episode return as a Python float.
    """

    # Select the most recent episode returns.
    recent_returns = episode_returns[-last:]

    # Calculate and return their mean.
    return float(np.mean(recent_returns))


def random_score(env_name, episodes=100, seed=0):
    """
    Evaluate a uniformly random policy on an environment.

    Supports both continuous and discrete action spaces.

    For continuous actions, samples uniformly from [-1, 1].
    For discrete actions, samples uniformly from available actions.

    Args:
        env_name: Name of the environment.
        episodes: Number of completed episodes to evaluate.
        seed: Random seed for reproducibility.

    Returns:
        Mean total reward over the first `episodes` completed episodes
        as a Python float.
    """

    # Create an environment with one parallel actor.
    env = make_env(env_name, 1, seed)

    # Initialize a dedicated NumPy random number generator.
    rng = np.random.default_rng(seed)

    # Reset the environment.
    obs = env.reset()

    # Continue collecting episodes until the requested number
    # of completed episodes has been reached.
    while len(env.episode_returns) < episodes:

        # Generate uniformly random actions based on the action space.
        if env.discrete:

            # Sample a random discrete action.
            actions = rng.integers(
                0,
                env.act_dim,
                1
            )

        else:

            # Sample continuous actions uniformly from [-1, 1].
            actions = rng.uniform(
                -1,
                1,
                (1, env.act_dim)
            )

        # Execute the random action in the environment.
        obs, rewards, dones = env.step(actions)

    # Calculate the mean of the first requested completed episodes.
    return float(np.mean(env.episode_returns[:episodes]))


def normalized_scores(runs, random_scores):
    """
    Calculate normalized PPO scores across environments and settings.

    Each environment is normalized independently using:
        - Random policy score as the baseline (0).
        - Best observed run score as the upper reference (1).

    Individual normalized scores are then averaged across
    all available environments and random seeds for each setting.

    Args:
        runs: Nested dictionary of experimental results:
              runs[setting][env] = list of run scores, one per seed.

        random_scores: Dictionary containing random policy scores:
                       random_scores[env] = random policy score.

    Returns:
        Dictionary mapping each setting to its mean normalized score.
    """

    # Identify all environments included in the experiments.
    environments = {
        env
        for setting_runs in runs.values()
        for env in setting_runs
    }

    # ---------------------------------------------------------
    # 1. Find the best single-run score for each environment.
    # ---------------------------------------------------------

    best_scores = {}

    for env in environments:

        # Gather all run scores for the current environment
        # across every experimental setting and random seed.
        env_scores = [
            score
            for setting_runs in runs.values()
            for score in setting_runs.get(env, [])
        ]

        if not env_scores:
            raise ValueError(
                f"No run scores available for environment: {env}"
            )

        # The highest individual run score is the reference score.
        best_scores[env] = max(env_scores)

    # ---------------------------------------------------------
    # 2. Normalize and average scores for each setting.
    # ---------------------------------------------------------

    normalized = {}

    for setting, setting_runs in runs.items():

        setting_scores = []

        for env, scores in setting_runs.items():

            # Retrieve the random policy baseline.
            random = random_scores[env]

            # Retrieve the best observed run for this environment.
            best = best_scores[env]

            # Calculate the normalization denominator.
            denominator = best - random

            # A zero denominator means no run exceeds the baseline.
            if denominator == 0:
                env_normalized = [0.0] * len(scores)

            else:
                # Normalize each individual run score.
                env_normalized = [
                    (score - random) / denominator
                    for score in scores
                ]

            # Collect normalized scores across environments and seeds.
            setting_scores.extend(env_normalized)

        # Calculate the mean normalized score for this setting.
        normalized[setting] = float(np.mean(setting_scores))

    return normalized

