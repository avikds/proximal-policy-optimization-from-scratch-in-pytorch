# Proximal Policy Optimization from Scratch in PyTorch

Proximal Policy Optimization Algorithms (Schulman et al., 2017), rebuilt in PyTorch on small control tasks written in code, since MuJoCo and Atari are not available. Build the paper's continuous-control agent: a Gaussian policy whose mean comes from a 64-64 tanh network and whose log standard deviation is a separate learned vector, a separate value network of the same shape, N parallel actors that each collect T-step segments, and truncated generalized advantage estimates with gamma 0.99 and lambda 0.95. Write the three surrogate objectives the paper compares: the plain probability-ratio objective, the clipped objective, and the KL-penalized objective with a fixed coefficient or with the paper's adaptive rule that halves or doubles beta, then the actor-critic loop that runs K epochs of minibatch Adam on the NT samples of each iteration. Build the shared policy-and-value network for a discrete task with the combined objective L^CLIP - c1 L^VF + c2 S and the paper's Atari settings, with the step size and clipping range annealed to zero. The final script repeats the paper's comparison of surrogates at small scale: every setting's normalized score (random policy 0, best run 1) over three seeds, printed next to the paper's scores, with the KL divergence and clip fraction of each update, the objectives along one policy update, and the shared network trained with two value coefficients.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** GaussianPolicy
- [x] **2.** gaussian_kl
- [x] **3.** collect_segments
- [x] **4.** truncated_gae
- [x] **5.** surrogate_objective
- [x] **6.** kl_penalty_objective
- [x] **7.** ppo_update
- [x] **8.** train_ppo
- [x] **9.** SharedActorCritic
- [x] **10.** combined_objective
- [x] **11.** train_shared
- [x] **12.** surrogate_along_update
- [x] **13.** normalized_scores

## Results

```
Settings (paper -> this script):
  7 MuJoCo tasks, 1 million timesteps each -> 2 tasks written in code (point reacher, cart-pole with a
    continuous push), 20,480 timesteps each
  T = 2,048, number of actors not given -> N = 4 actors x T = 128 (512 samples, 40 updates per run)
  Adam 3e-4, 10 epochs, minibatch 64, gamma 0.99, lambda 0.95, separate 64-64 tanh policy and value
    networks, Gaussian policy with a learned state-independent log std, no entropy bonus: same
  11 objective settings -> 6; 3 seeds: same; score = mean of the last 100 episodes -> last 20 episodes
  episodes that end inside a segment stop the advantage estimate (not described in the paper)

[1] Comparison of surrogate objectives: normalized score (random policy 0, best run 1), mean of 2 tasks x 3 seeds.
    random policy: reacher -37.0, balance 31.1; best run: reacher -8.9, balance 200.0
    setting                        ours   paper   reacher (3 seeds)       balance (3 seeds)
    No clipping or penalty         0.62   -0.39   -11.3, -48.9, -13.7     200, 200, 97
    Clipping, eps = 0.1            0.78    0.76   -16.3, -19.7, -19.7     193, 164, 198
    Clipping, eps = 0.2            0.88    0.82   -11.0, -14.8, -13.9     168, 188, 199
    Clipping, eps = 0.3            0.81    0.70   -9.7, -14.1, -12.7      147, 132, 186
    Adaptive KL, d_targ = 0.01     0.85    0.74   -9.5, -13.2, -13.0      170, 199, 130
    Fixed KL, beta = 1             0.76    0.71   -8.9, -14.5, -11.9      175, 110, 122
    ranking here: Clipping, eps = 0.2 > Adaptive KL, d_targ = 0.01 > Clipping, eps = 0.3 > Clipping, eps = 0.1 > Fixed KL, beta = 1 > No clipping or penalty
    paper ranking: clipping eps = 0.2 best (0.82), no clipping or penalty last (-0.39, driven by one task
    where it ended far below the random policy).
    runs that ended below the random policy (of 6): No clipping or penalty 1, Clipping, eps = 0.1 0, Clipping, eps = 0.2 0, Clipping, eps = 0.3 0, Adaptive KL, d_targ = 0.01 0, Fixed KL, beta = 1 0
    Our runs have 40 updates each, the paper's about 490 (one million timesteps in segments of 2,048).

[2] How far each update moved the policy: mean KL from the old to the new policy per update, and the clip
    fraction (share of samples with |r - 1| > 0.2, or > eps for the clipped settings), over all 6 runs.
    setting                       mean KL   largest KL   mean clip fraction   final beta (seed 0)
    No clipping or penalty         0.6206      20.8973                0.617          nan
    Clipping, eps = 0.1            0.0020       0.0049                0.101          nan
    Clipping, eps = 0.2            0.0067       0.0167                0.083          nan
    Clipping, eps = 0.3            0.0145       0.0413                0.077          nan
    Adaptive KL, d_targ = 0.01     0.0276       1.1487                0.178            4
    Fixed KL, beta = 1             0.1652       3.2207                0.432            1
    KL of every second update on the cart-pole, seed 0:
      no clipping  0.145 0.064 0.190 0.102 0.098 0.378 0.222 0.565 0.526 2.011 0.048 0.745 1.336 0.193 2.050 0.035 0.249 0.002 0.379 4.631
      eps = 0.2    0.003 0.006 0.008 0.006 0.005 0.007 0.006 0.002 0.009 0.004 0.007 0.003 0.004 0.004 0.005 0.005 0.002 0.003 0.005 0.008
    The paper does not report KL per update for these runs; it reports KL about 0.02 for one clipped update.

[3] The objectives along one clipped update: the first update on the continuous cart-pole with the paper's
    batch size, 4 actors x T = 512 = 2,048 samples, eps = 0.2, 10 epochs of minibatch 64, Adam 3e-4.
    The factor runs from theta_old (0) to the updated parameters (1) and beyond.
    factor     E[KL]     L^CPI   E[clip(r) A]   L^CLIP
     -0.50    0.0028    9.0815        9.0726    9.0726
     -0.25    0.0007    9.1076        9.1072    9.1072
      0.00    0.0000    9.1341        9.1341    9.1341
      0.25    0.0007    9.1608        9.1609    9.1608
      0.50    0.0030    9.1877        9.1916    9.1871
      0.75    0.0069    9.2149        9.2253    9.2067
      1.00    0.0125    9.2421        9.2608    9.2166
      1.25    0.0199    9.2695        9.2934    9.2156
      1.50    0.0292    9.2970        9.3228    9.2046
      1.75    0.0403    9.3245        9.3484    9.1840
      2.00    0.0535    9.3520        9.3693    9.1554
      2.25    0.0689    9.3796        9.3864    9.1200
      2.50    0.0863    9.4071        9.3992    9.0781
      2.75    0.1061    9.4347        9.4084    9.0308
      3.00    0.1282    9.4622        9.4145    8.9791
    L^CLIP is largest at factor 1.00, where E[KL] = 0.0125; the update itself reached KL 0.0125.
    L^CLIP <= L^CPI at every factor: True.
    paper (first update on Hopper, 2,048 samples): the update ends at KL about 0.02, where L^CLIP is maximal,
    and L^CLIP is a lower bound on L^CPI with a penalty for too large an update.
    Our advantages are not centred, so the curves do not pass through 0 at factor 0 (the paper's do).

[4] Shared policy-and-value network on the discrete cart-pole, the paper's Atari settings: 8 actors x T = 128,
    3 epochs, minibatch 256, Adam 2.5e-4 x alpha, eps = 0.1 x alpha, c2 = 0.01, alpha annealed from 1 to 0;
    40,960 timesteps (40 updates) per run instead of 10 million. Mean episode length (200 is the maximum):
    random policy   21.6
    c1 = 1.0    first 20 episodes   23.0   last 20 episodes   22.4   (seeds 22.9, 21.9; final value error 63.3)  (the paper's value)
    c1 = 0.01   first 20 episodes   23.0   last 20 episodes   83.7   (seeds 73.7, 93.7; final value error 167.7)
    The cart-pole pays +1 per step, so its values reach the tens and the squared value error is large: with
    c1 = 1 that term dominates the shared trunk's gradient. The paper used c1 = 1 for Atari, a different reward
    scale; it gives no value for a task like this one.

[total time 235s]
```
