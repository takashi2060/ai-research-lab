# Reversing randomness is not the same as removing its influence
Suppose a simulator walks on an unknown graph and estimates the probability of ending in a target set after a fixed horizon. Can we reduce uncertainty by relating two trajectories' random inputs, while preserving the conditional law of each trajectory?

We tested 12 synthetic graphs, two replacement probabilities, and 96 replications. At replacement probability 0.50, the normalized MSE of independent sampling with a learned action control variate was 0.77011. Reversing discrete random tickets in arbitrary action-ID order barely helped (0.76469). Ordering each conditional distribution using learned continuation values before reversing tickets reduced the ratio to 0.49396.

There was a catch. The controlled simulator also exposed the realized action, whose marginal distribution was known. In an exploratory follow-up, centering that realized action directly removed both action and transition fluctuations. With independent randomness, the full control variate achieved a normalized MSE of 0.07960; adding rank-based coupling yielded 0.07958. The apparent advantage of coupling nearly vanished once a simpler correction could remove the fluctuation itself.

These are synthetic results in a narrow four-action finite-horizon model, not evidence of general performance on opaque or continuous simulators. Countermonotonic coupling and martingale control variates are established ideas; the experiment tests their interaction and the importance of the simulator's information interface rather than claiming scientific priority.

See [report.md](report.md) for the protocol, exact marginal checks, measurements, limitations, references and reproducible code. Draft for possible future publication; no external publication made.
