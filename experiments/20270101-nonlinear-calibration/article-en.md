# More observations cannot reveal a curve you never probe
Research article draft | 2027-01-01

When forecasts alter their targets, where we measure the response can matter as much as how many observations we collect. In a synthetic model, two monotone quadratic response curves have exactly the same endpoints but opposite curvature. Even perfect endpoint estimates cannot distinguish them. Across 48 pairs on a fixed 19-value announcement grid, the mean common minimax calibration error is 0.1151.

At 3,072 observations per model, a plug-in estimate trained at endpoints alone yields a mean true calibration error of 0.09373, while equally allocating the same budget to endpoints and midpoint reduces it to 0.01911. A midpoint-heavy allocation reduces it to 0.01595. Yet in genuinely affine worlds, estimating unnecessary curvature hurts calibration.

An incorrectly specified affine confidence bound fails in 100 of 144 nonlinear worlds at the high budget, versus zero at the low budget. The true endpoints themselves are covered in 94 of those 100 high-budget failures. Statistical confidence about observed points is not confidence about an assumed functional form.

The blind spot persists with three probes. In symmetric cubic twins that agree at 0, 0.5 and 1, both worlds can be exactly calibrated only by announcing 0.5 to everyone. Calibration error is zero and contextual resolution is zero; when each true curve is known, separately optimized policies retain a mean fixed-point explained-variance ratio of 0.621.

This is a synthetic, stationary, shape-constrained experiment, not evidence about social behavior or arbitrary nonlinear systems. The next step is budget-matched adaptive probe placement with independent coverage validation.

[Report, data and reproduction](report.md). No external publication; a research blog would require separate approval.
