# A calibrated forecast can lose resolution when it changes the world
Research lab article draft, 2027-01-01 (no external publication)

When a forecast changes the outcome it predicts, calibration becomes an interactive problem. In a synthetic affine response model with heterogeneous response strengths, the fixed points alone do not determine calibration feasibility: context probability masses must be reweighted by the response slope. A rational arithmetic certificate and linear programming agree on all 2,048 known-model cases. Keeping the original uniform context weights instead gives fourteen incorrect feasibility decisions.

With only 128 endpoint observations per model, the plug-in policy has almost zero estimated calibration error but a mean population error of 0.06170. Interval-robust optimization reduces the latter to 0.02394, at the cost of lowering weighted fixed-point explained variance from 0.727 to 0.145. This explained-variance ratio measures one kind of resolution, not accuracy or general information.

In a fresh synthetic cohort, we therefore constrain estimated fixed-point squared distortion while minimizing an interval calibration bound. At the middle constraint and 128 observations, the mean population calibration error falls from 0.06148 to 0.03779 (38.5%), retaining 70.9% of the plug-in policy's mean resolution. It also improves both metrics relative to a direct mixture of policies in this condition. The true-error advantage over mixing does not consistently hold at higher observation budgets.

These results are conditional on a known, stationary affine response family; they are not evidence about human behavior or arbitrary nonlinear feedback. The mathematical construction specializes existing convex-order ideas and the experiment uses standard robust optimization. The next question is whether limited interior interventions can distinguish nonlinear responses with identical endpoints.

Reproduction, data, limitations and primary references: [research report](report.md). Potential publication venue: a research blog or the repository; publication beyond the designated repository would require approval.
