# When publishing a prediction changes the world: the hidden limit of finite forecast grids
A forecast is not always a passive measurement. If announcing 60% changes the probability of the event itself, the forecast has to account for that feedback.

We built a synthetic finite model with eight equally likely contexts and a known linear response to the publicly realized forecast. Under 50% feedback and nine forecast values, only 1 of 40 broad or polarized context distributions could be calibrated by an optimized deterministic assignment, versus 28 with an optimized randomized policy. Under 80% feedback and five ordinary grid values, none of the 79 distributions whose mean differed from 0.5 admitted exact calibration, even with randomization.

The reason is structural. Each public value demands a particular posterior mean of the pre-publication probability. At 80% feedback, the spacing between these required means is nine times the forecast spacing. A finite display can therefore force unattainable means.

In an exploratory held-out experiment, we changed the grid rather than the predictor. With the same nine allowed values, arranging them within the response-aware interval changed calibration feasibility from 0/40 to 40/40 for the broad and polarized held-out distributions. The median fraction of latent-probability variance explained by the forecast's conditional means was 0.896. Overcompressing the display could instead destroy resolution or feasibility for shifted contexts.

These are constructed results with a known affine response and aggregate calibration across contexts, not real-world forecasts or a general theorem about performative prediction. They highlight the importance of separating calibration, information resolution and causal feedback.

[Full report and reproducible experiment](report.md). Draft for possible future external publication; not posted.
