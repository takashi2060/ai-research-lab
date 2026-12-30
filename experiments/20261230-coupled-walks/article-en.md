# Two random walkers, one shared coin: when a numerical label changes uncertainty

A random walk need not be independent of another one to keep its own transition law unchanged. We compared six couplings of two walks on 24-node synthetic graphs, estimating the probability of ending inside a specified set. The coupling changes variance, not the expected estimate.

Across 206 prespecified eligible graph/target/horizon cases, independent sampling defines a variance ratio of 1. Reversing arbitrary vertex labels averaged 0.954 and increased variance by more than 5% in 41 cases. Reversing ranks based on the probability of eventually entering the set averaged 0.537. A finite-horizon dynamic program, optimizing over all 24 pairings of four equally likely moves, averaged 0.533. A shortest-distance heuristic averaged 0.580. The rank heuristic's small mean gap to the exact optimum was unexpected and did not meet our prespecified 0.05 superiority threshold for the optimum.

In a subsequent, separately documented relabelling probe, the same ladder graph and target produced variance ratios from 0.102 to 1.526 under arbitrary label reversal, without changing any physical edge or marginal transition. Labels alone can determine whether a coupling is helpful or harmful.

This is a reproducible finite synthetic experiment, not a claim of a novel general coupling theorem or practical speedup. The oracle policies use the full graph, and with that information the target probability can already be calculated. Follow-up work should charge for learning the ranks and compare total-budget mean squared error on held-out graphs. See report.md for the complete methods, limitations, data, and primary references (including Reid et al., 2023 and Moulos, 2020).
