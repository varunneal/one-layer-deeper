Autonomously optimize `EXPERIMENT_SCRIPT` for approximately `TIME_BUDGET`,
minimizing `METRIC`.

Focus on batch size, number of layers, hidden dimension, attention heads, and
closely related architectural parameters. Use one consistent seed for fast,
coarse sweeps. Test meaningfully different values, greedily carry clear wins
forward, and move on; prioritize finding large improvements over fine-tuning
small differences or exhaustively resolving noisy ties.

Only at the end, confirm the apparent winner and its strongest baseline or
runner-up across three seeds, ranking them by median `METRIC`.

Record all runs through the harness and preserve failures. Report the confirmed
best configuration, per-seed measurements, median, broadly explored values,
caveats, and reproduction command.
