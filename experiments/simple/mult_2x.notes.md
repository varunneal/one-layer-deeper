# `mult_2x` autoresearch summary

Completed 3h 21m of autoresearch: 150 valid MPS runs, 1.92M training
samples, and about 3.0 accelerator-hours.

| Sweep | Winner | Median samples |
|---|---|---:|
| Batch size 1–16 | **1** | 5,453 |
| Layers | **4** | 4,674 |
| Hidden dimension | **32** | 4,970 |
| Mask | **Bidirectional + BOS** | 3,466 |
| Attention window | **Full** | 4,192 |

Final model: batch 1, 4 layers, hidden dimension 32, 4 heads,
bidirectional full attention, BOS visible—54,080 parameters.

Notable findings:

- Causal attention failed all six controls, regardless of BOS access, at
  50,000 samples.
- Hiding BOS increased the median to 20,489–24,351 samples.
- The best local window, radius 4, needed 6,301 samples versus 4,192 for full
  attention.
- The same model solved up to 18-digit inputs.

Longer-input median samples:

| Digits | Median |
|---:|---:|
| 7 | 6,574 |
| 8 | 5,474 |
| 10 | 6,827 |
| 12 | 12,389 |
| 16 | 14,876 |
| 18 | 14,586 |

One important caveat: with batch size 1, three consecutive zero-loss samples
are a noisy stopping event, not proof of universal correctness. One 12-digit
run stopped but scored 90% on its post-check. A deterministic validation
criterion should be added next.

Full results are in [`../RESULTS.md`](../RESULTS.md), and the raw records are
in `experiments/results.sqlite3`.

The queue was drained, no runs remained active, stale-run bookkeeping was
fixed, and all scripts compiled cleanly at the end of the research session.

## Wall-clock optimization

Run date: 2026-07-27  
Objective: minimum end-to-end training time to the same three-consecutive
exact-zero-loss stopping rule on Apple MPS

The wall-clock search added 108 valid runs, 3,440,896 training samples, and
1,600.7 seconds of measured experiment time. Each choice was tested over seeds
1337, 1338, and 1339. The harness timer includes model construction and lazy
`torch.compile` work, but excludes post-training evaluation and database
bookkeeping.

The best observed configuration was:

| Parameter | Choice |
|---|---:|
| Batch size | 16 |
| Layers | 4 |
| Hidden dimension | 64 |
| Attention heads | 4 |
| Attention | Bidirectional, BOS visible, full window |
| Optimizer | Adam |
| Learning rate | 0.002 |
| Compilation | Enabled |
| Parameters | 202,368 |

The final batch sweep produced:

| Batch size | Seconds over three seeds | Median |
|---:|---:|---:|
| 8 | 7.99 / 9.56 / 18.50 | 9.56 |
| 12 | 7.48 / 8.62 / 12.23 | 8.62 |
| 16 | 6.35 / 6.47 / 7.95 | **6.47** |
| 20 | 8.68 / 10.06 / 12.20 | 10.06 |
| 24 | 9.23 / 12.87 / 13.17 | 12.87 |

An earlier independent three-seed pass of the same batch-16 finalist took
6.95 / 8.19 / 9.94 seconds. Combining both passes gives a six-run median of
about **7.45 seconds**, with a best single observation of **6.35 seconds**.

Important intermediate results:

- Width 64 had an 11.09-second median before learning-rate tuning, versus
  10.38 seconds for width 32 but with substantially lower variance.
- Learning rate 0.002 had an 8.19-second median in its first sweep. Rates
  0.003, 0.004, 0.006, and 0.008 had medians of 11.85, 12.23, 12.72, and
  17.49 seconds respectively.
- One, two, and eight attention heads had medians of 9.32, 10.04, and 12.20
  seconds. Four heads remained fastest.
- Disabling `torch.compile` produced a 12.57-second median.

These numbers reflect a warm TorchInductor cache after repeated experiments.
A clean machine or empty compiler cache will pay several additional seconds on
its first compiled run, so 6.47 seconds is the warm-cache median rather than a
portable cold-start guarantee.

## Linear-bias ablation

Run date: 2026-07-27

The wall-clock finalist was run with and without biases on every linear layer,
using matched seeds 1337, 1338, and 1339. All six runs solved and passed the
post-check at 100%.

| Linear bias | Parameters | Median steps | Median samples | Median seconds | Mean seconds |
|---|---:|---:|---:|---:|---:|
| False | 202,368 | 1,187 | 18,992 | 28.436 | 26.539 |
| True | 205,073 | **900** | **14,400** | **24.824** | 30.308 |

Biases reduced median training work by about 24% and reduced median elapsed
time by about 13%. The wall-clock evidence is not decisive, however: the
bias-free model was faster in two of the three matched-seed pairs, and the
bias-enabled model had a cold-compile outlier that made its mean slower.
Bias-enabled linear layers therefore look clearly better for sample/step
efficiency, but need a larger warm-cache replication before calling them the
wall-clock winner.
