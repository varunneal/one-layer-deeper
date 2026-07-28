# `mult_2x_modN` sample-efficiency autoresearch

Run date: 2026-07-27  
Device: Apple MPS  
Primary metric: median total training samples through the third consecutive
step whose exact, unrounded training loss was `0.0`

The search added 8,539.7 seconds (2h 22m) of measured training time. Queue
waits, deterministic post-training evaluation, and time spent with the laptop
suspended are excluded from that total.

## Confirmed winner

| Parameter | Choice |
|---|---:|
| Batch size | **4** |
| Layers | **12** |
| Hidden dimension | **64** |
| Attention heads | **4** |
| Linear bias | **Disabled** |
| Attention | Bidirectional, `[N]` visible, full window |
| Optimizer | Adam |
| Learning rate | 0.002 |
| Compilation | Enabled |
| Parameters | 604,800 |

Three-seed confirmation:

| Seed | Steps | Samples | Training seconds | Post-check |
|---:|---:|---:|---:|---:|
| 1337 | 77,951 | 311,804 | 1,103.4 | 95.41% over 392 deterministic examples |
| 1338 | 77,376 | 309,504 | 1,202.5 | 99.8496% exhaustive |
| 1339 | 59,074 | 236,296 | 821.4 | 99.3250% exhaustive |
| **Median** | **77,376** | **309,504** | **1,103.4** | — |

The strongest runner-up was the same model at batch size 8:

| Seed | Steps | Samples | Training seconds | Post-check |
|---:|---:|---:|---:|---:|
| 1337 | 51,342 | 410,736 | 730.6 | 98.72% over 392 deterministic examples |
| 1338 | 46,429 | 371,432 | 698.2 | 100% over 392 deterministic examples |
| 1339 | 53,826 | 430,608 | 839.3 | 100% over 392 deterministic examples |
| **Median** | **51,342** | **410,736** | **730.6** | — |

Batch 4 reduced median samples by 24.6% relative to batch 8.

## Coarse sweep

All coarse comparisons used seed 1337.

| Factor | Choice | Outcome |
|---|---:|---:|
| Linear bias, batch 16 | Enabled | 1,281,248 samples |
| Linear bias, batch 16 | Disabled | 930,400 samples |
| Batch size | 16 | 930,400 samples |
| Batch size | 8 | 410,736 samples |
| Batch size | 4 | 311,804 samples |
| Layers | 4 | Aborted without solving at 1,307,504 samples |
| Layers | 12 | 311,804 samples at batch 4 |
| Layers | 16 | Capped without solving at 300,000 samples |

The 16-layer cap was deliberately set below the 12-layer winner, so it could
only advance by producing a strictly better solved result. It reached 97.45%
on its 392-example post-check but never triggered the harness stopping rule.

Hidden dimension 64, four heads, full bidirectional attention, and learning
rate 0.002 were held fixed. Width and head-count sweeps were not completed
within the time budget.

## Caveat

The harness metric is substantially noisier at small batch sizes. Three
zero-loss batches contain only 12 sampled examples at batch size 4. The two
exhaustive winner confirmations stopped with 99.8496% and 99.3250% exact
accuracy rather than universal correctness. The sample-efficiency result is
therefore valid for the requested stopping metric, but it should not be read
as the sample count needed to learn every `(N, x)` pair.

The script still defaults to linear biases because that default was explicitly
requested before this search. Reproducing the measured winner requires
`--no-linear-bias`.

## Reproduction

```bash
uv run python experiments/simple/mult_2x_modN.py \
  --batch-size 4 \
  --steps 100000 \
  --num-layers 12 \
  --hidden-dim 64 \
  --num-heads 4 \
  --no-linear-bias \
  --attention-mode bidirectional \
  --attend-to-bos \
  --attention-window full \
  --modulus-bits 10,11,12,13 \
  --modulus-count 0 \
  --pool-seed 45 \
  --learning-rate 0.002 \
  --seed 1338 \
  --eval-x-per-modulus 0 \
  --tag modn_samples_repro
```

Raw runs, source snapshots, arguments, and complete result payloads are in
`experiments/results.sqlite3`. The principal new experiment run IDs are
280–283 and 302–305.
