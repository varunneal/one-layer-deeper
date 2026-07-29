# `x_squared_modN` hyperparameter autoresearch

Run date: 2026-07-29
Device: NVIDIA L40 (CUDA), `torch.compile` enabled
Question: how do the optimal batch size, depth, and width change when the
target function changes from `(2*x) mod N` to `(x*x) mod N`?

The baseline for comparison is [`mult_2x_modN.notes.md`](mult_2x_modN.notes.md).
Because that search used a setting where squaring does not learn at all, this
study re-measures **both** tasks at a common reduced setting rather than
comparing against those numbers directly.

## Headline

Squaring does not just cost more samples than doubling; it changes which
architecture is right.

| Hyperparameter | `2x mod N` optimum | `x^2 mod N` optimum | Change |
|---|---:|---:|---|
| Layers | 2–4 sufficient | **32** | ~8–16x deeper |
| Hidden dimension | 64 | **128** | 2x wider |
| Batch size | **4** (strictly best) | **64** (broad 8–128 plateau) | small-batch advantage disappears |

Depth is the dominant factor for squaring and the one that moves most.

## Why the setting had to change

At the `mult_2x_modN` default pool (`--modulus-bits 10,11,12,13`, 98 moduli,
369,762 distinct `(N, x)` pairs), the doubling winner configuration solves in
about 310k samples. The identical configuration on squaring never leaves the
uniform-prediction plateau:

| Task | Config | Samples | Train loss | Exact accuracy |
|---|---|---:|---:|---:|
| `2x` | 12L / d64 / bs4 | 309,504 (solved) | 0.0 | 99.85% |
| `x^2` | 12L / d64 / bs16 | 320,000 (capped) | 2.12 | 0.16% |

A modulus-width probe located the tractable range (12L / d64 / bs16, 640k
samples, seed 1337):

| `--modulus-bits` | Moduli | `(N, x)` pairs | Train loss | Exact accuracy |
|---|---:|---:|---:|---:|
| 8,9 | 6 | 1,882 | 0.030 | 98.0% |
| 9,10 | 11 | 5,685 | 0.180 | 85.1% |
| 10,11 | 27 | 32,783 | 2.06 | 3.1% |
| 10,11,12,13 | 98 | 369,762 | 2.12 | 0.2% |

`8,9` saturates (every configuration landed between 97.9% and 99.4%, which
cannot rank anything), so **all sweeps below use `--modulus-bits 9,10`**.

## Metric

The harness stopping rule — three consecutive steps of exactly `0.0` loss — is
**not reachable for squaring**. Nine configurations were run to 1.2M samples at
`8,9` and none triggered it despite reaching 98–99% exact accuracy; the loss
plateaus near zero without hitting it. Those runs are preserved in the database
as `max_steps`.

The primary metric here is therefore **exhaustive exact accuracy after a fixed
600,000-sample budget**, evaluated over all 5,685 `(N, x)` pairs. Doubling
still reaches the stopping rule at this setting, so its samples-to-solve is
also reported where available.

Held fixed across every sweep: Adam, learning rate 0.002, `--no-linear-bias`,
bidirectional full attention with `[N]` visible, 4 heads, compilation enabled.
Coarse sweeps used seed 1337.

## Depth — the dominant factor

`x^2`, batch 64, hidden dim 128:

| Layers | 4 | 8 | 12 | 24 | 32 | 40 | 48 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact accuracy | 0.6929 | 0.7337 | 0.8427 | 0.8734 | **0.8952** | 0.8234 | 0.8737 | 0.8920 |

`x^2`, batch 16, hidden dim 64 (earlier pass, same monotone trend):

| Layers | 2 | 4 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|
| Exact accuracy | 0.3008 | 0.4512 | 0.6616 | 0.6760 | 0.8547 |

`2x`, batch 16, hidden dim 64 — the same axis is flat because two layers
already solve the task:

| Layers | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|
| Exact accuracy | 0.9940 | 0.9998 | 0.9986 | 0.9998 |

Depth gains for squaring saturate around 24–32 layers; 40–64 are within noise
of 32 while costing 1.3–2x the parameters.

## Width

`x^2`, batch 64, 32 layers:

| Hidden dim | 64 | 96 | 128 | 192 | 256 |
|---|---:|---:|---:|---:|---:|
| Exact accuracy | 0.8485 | 0.8797 | **0.8952** | 0.8667 | 0.8660 |

`x^2`, batch 64, 16 layers:

| Hidden dim | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|
| Exact accuracy | 0.5361 | 0.6325 | **0.8431** | 0.8380 |

Width 128 is a clear optimum. Going to 192 or 256 costs 2.2x and 3.9x the
parameters for no gain.

## Batch size

`x^2` is remarkably flat in batch size, and only degrades at 256:

| Batch | 4 | 8 | 16 | 32 | 64 | 96 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12L / d64 | 0.7467 | 0.7798 | 0.6760 | 0.7140 | 0.7258 | — | 0.7272 | 0.5163 |
| 16L / d128 | — | — | 0.8547 | 0.8239 | 0.8431 | — | 0.8030 | — |
| 32L / d128 | — | — | — | 0.8758 | **0.8952** | 0.8693 | — | — |

The spread across 8–128 is comparable to the seed-to-seed noise, so batch size
is the weakest of the three axes for squaring. Batch 64 was carried forward.

`2x` at the same setting behaves completely differently — small batches are
strictly better on samples-to-solve, reproducing the doubling notes:

| Batch | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| Samples to solve | **257,720** | 470,344 | 489,552 | not solved | not solved | not solved |
| Accuracy at 600k | 0.9977 | 1.0000 | 1.0000 | 0.9982 | 0.9954 | 0.9877 |

So the "batch 4 wins" conclusion from the doubling study does **not** carry
over to squaring.

## Three-seed confirmation

600,000 samples, `--modulus-bits 9,10`, exhaustive evaluation.

`x^2` winner (batch 64, 32 layers, dim 128, 6,433,024 parameters) versus
runner-up (batch 64, 24 layers, dim 128):

| Seed | Winner | Runner-up |
|---:|---:|---:|
| 1337 | 0.8902 | 0.8385 |
| 1338 | 0.8904 | 0.8484 |
| 1339 | 0.8918 | 0.8281 |
| **Median** | **0.8904** | **0.8385** |

Cross-applying each task's optimum to the other confirms the shapes are not
interchangeable:

| Task | Shape | Seed 1337 | Seed 1338 | Seed 1339 | Median |
|---|---|---:|---:|---:|---:|
| `2x` | `2x` optimum (bs4/12L/d64) | 0.9953 | 0.9970 | 0.9942 | 0.9953 |
| `2x` | `x^2` optimum (bs64/32L/d128) | 0.9954 | 1.0000 | 0.9970 | 0.9970 |
| `x^2` | `x^2` optimum (bs64/32L/d128) | 0.8902 | 0.8904 | 0.8918 | **0.8904** |
| `x^2` | `2x` optimum (bs4/12L/d64) | 0.6598 | 0.6274 | 0.5617 | **0.6274** |

The asymmetry is the clearest result of the study. Doubling is insensitive to
the choice: both shapes reach ~99.5–100%, and the squaring-optimal shape even
solves it at seed 1338. Squaring is highly sensitive: the doubling-optimal
shape gives a median 0.6274 against 0.8904 for its own optimum, a 26.3-point
gap at an identical sample budget. It is also far noisier across seeds
(spread 0.098 versus 0.0016 for the winner).

Note that the doubling-optimal shape has 604,800 parameters and the
squaring-optimal shape has 6,433,024. Some of that gap is capacity, but
capacity alone does not explain it: at a fixed 600k budget, 32 layers at dim
64 (1.6M parameters) reaches 0.8485 while 16 layers at dim 256 (12.7M
parameters) reaches only 0.8380. Depth buys more than parameters do.

## Caveats

- The exact-zero stopping rule never fires for squaring, so the doubling
  study's primary metric could not be reused. Accuracy at a fixed sample
  budget is a different question and the two sets of numbers are not directly
  comparable.
- Single-seed coarse sweeps carry roughly ±0.03–0.05 accuracy of noise. The
  depth and width conclusions are far larger than that; the batch-size
  conclusion is deliberately stated as a plateau rather than a point estimate.
- The 40-layer point (0.8234) is out of line with its 32- and 48-layer
  neighbours and is most likely noise, not a real dip.
- Learning rate was held at 0.002 throughout. A deeper, wider model may prefer
  a different learning rate, and that interaction was not explored.
- Sweeps ran up to ten processes concurrently on one GPU, so
  `elapsed_seconds` in the database reflects contention and should not be used
  to compare configurations. Sample counts and accuracies are unaffected.
- Conclusions are measured at `--modulus-bits 9,10`. The direction of the
  shift (deeper, wider) is expected to hold at larger moduli, but the specific
  optima were not re-measured there.

## Reproduction

> **The script's defaults do not reproduce these results on their own.**
>
> The *model* defaults are the confirmed winner — batch size 64, 32 layers,
> hidden dimension 128, no linear biases, 9,375 steps. But `--modulus-bits`
> intentionally keeps the inherited `10,11,12,13` default, which is **not**
> the pool any number in this document was measured at.
>
> Squaring does not learn at `10,11,12,13`. It stays at the
> uniform-prediction plateau (loss ~2.12, 0.16% exact accuracy) regardless of
> training length. **Every result here requires passing `--modulus-bits 9,10`
> explicitly.** A bare `uv run python experiments/simple/x_squared_modN.py`
> trains a correctly shaped model on a problem it cannot currently solve, and
> will report near-zero accuracy. That is expected, not a regression.

Also note that `--steps` here is the normal termination path rather than a
safety ceiling, because the three-zero-loss rule never fires on squaring.

The confirmed winner, stated explicitly:

```bash
uv run python experiments/simple/x_squared_modN.py \
  --batch-size 64 \
  --steps 9375 \
  --num-layers 32 \
  --hidden-dim 128 \
  --num-heads 4 \
  --no-linear-bias \
  --attention-mode bidirectional \
  --attend-to-bos \
  --attention-window full \
  --modulus-bits 9,10 \
  --modulus-count 0 \
  --pool-seed 45 \
  --learning-rate 0.002 \
  --seed 1337 \
  --eval-x-per-modulus 0 \
  --device cuda \
  --tag sq_repro
```

Raw runs, source snapshots, arguments, and result payloads are in
`experiments/results.sqlite3`. This study is experiment run IDs 1–73; the
three-seed confirmation is IDs 59–73.
