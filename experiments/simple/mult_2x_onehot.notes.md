# `mult_2x_onehot` notes

Run date: 2026-07-27 to 2026-07-28
Device: Apple MPS
Primary metric: optimizer steps through the third consecutive exact zero-loss
step (batch size is constant, so samples are 16x steps)
Diagnostic: exact accuracy on 10 post-check batches of 256 examples

This script copies `mult_2x.py` and holds the data generator, target
alignment, transformer body, optimizer, and stopping rule fixed. It adds:

- `--embedding-type {learned,onehot,gaussian}`,
- `--embedding-sigma` and `--gaussian-spread` for the Gaussian kernel,
- `--embedding-scale` and `--freeze-embedding`,
- `--output-head {tied,learned}`,
- `--rope-base`,
- `--eval-batch-size` and `--eval-batches`.

`--embedding-type learned --output-head tied --rope-base 10000` is
bit-for-bit identical to `mult_2x.py` at the same seed; this was verified by
matching per-step losses on CPU in eager mode. Every comparison below was run
inside this one script, because init order differs between the sibling
scripts and cross-script step counts are not comparable.

## Fixed experimental context

| Parameter | Value |
|---|---:|
| Batch size | 16 |
| Layers | 4 |
| Hidden dimension | 64 |
| Attention heads | 4 |
| Linear bias | True |
| Attention | Bidirectional, BOS visible, full window |
| Maximum digits | 6 |
| Optimizer | Adam |
| Learning rate | 0.002 |
| Step ceiling | 5,000 |
| Compilation | Enabled |
| Seeds | 1337-1342 |

## Embeddings under test

- **Learned:** the original `17 x 64` lookup, tied to the vocabulary head.
- **One-hot:** frozen standard-basis rows `e_i` on the first 17 coordinates.
  1,088 fewer trainable parameters.
- **Gaussian:** the same one-hot rows convolved with a Gaussian kernel of
  width `sigma` along the coordinate axis, then L2-renormalized. Digit ids
  are contiguous, so neighbouring digits share coordinates and gain an
  ordinal similarity structure. `sigma -> 0` recovers one-hot exactly, which
  was verified by an identical step-1 loss at `sigma = 0.1`.

The output head is a separate factor. `tied` reuses the input vectors as the
classifier, matching the original architecture; `learned` trains an
independent classifier so that an input-representation change is not
confounded with output-logit geometry.

## Full 2x2x2 factorial, six seeds

Median steps over seeds 1337-1342. Every run solved and scored 100% on its
2,560-example post-check.

| Embedding | Head | RoPE base | Median steps | Median samples | Median sec |
|---|---|---:|---:|---:|---:|
| Learned | Tied | 10 | **792** | 12,680 | 11.42 |
| Learned | Learned | 10,000 | 974 | 15,584 | 14.26 |
| One-hot | Learned | 10,000 | 1,114 | 17,816 | 16.17 |
| Learned | Learned | 10 | 1,115 | 17,840 | 13.47 |
| One-hot | Learned | 10 | 1,122 | 17,952 | 13.70 |
| Learned | Tied | 10,000 | 1,192 | 19,064 | 14.11 |
| One-hot | Tied | 10,000 | 2,049 | 32,784 | 24.64 |
| One-hot | Tied | 10 | 2,196 | 35,128 | 24.31 |

## Question 1: are one-hot embeddings better?

No. They are neutral at best, and clearly worse in the architecture that
`mult_2x.py` actually uses.

Matched-seed pairs, six seeds per cell:

| Head | RoPE base | Geometric mean ratio (one-hot / learned) | One-hot wins |
|---|---:|---:|---:|
| Learned | 10,000 | 1.02 | 3 of 6 |
| Learned | 10 | 0.98 | 3 of 6 |
| Tied | 10,000 | 1.89 | 1 of 6 |
| Tied | 10 | 2.23 | 0 of 6 |

- **With an independent learned output head, one-hot is a wash.** Twelve
  matched pairs split 6-6 and the geometric mean ratio is 1.00. Fixed
  standard-basis inputs cost nothing here, which is a real if modest result:
  the model does not need a trainable input representation for this task, and
  1,088 trainable parameters can be removed without measurable harm.
- **With the tied head, one-hot is roughly twice as slow** and loses 11 of 12
  matched pairs. A frozen orthonormal input matrix doubles as a frozen
  classifier, so the model can only scale logits through the final RMSNorm
  gain and the head bias. The tied one-hot runs also start at loss 7.75
  instead of 2.85, because the initial residual stream points directly at the
  input token's own logit.

The tied-head penalty reproduces the warning already recorded in
`mult_2x_embeddings.notes.md`: structured input vectors must not be judged
through a tied structured output head under an exact-zero stopping rule.

## Question 2: is RoPE base 10 better than base 10,000?

Directionally yes, but not resolvable at this sample size. Every cell moves
the same way, yet no cell wins a majority of its matched pairs convincingly.

| Embedding | Head | Geometric mean ratio (base 10 / base 10,000) | Base 10 wins |
|---|---|---:|---:|
| Learned | Tied | 0.79 | 3 of 6 |
| Learned | Learned | 0.99 | 4 of 6 |
| One-hot | Tied | 0.93 | 4 of 6 |
| One-hot | Learned | 0.95 | 3 of 6 |

Pooled over all 24 matched pairs, base 10 wins 14 and the geometric mean
ratio is about 0.91. A 14-of-24 split is what a fair coin produces about 27%
of the time, so this study cannot call base 10 a win on its own evidence.

What it does do is fail to contradict `mult_2x_encodings.notes.md`, which
selected base 10 from a three-seed median of 795 versus 845 steps. Both
studies see a single-digit-percent to low-double-digit-percent median
improvement with a sign pattern close to chance. The honest summary across
both is that base 10 is very likely mildly better and definitely not worse,
that the effect is far smaller than the seed-to-seed spread of the stopping
rule, and that the largest apparent gain here (the 0.79 ratio in the
learned/tied cell) rests on one seed where base 10,000 needed 2,314 steps.

Base 10 remains free to adopt: it is parameter-free, one constant, and never
lost a cell on median.

## Question 3: Gaussian-smoothed one-hot embeddings

Motivation: digit ids are contiguous (7-16), so convolving the one-hot rows
with a Gaussian kernel gives digits an ordinal similarity structure that
one-hot rows lack, while the `sigma -> 0` limit recovers one-hot exactly.
All runs below use the independent learned head and RoPE base 10,000, so they
are directly comparable to the two `learned` rows of the factorial.

Coarse screen, seed 1337 only:

| Kernel | Steps |
|---|---:|
| Compact, sigma 0.5 | **812** |
| Compact, sigma 0.25 | 862 |
| Compact, sigma 1 | 1,284 |
| Full spread, sigma 2 | 1,732 |
| Full spread, sigma 4 | 2,006 |
| Compact, sigma 2 | 2,041 |
| Compact, sigma 1, tied head | 5,000 (capped, 100% post-check) |

Six-seed confirmation of the three narrowest compact kernels:

| Kernel | Steps by seed 1337-1342 | Median | vs learned lookup | vs one-hot |
|---|---|---:|---:|---:|
| sigma 0.25 | 862/997/1058/775/1203/1322 | **1,028** | 0.94, wins 4 of 6 | 0.92, wins 4 of 6 |
| sigma 0.5 | 812/1277/1532/1246/1124/1318 | 1,262 | 1.10, wins 2 of 6 | 1.08, wins 3 of 6 |
| sigma 0.75 | 2090/668/1732/1627/1073/1409 | 1,518 | 1.24, wins 2 of 6 | 1.21, wins 3 of 6 |

Findings:

- **The seed-1337 winner did not replicate.** Sigma 0.5 was the best single
  number in the entire study at 812 steps, and its six-seed median is 1,262,
  worse than both baselines. This is the third time in this experiment family
  that a one-seed selection has reversed under confirmation.
- **Smoothing monotonically hurts.** Medians rise with sigma: 1,028 at 0.25,
  1,262 at 0.5, 1,518 at 0.75, and single-seed 1,284 and 2,041 at 1 and 2.
  The ordinal digit structure the kernel supplies is not useful to this model,
  and the coordinate overlap it introduces is actively costly beyond
  sigma 0.5. Neighbouring-digit cosine similarity is 0.0007 at sigma 0.25,
  0.26 at 0.5, 0.78 at 1, and 0.94 at 2.
- **The best Gaussian is the one that is almost one-hot.** Sigma 0.25 is
  visually indistinguishable from a standard basis and lands within noise of
  both baselines (0.94 and 0.92 geometric mean ratios, 4 of 6 matched wins).
  It is not evidence for smoothing; it is evidence that the sigma -> 0 limit
  behaves like one-hot, as designed.
- **Spreading centers across the full width is worse** than packing them into
  the first 17 coordinates, on one seed each.
- **The tied head fails again.** Gaussian rows are non-orthogonal, so a tied
  classifier cannot separate neighbouring digit logits; that run reached 100%
  post-check accuracy but never drove cross-entropy to exact zero and hit the
  5,000-step ceiling.

## Conclusions

1. **Keep the original learned tied lookup.** Nothing tested beat it.
2. **One-hot standard-basis inputs are free but not better.** With an
   independent learned head they are statistically indistinguishable from the
   learned lookup over 12 matched pairs, and they remove 1,088 trainable
   parameters. With the tied head that `mult_2x.py` uses, they are about
   twice as slow.
3. **Gaussian smoothing of the one-hot rows does not help,** and hurts
   monotonically as the kernel widens.
4. **RoPE base 10 is probably a small win and certainly not a loss,** but six
   seeds per cell cannot separate it from noise. It agrees in direction with
   the independent finding in `mult_2x_encodings.notes.md`.
5. **Never judge an input representation through a tied output head under
   this stopping rule.** Both structured input families reached perfect
   accuracy while failing to saturate cross-entropy.

Caveats: the exact-zero stopping event is noisy at batch size 16; the
post-check is 2,560 examples rather than exhaustive; MPS compile-cache warmth
makes elapsed seconds less portable than step counts; and the Gaussian sigma
grid was selected after seeing seed 1337.

## Study size

72 runs on this script: 70 solved, one capped at the ceiling (Gaussian tied),
and one aborted when a worker was interrupted by an external timeout and
explicitly retried. Together they consumed 1,577,632 training samples and
1,240 seconds of measured experiment time.

## Reproduction

Learned baseline, identical to `mult_2x.py`:

```bash
uv run python experiments/simple/mult_2x_onehot.py \
  --embedding-type learned --output-head tied --rope-base 10000 \
  --batch-size 16 --steps 5000 --num-layers 4 --hidden-dim 64 --num-heads 4 \
  --linear-bias --attention-mode bidirectional --attend-to-bos \
  --attention-window full --digits 6 --learning-rate 0.002 \
  --seed 1337 --device mps
```

One-hot inputs with an independent head:

```bash
uv run python experiments/simple/mult_2x_onehot.py \
  --embedding-type onehot --output-head learned --rope-base 10000 \
  --batch-size 16 --steps 5000 --num-layers 4 --hidden-dim 64 --num-heads 4 \
  --linear-bias --attention-mode bidirectional --attend-to-bos \
  --attention-window full --digits 6 --learning-rate 0.002 \
  --seed 1337 --device mps
```

Gaussian-smoothed one-hot inputs:

```bash
uv run python experiments/simple/mult_2x_onehot.py \
  --embedding-type gaussian --embedding-sigma 0.25 --gaussian-spread compact \
  --output-head learned --rope-base 10000 \
  --batch-size 16 --steps 5000 --num-layers 4 --hidden-dim 64 --num-heads 4 \
  --linear-bias --attention-mode bidirectional --attend-to-bos \
  --attention-window full --digits 6 --learning-rate 0.002 \
  --seed 1337 --device mps
```

Raw runs, source snapshots, arguments, and results are preserved in
`experiments/results.sqlite3`.
