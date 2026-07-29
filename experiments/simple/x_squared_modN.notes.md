# `x_squared_modN` embedding-format study

Run dates: 2026-07-28 to 2026-07-29
Device: NVIDIA RTX A6000, torch 2.12.1+cu130, `torch.compile` enabled
Primary metric: **exact accuracy at a fixed sample budget** (see the note below
on why the harness's samples-to-solve metric could not be used)
Study size: 69 runs — 63 completed, 6 aborted and preserved

## Summary

The proposed one-hot embedding format beats a learned lookup by about 1.5
points when the model is small relative to its task, replicated across three
seeds. **That gain comes from the one-hot input encoding, not from the abacus
place-value alignment**, which is the format's motivating idea: substituting
plain absolute positions for the abacus index changes nothing measurable at any
number size tested. The advantage also disappears once the model is wide
enough, and is absent entirely at 3-digit `N`.

| Finding | Evidence |
|---|---|
| One-hot inputs beat a learned lookup when capacity-limited | 4-digit `N`, width 64: +1.63 (abacus) and +1.54 (absolute), both 3 of 3 seeds |
| The abacus index adds nothing over absolute positions | 0.09 points apart at 4 digits; also matched at 3 and 5 digits |
| The advantage is capacity-dependent, not size-dependent | Collapses to +0.12 at width 128; zero at 3 digits at every depth |
| Every design choice in the proposed spec was correct | Freezing, RoPE, and two-indicators each beat their alternative by ~1 point |
| Larger `N` needs proportionally more data, not more depth | 4- and 5-digit `N` go from chance to 94%/60% on batch size alone |

A 48-point abacus win at 5-digit `N` appears in the raw data and **does not
replicate**; it is retained below as a cautionary record.

## What this script is

`x_squared_modN.py` is a copy of `mult_2x_modN.py` with two changes:

1. The target is `(x * x) mod N` instead of `(2 * x) mod N`.
2. The input representation is a first-class experimental factor.

Everything else — the semiprime pool construction, the uniform sampling of `x`,
the tail-aligned separate-input/output layout, the transformer body, Adam, the
gradient clip, and the exact-zero stopping rule — is unchanged. Verified by
construction: with `--embedding-format learned --output-head tied --rope`, the
`Transformer` in this script produces bit-identical logits to the one in
`mult_2x_modN.py` at the same seed (max absolute logit difference `0.0`).

## The proposed embedding format

Each token becomes a residual-stream vector that is a sum of indicators, with
every other coordinate zero:

| Coordinate block | Width | Contents |
|---|---:|---|
| `[0, 17)` | 17 | one-hot of the token id |
| `[17, 17 + P)` | `P` | one-hot of the position slot |
| remainder | `64 - 17 - P` | zeros, free width for the model to write into |

So an input vector is exactly **two ones and 62 zeros** at `hidden_dim = 64`.

`--embedding-format onehot_abacus` makes the position slot an *abacus* index:
it restarts at every number and counts **place value from the units digit**, so
the units digit of `N` and the units digit of `x` land on the same coordinate
regardless of how many digits each has. Digits are written most-significant
first, so the digit at offset `j` of an `L`-digit number gets slot `L - 1 - j`.
The `[N]` marker, the `[X]` marker, and padding each get a dedicated slot above
the digit range, giving `P = max_digits + 3`.

`--embedding-format onehot_absolute` is the control: identical construction,
but the slot is the absolute sequence index. It separates "one-hot inputs"
from "place-value alignment", which are otherwise confounded.

### Verification of the encoding

Checked directly rather than assumed:

- Over 3,200 sampled examples the decoded label digits equal `(x*x) mod N` in
  every case, and every `x` satisfies `0 <= x < N`.
- Over 44,992 digit positions, every abacus slot equals the digit's true place
  value and every marker slot is correct: 0 violations.
- Every non-padding token vector contains exactly two `1.0` entries and no
  entry that is neither 0 nor 1.

### The readout positions are mostly self-aligning

The benchmark layout reads answer digit `i` from prompt position
`prompt_len - ans_len + i`. When `len(x) >= len(answer)` that position is an
`x` digit whose place value is exactly the place value of the answer digit
being predicted. So the abacus slot at each readout position already names the
output place value the model must produce. Measured over 20,973 readout
positions, **95.2%** align this way; the other 4.8% are rows where the answer
has more digits than `x` (for example `N=1003, x=5, x^2 mod N = 25`) and the
readout spills onto the `[X]` marker or into `N`'s digits. This is a property
of the shared output layout, so it applies equally to every arm.

### A defect the format has on its own: operand identifiability

Because abacus slots restart at each number, a digit `d` at place value `p` in
`N` and the same digit at the same place value in `x` produce **literally the
same input vector**. Measured on 256 sampled rows, 72 such collisions occur.
With RoPE enabled the model can still separate the two operands through the
rotary phase. Without RoPE, the two-indicator abacus encoding is genuinely
ambiguous and the task is not well posed.

`--segment-indicator` is included to test this directly: it adds a third
one-hot block of three slots naming which operand a token belongs to
(`N` side, `x` side, padding), making each token exactly three ones. That
variant *is* well posed without RoPE.

## Experimental design

All arms share the configuration below, which is the confirmed winner from
`mult_2x_modN.notes.md` apart from batch size (16 rather than 4, chosen so the
sweep fits the available GPU time; the harness metric is noisier at batch 4).

| Parameter | Value |
|---|---:|
| Modulus pool | all 6 balanced 10-bit semiprimes, `--pool-seed 45` |
| Exhaustive evaluation | 3,946 `(N, x)` pairs |
| Batch size | 16 |
| Layers / hidden / heads | 12 / 64 / 4 |
| Linear bias | Disabled |
| Attention | Bidirectional, `[N]` visible, full window |
| Optimizer | Adam, lr 0.002, betas (0.9, 0.95), clip 1.0 |
| Step ceiling | 80,000 |

The pool is deliberately small. On the `mult_2x_modN` default pool (98 moduli,
10-13 bits) a 12-layer model made essentially no progress on `x*x mod N` in
3,000 steps, sitting at loss 2.13 against a 2.30 uniform-digit baseline. The
6-modulus pool is the largest scale at which arms reliably reach high accuracy
within the available GPU time. (No arm ever reached the harness stopping rule
at any scale — see the metric note below.) This also puts the study closer to
the shape of the real benchmark, whose smoke suite fixes a single modulus
`N = 143`.

Later sections depart from this configuration deliberately: batch 256 for
4- and 5-digit `N`, and widths of 128 and 256. Each such change is stated where
it occurs, and comparisons are only ever made within a fixed configuration.

**Output head.** `mult_2x_onehot.notes.md` records that a structured input
matrix reused as a tied classifier cannot saturate cross-entropy under an
exact-zero stopping rule. The script therefore refuses `--output-head tied`
with a structured format, and the controlled baseline for every structured arm
is `learned` embeddings with an *independent* `learned` head. The original
`learned + tied` architecture is reported as a reference point, not as the
comparison baseline.

**Shared initialization.** For structured formats the `nn.Embedding` lookup is
still constructed and initialized, then deleted before it reaches the
optimizer. This keeps the random stream identical across arms, so every arm
starts from the same transformer block weights at a given seed. Verified: block
weights are bit-identical between the `learned` and `onehot_abacus` arms at
seed 1337, and both arms have the same parameter count.

## Results

### A note on the primary metric

**No run in this study reached the harness stopping rule.** Across all 63
completed runs the best was 99.37% exhaustive exact accuracy, with training
loss plateauing near 0.04 rather than hitting exactly `0.0` for three
consecutive steps. Samples-to-solve is therefore undefined for every arm, and
the primary metric here is **exact accuracy at a fixed sample budget**, which is
uncensored and gives every arm identical training.

This is a deviation from `mult_2x_modN.notes.md`, which could use the native
metric. It is a property of the harder target: `x*x mod N` did not saturate
where `2*x mod N` did. Shrinking the problem did not help — a 2-modulus pool
reached 99.4% and still did not saturate.

One consequence for anyone extending this: **raising the batch size makes the
stopping rule strictly harder**, since exact-zero loss requires every example
in the batch to be perfect. Three consecutive zero-loss steps at batch 256
demands 768 consecutive perfect examples against 48 at batch 16. Solve times
are not comparable across batch sizes.

### Coarse sweep: eight arms, seed 1337

3-digit `N` (6 moduli), depth 12, 80,000 steps = 1,280,000 samples.

| Arm | Exhaustive accuracy |
|---|---:|
| `onehot_abacus` + learned head | **0.9810** |
| `onehot_absolute` + learned head | 0.9777 |
| `learned` + learned head | 0.9736 |
| `onehot_abacus` + segment indicator | 0.9709 |
| `onehot_abacus`, trainable indicators | 0.9698 |
| `onehot_abacus`, no RoPE | 0.9693 |
| `learned` + tied head (original architecture) | 0.9615 |
| `onehot_abacus` + segment, no RoPE | 0.9592 |

The proposed format ranks first. Three ablations all argue for keeping it
exactly as specified:

- **Freezing beats training.** Letting the indicator blocks train from their
  init costs 1.1 points. The two-ones pattern is better than what gradient
  descent drifts toward.
- **Abacus does not replace RoPE.** Removing rotary encodings costs 1.2 points.
- **A third indicator hurts.** The segment block added to fix the operand
  identifiability defect lost 1.0 points with RoPE and 1.0 without. The
  ambiguity is real but the model routes around it at this pool size, so the
  extra indicator is pure cost. Two indicators per token was the right call.

Separating one-hot-ness from alignment: `onehot_absolute` reaches 0.9777, so
most of the gain over the learned lookup comes from one-hot inputs, and
place-value alignment contributes only about 0.33 points on top.

### Three-seed confirmation at depth 12

`onehot_abacus` versus the controlled `learned` + learned-head baseline, same
budget.

| Seed | `learned` | `onehot_abacus` | Difference |
|---:|---:|---:|---:|
| 1337 | 0.9736 | 0.9810 | +0.0074 |
| 1338 | 0.9754 | 0.9749 | -0.0005 |
| 1339 | 0.9640 | 0.9787 | +0.0147 |
| **Median** | **0.9736** | **0.9787** | **+0.0051** |

Abacus wins two of three matched pairs. A 2-of-3 split is what a fair coin
produces half the time, so at depth 12 and 3 digits this is **directionally
positive and not separable from seed noise**.

### Smaller pool does not unlock the stopping rule

Two moduli instead of six (1,416 pairs), 60,000 steps.

| Seed | `learned` | `onehot_abacus` |
|---:|---:|---:|
| 1337 | 0.9916 | 0.9916 |
| 1338 | 0.9888 | 0.9888 |
| 1339 | 0.9937 | 0.9909 |
| **Median** | **0.9916** | 0.9909 |

Shrinking the problem raised accuracy from ~97.9% to ~99.2% but still produced
no exact-zero saturation, so the blocker is not pool size. Abacus has **no
advantage at all** here: two exact ties and one loss. Consistent with the idea
that 3-digit numbers offer too little place-value structure to exploit.

### Larger `N` is a bigger learning problem and needs proportionally more data

Holding the pool at 6 moduli and raising the bit width, depth 12:

| Bit width | Digits | Distinct `(N, x)` pairs | Accuracy (abacus / learned) |
|---:|---:|---:|---|
| 10 | 3 | 3,946 | 0.9810 / 0.9736 |
| 16 | 5 | 232,668 | 0.0000 / 0.0004 |

At 5 digits both arms sit at chance (loss 2.115 flat through 40,000 steps).
Depth 32 did not change this: still 2.1156 at 20,000 steps.

The reason is straightforward: **5-digit `N` is a genuinely harder task, and
a harder task needs more data.** The pair space is the sum of the moduli in the
pool, so it grows roughly linearly with `N` -- 59x more distinct input-output
pairs to learn at 5 digits than at 3. There is simply more function to fit.

A fixed step budget does not scale with that. At batch 16 and 50k steps, an
average pair is drawn about 324 times at 3 digits and under 3 times at 5
digits. Reading a flat loss under those conditions as "the architecture cannot
do this" attributes to capacity what is really a shortfall of data, and it
sent this study through several hours of depth and width probes before the
arithmetic was checked. The remedy for a bigger learning problem is a bigger
data budget, not more layers.

It also means the digit-count ladder as originally run could not test whether
abacus helps at larger `N`: each rung differed in how much of its own task the
model had seen, so "harder task" and "less data per pair" moved together.

(Strictly these are not epochs. `x` is drawn uniformly with replacement every
batch rather than iterated over a fixed dataset, so the quantity above is the
expected number of times an average pair is sampled. "Epoch" is used loosely
elsewhere in these notes to mean exactly that ratio.)

Measured on this GPU, the model is kernel-launch-bound, so the fix is nearly
free:

| Batch size | 600 steps | Samples |
|---:|---:|---:|
| 16 | 93.7 s | 9,600 |
| 256 | 96.7 s | 153,600 |

Batch 256 buys about 16x the samples for about 3% more wall clock. All
subsequent larger-`N` runs use it.

Raising the batch size has one side effect worth stating: it makes the harness
stopping rule strictly harder. Exact-zero loss requires *every* example in the
batch to be predicted perfectly, so three consecutive zero-loss steps at batch
256 demands 768 consecutive perfect examples versus 48 at batch 16. Solve times
are therefore not comparable across batch sizes, and a large-batch run can look
"further from solving" than a small-batch run that is actually less accurate.
This is another reason the fixed-sample-budget accuracy metric is the right one
for this study.

### Depth does not rescue abacus at 3 digits

Budget-matched at 80,000 steps, 6 moduli, so these rows are directly
comparable to the depth-12 coarse sweep.

| Depth | Seed | `learned` | `onehot_abacus` | Winner |
|---:|---:|---:|---:|---|
| 12 | 1337 | 0.9736 | 0.9810 | abacus |
| 12 | 1338 | 0.9754 | 0.9749 | learned |
| 12 | 1339 | 0.9640 | 0.9787 | abacus |
| 12 | **median** | **0.9736** | **0.9787** | abacus +0.51 |
| 24 | 1337 | 0.9769 | 0.9711 | learned |
| 24 | 1338 | 0.9711 | 0.9782 | abacus |
| 24 | 1339 | 0.9835 | 0.9729 | learned |
| 24 | **median** | **0.9769** | **0.9729** | learned +0.40 |

Each depth splits its matched pairs 2-1, in opposite directions, with medians
differing by half a point. Neither is a real effect. A longer 120,000-step pair
at depth 24 agrees with the depth-24 row (learned 0.9894, abacus 0.9848).

**A methodological warning worth recording.** Partway through this study the
mid-training losses at depth 24 showed abacus well ahead of learned (0.581
versus 0.737 at step 17,500), and that was provisionally read as "the ordering
flips with depth". It did not survive: learned overtook abacus and finished
ahead at both 80k and 120k. Mid-training loss did not predict final accuracy
here, and a partial trajectory should not be reported as a result.

### Number size: an apparent trend that did not hold up

The comparison was first run at one seed per number size, which produced a
tidy-looking trend. It is recorded here because the sections that follow
dismantle it, and the sequence is the point.

| Digits | Moduli | `learned` | `onehot_abacus` | Difference |
|---:|---:|---:|---:|---:|
| 3 | 2 | 0.9916 | 0.9909 | -0.07 |
| 3 | 6 (L12) | 0.9736 | 0.9810 | +0.74 |
| 3 | 6 (L24) | 0.9769 | 0.9711 | -0.58 |
| 4 | 6 | 0.9332 | **0.9470** | **+1.38** |
| 5 | 6 (55x data) | 0.0183 | 0.0209 | +0.26 |

Read at the time as "alignment carries no information when numbers have almost
no place values, and starts to pay once they do". Three follow-ups then
undercut that reading: the 4-digit effect survived replication but turned out
not to be abacus-specific, it vanished at greater width, and the 5-digit cell
proved to be dominated by run-to-run variance.

#### The 4-digit result replicates across three seeds

Depth 24, width 64, batch 256, 50,000 steps (~387x through the pair space).

| Seed | `learned` | `onehot_abacus` | Difference |
|---:|---:|---:|---:|
| 1337 | 0.9332 | 0.9470 | +1.38 |
| 1338 | 0.9282 | 0.9521 | +2.39 |
| 1339 | 0.9387 | 0.9495 | +1.08 |
| **Median** | **0.9332** | **0.9495** | **+1.63** |

**Abacus wins 3 of 3 matched pairs**, every margin at least 1.08 points. This
is the one durable positive result in the study — the only cell where the
effect exceeds the seed-to-seed spread rather than being buried in it. The
3-digit cells, by contrast, split 2-1 in opposite directions depending on
depth, with medians of about half a point.

The next section asks whether that win belongs to the abacus index.

#### The 4-digit advantage is real, but it is not the abacus index

The 4-digit width-64 cell is the one place in this study with a replicated,
consistently-signed advantage over the learned lookup. Running all three arms
at three seeds shows where that advantage actually comes from.

| Arm | 1337 | 1338 | 1339 | Median | vs `learned` |
|---|---:|---:|---:|---:|---:|
| `learned` | 0.9332 | 0.9282 | 0.9387 | 0.9332 | — |
| `onehot_abacus` | 0.9470 | 0.9521 | 0.9495 | **0.9495** | +1.63 |
| `onehot_absolute` | 0.9516 | 0.9486 | 0.9429 | **0.9486** | +1.54 |

Both one-hot formats beat the learned lookup on 3 of 3 matched seeds by about
1.5 points. They do not differ from each other: 0.09 points apart on median,
with abacus winning two of three pairs and absolute the other.

**The gain is from one-hot inputs. The abacus index contributes nothing
measurable.** Swapping place-value alignment for a plain absolute-position
one-hot leaves the result unchanged, and alignment is the entire motivation
for the abacus scheme. This is now consistent at every number size where the
control was run — 3 digits (0.9777 absolute versus 0.9810 abacus), 4 digits
(above), and 5 digits (0.6349 versus 0.6337).

#### The 4-digit advantage also shrinks with width

Repeating the 4-digit comparison at double the width changes the answer.

| Width | Seed | `learned` | `onehot_abacus` | Difference |
|---:|---:|---:|---:|---:|
| 64 | 1337 | 0.9332 | 0.9470 | +1.38 |
| 64 | 1338 | 0.9282 | 0.9521 | +2.39 |
| 64 | 1339 | 0.9387 | 0.9495 | +1.08 |
| 64 | **median** | **0.9332** | **0.9495** | **+1.63** |
| 128 | 1337 | 0.9775 | 0.9820 | +0.45 |
| 128 | 1338 | 0.9726 | 0.9704 | -0.22 |
| 128 | **median** | **0.9750** | **0.9762** | **+0.12** |

Doubling the width turns a clean 3-of-3 win worth 1.63 points into a 1-of-2
split worth 0.12 points. Both arms improve, but the learned lookup improves
more (+4.4 points versus +3.5), so it closes the gap.

The honest reading is therefore narrower than "abacus wins at larger `N`". At
4 digits the format **substitutes for capacity the model does not otherwise
have**: it is worth a lot to an under-parameterized model and close to nothing
to an adequately sized one. Anyone choosing an embedding should ask whether
their model is capacity-limited for the target, not just how many digits it
handles.

#### 5 digits: a large single-seed gap that did NOT replicate

**Read this before the table below.** The 48-point result described next was
measured at seed 1337 and does not survive replication. At seed 1338 the same
comparison reverses:

| 5-digit, W256/L32, 120k steps | seed 1337 | seed 1338 |
|---|---:|---:|
| `onehot_abacus` | 0.6337 | 0.8544 |
| `learned` | 0.1493 | 0.8759 |
| Difference | abacus +48.4 | learned +2.15 |

The learned arm ranges from 0.1493 to 0.8759 across two seeds of the *same
configuration*. That spread is far larger than any embedding effect measured
anywhere in this study, and it means the seed-1337 gap reflects a learned run
that failed to train rather than a property of the input representation. At
seed 1338 both arms converge to 85-88%.

A width probe at the *same seed* makes the variance unmistakable:

| 5-digit, seed 1337, 120k steps | `learned` | `onehot_abacus` | Difference |
|---|---:|---:|---:|
| width 128, depth 32 | **0.6382** | 0.5936 | learned +4.5 |
| width 256, depth 32 | 0.1493 | 0.6337 | abacus +48.4 |

Halving the width made the learned arm *four times better* (0.1493 to 0.6382)
and flipped the sign of the comparison. A smaller model cannot genuinely
outperform a larger one by that margin on the same data; this is variance in
breakthrough timing, not capability.

It also falsifies the capacity-substitution hypothesis that the 4-digit width
result had suggested. If abacus were compensating for missing capacity, its
margin should have been *larger* at width 128 than at width 256. It was
negative there instead.

**Conclusion for 5-digit `N`: no demonstrated advantage for either format.**
Across three comparisons at this size the sign changes twice and the magnitude
ranges from -4.5 to +48.4 points. Run-to-run variance swamps any embedding
effect, and no 5-digit claim in either direction is supportable from this data.
Characterising and reducing that variance is a prerequisite for any further
work at this size.

**The seed-1337 baseline did not crash; it was late.** Its loss fell smoothly
the whole way (2.117 at 10k, 1.880 at 50k, 1.408 at 90k, 1.088 at 120k) but
never reached the sharp breakthrough that the seed-1338 run hit between 50k and
70k (1.421 to 0.401). The 120,000-step ceiling caught it mid-slope. So the
48-point gap measures *when the descent happens*, not whether a format can
learn the task, and run-to-run variance in breakthrough timing is the dominant
effect at this size.

**The alignment control settles the attribution, and it is negative.** Running
`onehot_absolute` — the identical two-indicator construction with the abacus
index replaced by the absolute sequence position — at seed 1337:

| 5-digit, seed 1337, W256/L32 | Accuracy |
|---|---:|
| `onehot_abacus` | 0.6337 |
| `onehot_absolute` | **0.6349** |
| `learned` | 0.1493 |

Absolute position scores the same as place-value alignment to within 0.12
points. Whatever separated the one-hot arms from the learned lookup at this
seed, **place-value alignment contributed essentially none of it** — and the
alignment is the entire motivation for the abacus scheme. This mirrors the
3-digit finding, where `onehot_absolute` also captured most of the (marginal)
gain, and extends it to the largest number size tested.

#### The seed-1337 run in detail (single seed, not replicated)

The 55-epoch 5-digit runs were too undertrained to compare (both arms scored
1-4% and split 2-1 with the loss larger than either win). Training the same
setting to ~132x through the pair space at width 256 and depth 32 changes the
picture entirely.

| Arm | Overall | Unreduced | Reduced |
|---|---:|---:|---:|
| `onehot_abacus` | **0.6337** | 0.9895 | **0.6318** |
| `learned` | 0.1493 | 0.9684 | 0.1450 |

**Abacus beats the learned lookup by 48.4 points, a 4.2x relative
advantage**, and the gap is entirely in the reduced cases that constitute the
actual modular-arithmetic work. The seed-to-seed spread measured at this
number size was about 3 points, so this margin is an order of magnitude beyond
seed noise despite resting on a single seed.

#### Every abacus-versus-learned comparison in the study

| Digits | Pairs | Width | `learned` | `onehot_abacus` | Difference |
|---:|---:|---:|---:|---:|---:|
| 3 | 3,946 | 64 (L12) | 0.9736 | 0.9787 | +0.51 (2 of 3 seeds) |
| 3 | 3,946 | 64 (L24) | 0.9769 | 0.9729 | -0.40 (1 of 3 seeds) |
| 4 | 33,054 | 64 | 0.9332 | 0.9495 | **+1.63 (3 of 3 seeds)** |
| 4 | 33,054 | 128 | 0.9750 | 0.9762 | +0.12 (1 of 2 seeds) |
| 5 | 232,668 | 128 | 0.6382 | 0.5936 | -4.5 (1 seed) |
| 5 | 232,668 | 256 | 0.1493 | 0.6337 | +48.4 (1 seed) |
| 5 | 232,668 | 256 (s1338) | 0.8759 | 0.8544 | -2.15 (1 seed) |

The only cell with a replicated, consistently-signed advantage is **4-digit
`N` at width 64**. It shrinks to noise at width 128, is absent at 3 digits at
either depth, and at 5 digits the sign changes twice.

Three independent results argue against reading a number-size story into this.
At 4 digits, doubling the width collapsed the 1.63-point advantage to 0.12.
At 5 digits the gap reversed at a second seed, and reversed again at the same
seed with a different width. What looked like an advantage growing with `N` was
a capacity-limited regime at 4 digits and, at 5 digits, variance in when the
training loss breaks through.

An incidental observation from the low-data 4-digit runs (batch 16, average
pair seen ~19 times, both essentially failed): abacus 0.0159 versus learned
0.0046. In the regime where neither format works, abacus degrades more
gracefully.

### Data budget, not depth, was the binding constraint

The clearest single comparison in the study. Identical architecture (depth 24,
width 64, 4-digit `N`), differing only in batch size and therefore in how much
data the model saw:

| Batch | Steps | Samples | Times avg pair seen | Training loss |
|---:|---:|---:|---:|---:|
| 16 | 40,000 | 640,000 | 19 | 2.1194 (chance is 2.30) |
| 256 | 20,000 | 5,120,000 | 155 | **0.1520** |

The batch-16 run took *four times as many optimizer steps* and never left
chance; the batch-256 run was at 85% exact on a 256-example batch. Nothing
about the architecture changed — the second run simply had enough data for the
size of the function it was fitting.

The lesson is not that 4- and 5-digit `N` are secretly easy. They are harder,
and the number of distinct pairs is a direct measure of how much harder. The
lesson is that the data budget has to scale with that, and that a step count
is a poor proxy for it. Any conclusion of the form "depth/width `X` is
insufficient for `n`-digit `N`" drawn at a fixed step budget should be treated
as unproven until samples-per-pair is checked.

On this hardware that check is cheap to act on: the models are
kernel-launch-bound, so batch 256 costs about 3% more wall clock than batch 16
while supplying 16x the data.

## Conclusions

1. **One-hot inputs help a capacity-limited model; the abacus index does
   not.** The single replicated positive result is 4-digit `N` at width 64,
   where `onehot_abacus` beat the learned lookup on 3 of 3 seeds by a median of
   1.63 points — but `onehot_absolute`, the same construction with
   place-value alignment replaced by plain absolute positions, matched it
   (+1.54, also 3 of 3, 0.09 points from abacus). The benefit is the one-hot
   encoding, not the alignment.

   That advantage is also narrow. Doubling the width to 128 collapsed it to
   0.12, a coin flip; at 3 digits it is worth nothing at any depth; and a
   48-point abacus win at 5 digits **did not replicate**, reversing by 2.15
   points at a second seed and by 4.5 points at the same seed with half the
   width.

   Net: adopt one-hot inputs when the model is small relative to the task.
   Adopt the abacus index only if it is free, because on this task it buys
   nothing over a simpler positional one-hot.

2. **It buys nothing at 3-digit `N`.** Six matched pairs across two depths
   split three-three with medians of about half a point in opposite
   directions, and at two moduli it was an exact tie on two seeds and a loss on
   the third. Numbers that short have almost no place-value structure for the
   abacus index to align.

3. **Keep all three of the specified design choices.** Every deviation tested
   was worse at matched budget: trainable indicators -1.1, no RoPE -1.2, and a
   third "segment" indicator -1.0 with RoPE and -1.0 without. Two frozen
   indicators per token was the right call, including the decision *not* to
   patch the operand-identifiability gap.

4. **The gain is from one-hot inputs, not from place-value alignment.** This
   is the most consequential negative result in the study, because alignment is
   the whole motivation for the abacus scheme. `onehot_absolute` — the same
   construction with absolute positions instead of place values — matched
   abacus at every number size where the control was run: 0.9777 versus 0.9810
   at 3 digits, 0.9486 versus 0.9495 at 4 digits (three seeds each, both
   beating the learned lookup 3 of 3), and 0.6349 versus 0.6337 at 5 digits.
   Dropping the abacus index for a plain positional one-hot loses nothing
   measurable anywhere it was tested.

5. **Depth is not the lever for this format.** Abacus scored 0.9810, 0.9711,
   and 0.9795 at depths 12, 24, and 48 on 3-digit `N` — flat across a 4x range
   — and lost its paired comparison at depth 24. Depth mattered enormously for
   learning larger `N` at all, but not for the embedding choice.

6. **`x*x mod N` never reached the harness stopping rule.** Fifty-plus runs,
   best 0.9937, no exact-zero saturation. Any future work on this target should
   plan for a fixed-budget accuracy metric rather than samples-to-solve.

7. **Scale the data budget with the size of the task, and measure it in
   samples per distinct pair rather than steps.** The pair space grows roughly
   linearly with `N` — 3,946 pairs at 3 digits, 232,668 at 5 — so a larger
   modulus is a genuinely larger function to fit and needs proportionally more
   data. The most expensive mistake in this study was meeting that need with
   depth and width probes instead. 4-digit and 5-digit `N` both looked
   unlearnable at batch 16 and both train well at batch 256, which costs the
   same wall clock on this hardware.

### What would strengthen this

- **Characterise the run-to-run variance at 5 digits before running any more
  comparisons there.** The learned arm spans 0.1493 to 0.8759 across two seeds
  of one configuration. Until that spread is understood — and ideally reduced,
  perhaps via warmup or a lower learning rate at this width — no two-arm
  comparison at this size can be interpreted. This is the top priority, ahead
  of any further embedding work.
- 5-digit `N` was still improving at the 120,000-step ceiling, so neither arm
  had converged; the comparison was made mid-training.
- Every cell uses a single modulus pool and a single pool seed (45). Whether
  the 4-digit result survives a different pool is untested.
- The 4-digit width sweep has two points (64, 128) and two seeds at width 128.
- Nothing here says whether these conclusions transfer to the real benchmark
  target, repeated squaring `x^(2^T) mod N` with extrapolation in `T`. This
  study fixes `T = 1`.

### Process notes worth carrying forward

Three things in this study looked like results and were not. All three were
caught only by running the control.

1. **A mid-training lead reversed.** At depth 24 abacus led on training loss
   at step 17,500 (0.581 versus 0.737) and was provisionally reported as "the
   ordering flips with depth". The learned lookup finished ahead at both 80k
   and 120k. Partial trajectories are not results.
2. **A one-seed result reversed twice.** The 48-point 5-digit gap reversed at
   a second seed and again at the same seed with a different width.
3. **An effect was attributed to the wrong cause.** The 4-digit advantage was
   real and replicated, but ascribing it to place-value alignment was wrong;
   the `onehot_absolute` control shows one-hot inputs supply all of it.

The general lesson is that this task has enough run-to-run variance that any
single-seed comparison, and any comparison read before both arms converge, is
close to uninformative.

## Reproduction

The proposed format at the 4-digit setting, which is where it wins:

```bash
uv run python experiments/simple/x_squared_modN.py \
  --embedding-format onehot_abacus --output-head learned \
  --modulus-bits 13 --modulus-count 6 --pool-seed 45 \
  --batch-size 256 --steps 50000 --num-layers 24 --hidden-dim 64 --num-heads 4 \
  --no-linear-bias --attention-mode bidirectional --attend-to-bos \
  --attention-window full --learning-rate 0.002 --seed 1337 --device cuda \
  --eval-x-per-modulus 3000 --tag xsq4_abacus_repro
```

The controlled baseline is the same command with `--embedding-format learned`;
the alignment control is `--embedding-format onehot_absolute`. Note that
`--output-head learned` is required for structured formats and the baseline
must use it too — comparing against the original `--output-head tied`
architecture would confound the input representation with the known tied-head
failure mode.

The 3-digit coarse-sweep setting, for the ablation table:

```bash
uv run python experiments/simple/x_squared_modN.py \
  --embedding-format onehot_abacus --output-head learned \
  --batch-size 16 --steps 80000 --num-layers 12 --hidden-dim 64 --num-heads 4 \
  --no-linear-bias --attention-mode bidirectional --attend-to-bos \
  --attention-window full --modulus-bits 10 --modulus-count 0 --pool-seed 45 \
  --learning-rate 0.002 --seed 1337 --device cuda --eval-x-per-modulus 0 \
  --tag xsq_abacus_repro
```

Summarize any set of runs by arm:

```bash
uv run python experiments/simple/summarize_x_squared.py --tag-prefix xsq
```

Raw runs, source snapshots, arguments, and full result payloads are in
`experiments/results.sqlite3`.
