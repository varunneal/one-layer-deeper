# `mult_2x_modN_abacus` — abacus one-hot embeddings vs learned embeddings + RoPE

Run date: 2026-07-28
Device: Apple MPS (single GPU; runs shared the device, 3-6 concurrent)
Script: `experiments/simple/mult_2x_modN_abacus.py`
Primary metric: steps and samples through the third consecutive step whose
exact, unrounded training loss was `0.0`

## Question

Is an abacus-style input representation — vocabulary one-hot plus a *relative,
per-number* position one-hot — strictly better than the learned embeddings and
RoPE used by `mult_2x_modN.py`?

**Answer: no on the original task, yes on a harder one.** The advantage appears
only when `N` and `x` genuinely misalign, which is what the representation is
built to fix. Part of the naive gap turned out to be an output-head confound and
is excluded below.

## The representation

Every input vector is the sum of two one-hot rows inside the 64-dimensional
residual stream; the remaining dimensions start at zero.

| residual dims | contents |
|---|---|
| `[0, 17)` | vocabulary one-hot (`PAD BOS [N] [X] [T] [ANS] [EOS]` + digits `0`-`9`) |
| `[17, 17 + slots)` | relative position one-hot, restarting at every number |
| rest | zero at initialization |

The position index is the digit's decimal place value, not its offset in the
flattened prompt. For `[N] 8 0 5 1 [X] 4 0 2 5` the slots are
`4 | 3 2 1 0 | 4 | 3 2 1 0`; for `[N] 1 0 7 3 [X] 7` they are
`4 | 3 2 1 0 | 4 | 0`. So `x`'s units digit lands in the same slot as `N`'s units
digit no matter how their lengths differ. `[N]`, `[X]`, and padding share one
extra slot. Exactly two ones per token.

Because answers are tail-aligned to their own prompt, the alignment extends to
the read-out for free: the answer digit of place value *k* is predicted at the
`x` digit that also holds place value *k*.

Both tables are ordinary parameters, so the pattern is an initialization rather
than a constraint unless `--no-embedding-trainable` is passed.

## Arms

All arms live in one script, so every comparison shares a source snapshot.

| `--embedding` | token channel | position channel | head |
|---|---|---|---|
| `learned` | learned `nn.Embedding` | — (RoPE only) | tied by default |
| `onehot` | one-hot | — (RoPE only) | untied |
| `absolute` | one-hot | one-hot on flattened sequence index | untied |
| `abacus` | one-hot | one-hot on per-number place value | untied |

`--embedding learned` reproduces `mult_2x_modN.py` exactly — identical step-1
loss (`2.80214715`). RoPE is retained in every arm; it is an attention-level
mechanism, so these comparisons isolate the input representation.

Fixed everywhere: 12 layers, hidden 64, 4 heads, no linear bias, full
bidirectional attention with `[N]` visible, Adam at 2e-3, batch 16,
`torch.compile` enabled — the confirmed winner from `mult_2x_modN.notes.md`.

## Result 1 — original task: no advantage

`--modulus-bits 10,11,12,13`, 98 moduli, 3-4 digit `N`, exhaustive evaluation
over all 369,762 `(N, x)` pairs.

| Arm | 1337 | 1338 | 1339 | median steps | median samples | solved |
|---|---:|---:|---:|---:|---:|---:|
| abacus | 99,777 | 42,911 | 42,158 | **42,911** | 686,576 | 3/3 |
| learned + RoPE | 43,761 | 48,092 | 41,074 | **43,761** | 700,176 | 3/3 |

Medians differ by under 2%, which is noise at this scale. Every run reached
0.9999-1.0000 exhaustive exact accuracy. Abacus's spread is much wider
(42k-100k vs 41k-48k): seed 1337 took 2.3x its siblings.

At 3-4 digits in a 10-token window, bidirectional attention plus RoPE already
makes alignment easy, so the representation has almost nothing to contribute.

## Result 2 — harder task: abacus wins

`--modulus-bits 14,15,16,17 --modulus-count 128`, 4-, 5-, and 6-digit `N` mixed
in one pool, so `N` and `x` can misalign by up to five positions. Deterministic
evaluation over 32,768 examples, 60,000-step ceiling.

| Arm | 1337 | 1338 | 1339 | solved | median steps (solved only) |
|---|---:|---:|---:|---:|---:|
| **abacus** | 27,842 | 41,907 | 39,978 | **3/3** | **39,978** |
| learned + RoPE, untied head | 47,161 | 58,058 | ceiling | 2/3 | 52,610 |
| learned + RoPE, tied head | ceiling | 56,061 | ceiling | 1/3 | 56,061 |

Post-training quality at the point each run stopped:

| Arm | exact accuracy (3 seeds) | moduli fully solved (3 seeds) |
|---|---|---|
| **abacus** | 0.9997 / 0.9998 / 0.9998 | **0.922 / 0.945 / 0.961** |
| learned + RoPE, untied head | 0.9968 / 0.9992 / 0.9996 | 0.562 / 0.789 / 0.906 |
| learned + RoPE, tied head | 0.9974 / 0.9986 / 0.9989 | 0.688 / 0.695 / 0.734 |

The cleanest strict statement available: **every abacus seed fully solved more
moduli than every baseline seed of either variant**, with no overlap between the
distributions (0.922-0.961 vs 0.562-0.906). Abacus also does this while training
less — its median run stopped at 639,648 samples against 841,752 and 896,976.

### The output-head confound

The one-hot arms untie the LM head, because a tied head would force the
vocabulary read-out through the frozen-shaped one-hot rows. Untying is therefore
bundled with the representation change, and it is not free: on the harder task
the untied learned baseline solved 2/3 while the tied one solved 1/3, and its
best seed improved from a ceiling to 47,161 steps.

So the fair comparison is **abacus vs the untied learned control**, not vs the
original tied baseline. Against the matched control abacus still wins on solve
rate (3/3 vs 2/3), on steps, and on every quality column — but the margin is
smaller than a naive tied-baseline comparison suggests. Reporting the tied
baseline alone would have overstated the effect.

## Reproduction

The script's defaults are now this winning configuration, so the harder-task
abacus arm needs no flags. A bare run reproduces run 490 exactly — identical
step-1 loss `2.80327463`.

```bash
# harder task, abacus (the winning arm)
uv run python experiments/simple/mult_2x_modN_abacus.py \
  --seed 1337 --tag abacus_hard_abacus

# matched control: learned embeddings + RoPE with the same untied head
uv run python experiments/simple/mult_2x_modN_abacus.py \
  --embedding learned --output-head learned \
  --seed 1337 --tag abacus_hard_learneduntied

# original mult_2x_modN.py task, where the two arms tie
uv run python experiments/simple/mult_2x_modN_abacus.py \
  --modulus-bits 10,11,12,13 --modulus-count 0 --eval-x-per-modulus 0 \
  --seed 1337 --tag abacus_h2h_abacus
```

Defaults that changed from `mult_2x_modN.py`, and why:

| Option | Default | Reason |
|---|---|---|
| `--embedding` | `abacus` | the arm under test; wins on the harder task |
| `--output-head` | `auto` -> untied for one-hot arms | a tied head would force the read-out through the one-hot rows |
| `--linear-bias` | disabled | 930,400 vs 1,281,248 samples in `mult_2x_modN.notes.md` |
| `--modulus-bits` | `14,15,16,17` | 4-6 digit pool; the 3-4 digit pool cannot discriminate |
| `--modulus-count` | `128` | keeps the harder pool tractable |
| `--eval-x-per-modulus` | `256` | the harder pool is far too large to evaluate exhaustively |

Batch size stays at 16. `mult_2x_modN.notes.md` found batch 4 better on samples
for the original task, but that was not retested here and batch 16 is what every
measurement above used.

Experiment run IDs: original task 482-488, harder task 489-512.

## Caveats

- Three seeds per arm. The harness metric is noisy — the abacus 99,777-step
  outlier on the original task is a reminder that single seeds prove little.
- Runs shared one MPS GPU with 3-6 concurrent processes, so `elapsed_seconds` is
  not comparable across waves. Steps and samples are.
- Runs 480/481/485 and 491-505 are recorded as `aborted`: the first three were
  killed by session teardown, the rest were killed roughly 75 seconds in after a
  launcher oversubscribed the device with 18 concurrent processes. Neither group
  produced metrics; both are preserved rather than deleted.
- The 60,000-step ceiling on the harder task means baseline "ceiling" entries are
  lower bounds, not measurements. The true baseline medians are worse than the
  solved-only medians tabulated above.
