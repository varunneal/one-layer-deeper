# `mult_2x_embeddings` autoresearch

Run date: 2026-07-27  
Device: Apple MPS  
Primary metric: total training samples through the third consecutive exact
zero-loss step  
Secondary metrics: optimizer steps, measured experiment seconds, and the
160-example post-check

The study recorded 66 valid runs, 2,393,376 training samples, and 1,619.7
measured experiment seconds. Fifty-two runs solved. Fourteen reached the
5,000-step cap. Fifteen earlier queue entries (IDs 329–343) failed at argument
parsing because two shell words were accidentally enqueued as one; they never
created experiment runs and are excluded from every table below.

## Fixed experimental context

Every comparison held the following choices fixed:

| Parameter | Value |
|---|---:|
| Batch size | 16 |
| Layers | 4 |
| Hidden dimension | 64 |
| Attention heads | 4 |
| Linear bias | True |
| Attention | Bidirectional, BOS visible, full window |
| Positional encoding | Original full-head RoPE, base 10,000 |
| Maximum digits | 6 |
| Optimizer | Adam |
| Learning rate | 0.002 |
| Compilation | Enabled |

`mult_2x_embeddings.py --embedding-type learned --output-head embedding`
is bit-for-bit identical to `mult_2x.py` at the same seed. The original RoPE
tables, `apply_rope`, attention implementation, and attention call path were
not changed.

## Embedding methods

The original model uses a learned `17 x hidden_dim` categorical lookup table
tied to the vocabulary head.

Structured methods keep seven independent one-hot features for special tokens
and replace the ten learned digit rows with:

- **One-hot:** a full-rank reparameterization of the learned lookup, used as a
  plumbing/control condition.
- **Numeric:** centered digit value in `[-1, 1]` and polynomial powers through
  a configurable degree.
- **Binary:** a digit indicator plus four bipolar binary digit bits.
- **Thermometer:** a digit indicator plus nine bipolar ordered thresholds.
- **Fourier:** real Fourier features on the ten-digit circle with configurable
  harmonics.
- **Helix:** Fourier features plus a centered numeric coordinate with
  configurable pitch.
- **RBF:** Gaussian radial-basis features over the centered numeric interval,
  with configurable center count and width.

Unless `--feature-normalization none` is used, every analytic feature row is
L2-normalized. `--embedding-projection linear` learns a shared feature-to-width
map and ties its resulting class vectors when the embedding output head is
selected. `--embedding-projection fixed` deterministically expands the
analytic features to model width and matches the expected norm of an
`N(0, 0.02)` lookup row.

Two output controls were necessary:

- `--output-head embedding` uses the same structured vectors for input and
  output, exactly analogous to the original tied lookup.
- `--output-head learned` learns an independent vocabulary classifier, so the
  comparison isolates the requested token-to-input-embedding change.

## Coarse results: embedding-tied output

Seed 1337:

| Input features | Projection | Samples | Post-check | Result |
|---|---|---:|---:|---|
| Learned lookup | Learned | **11,680** | 100% | Solved |
| One-hot | Learned | 12,800 | 100% | Solved |
| Numeric degree 3 | Learned | 80,000 | 100% | Capped |
| Binary | Learned | 47,248 | 100% | Solved |
| Thermometer | Learned | 80,000 | 100% | Capped |
| Fourier, 2 harmonics | Learned | 80,000 | 100% | Capped |
| Helix, 2 harmonics | Learned | 80,000 | 99.375% | Capped |
| RBF, 5 centers | Learned | 80,000 | 100% | Capped |
| One-hot | Fixed | 80,000 | 100% | Capped |
| Numeric | Fixed | 80,000 | 98.75% | Capped |
| Binary | Fixed | 80,000 | 100% | Capped |
| Thermometer | Fixed | 80,000 | 100% | Capped |
| Fourier | Fixed | 80,000 | 100% | Capped |
| Helix | Fixed | 80,000 | 100% | Capped |
| RBF | Fixed | 80,000 | 100% | Capped |

This branch mostly learned the task but could not make cross-entropy exactly
zero. Structured class geometry constrains output logit separation, so tied
output results confound input quality with classifier confidence. The
input-only control below is the useful comparison.

## Coarse results: independent learned output head

Seed 1337:

| Input features | Projection | Samples | Seconds | Post-check |
|---|---|---:|---:|---:|
| Learned lookup | Learned | 18,832 | 16.26 | 100% |
| One-hot | Learned | 17,360 | 15.30 | 100% |
| Numeric degree 3 | Learned | 27,632 | 21.76 | 100% |
| Binary | Learned | 21,680 | 17.93 | 100% |
| Thermometer | Learned | 14,896 | **10.61** | 100% |
| Fourier, 2 harmonics | Learned | 18,816 | 13.17 | 100% |
| Helix, 2 harmonics | Learned | **13,120** | 12.58 | 100% |
| RBF, 5 centers | Learned | 38,592 | 24.60 | 100% |
| One-hot | Fixed | 26,432 | 20.19 | 100% |
| Numeric | Fixed | 40,176 | 25.13 | 100% |
| Binary | Fixed | 16,096 | 10.98 | 100% |
| Thermometer | Fixed | 21,488 | 14.26 | 100% |
| Fourier | Fixed | 20,096 | 13.34 | 100% |
| Helix | Fixed | 23,104 | 15.07 | 100% |
| RBF | Fixed | 41,168 | 25.90 | 100% |

The useful coarse signal was:

- Helix was the strongest structured input embedding.
- Thermometer features were close and fastest on the coarse seed.
- Fixed binary features were surprisingly competitive despite having no
  trainable input projection.
- Plain Fourier features merely matched the untied learned control.
- Low-degree numeric and broad RBF features were weak.

## Hyperparameter tuning and rescues

### Helix

The coarse defaults—two harmonics, pitch 1, L2 normalization, scale 1—remained
best at 13,120 samples.

- Harmonics 1 / 3 / 5: 35,968 / 18,800 / 21,104 samples.
- Pitch 0.25 / 0.5 / 2 / 4: 23,504 / 22,192 / 18,816 / 25,104.
- Scale 0.5 / 2: 26,448 / 20,304.
- No feature normalization: 19,136.

### Thermometer

The default remained best at 14,896 samples.

- Scale 0.5 / 2 / 4: 24,176 / 20,656 / 17,760.
- No feature normalization: 19,008.

### Fixed binary

The default scale 1 remained best at 16,096 samples.

- Scale 0.5: 19,232.
- Scale 2: capped at 80,000 despite 100% post-check accuracy.
- Scale 4: 56,960.

### Fourier rescue

Fourier was more promising after tuning:

- One harmonic: 15,920 samples.
- Three / five harmonics: 30,256 / 24,512.
- Two harmonics at scale 2: **14,736**.

The tuned value was selected on seed 1337 and did not replicate as well in the
confirmation.

### RBF rescue

The default five centers and sigma 0.35 needed 38,592 samples.

- Sigma 0.15 / 0.7: 36,256 / 68,016.
- Ten centers and sigma 0.2: **17,488**.

The large recovery shows that the original RBF failure was substantially an
under-resolution/overlap problem, although the rescued result still trails
helix.

### Numeric rescue

Feature rank mattered strongly:

- Degree 1: capped at 80,000 despite 100% post-check accuracy.
- Degree 5: 37,328.
- Degree 9: **19,344**.
- Degree 3 at scale 2: 24,112.

High-degree numeric features recover much of lookup capacity, but did not beat
the more compact helix or thermometer representations.

## Three-seed confirmation

The seed-1337 result from the coarse/tuning sweep was combined with new runs at
seeds 1338 and 1339.

| Method | Samples by seed 1337 / 1338 / 1339 | Median | Seconds median |
|---|---:|---:|---:|
| Original learned lookup, tied head | 11,680 / 9,568 / 15,456 | **11,680** | **10.54** |
| Helix, learned projection and head | 13,120 / 30,064 / 11,296 | 13,120 | 12.58 |
| Thermometer, learned projection and head | 14,896 / 26,544 / 16,816 | 16,816 | 11.88 |
| Fourier, 2 harmonics, scale 2, learned head | 14,736 / 31,936 / 23,344 | 23,344 | 15.55 |

Every confirmed run passed its post-check at 100%.

## Conclusions

1. **Keep the original tied lookup as the current winner.** It has the best
   confirmed sample and wall-clock medians.
2. **Helix is the strongest replacement candidate.** Its confirmed median is
   only about 12% worse than the original lookup, and it wins one of the three
   matched seeds. Its variance needs more work.
3. **Thermometer features are promising but clearly behind helix on samples.**
   They provide a useful ordered/carry-threshold bias and relatively good wall
   time.
4. **Fourier features alone are sensitive and less robust.** One-seed scale
   tuning looked good but regressed badly across confirmation seeds. Adding the
   numeric helix axis is consistently more useful than pure circular features.
5. **Fixed binary is the positive surprise.** It is competitive on the coarse
   seed with zero trainable input-embedding parameters, but is highly
   scale-sensitive.
6. **Numeric and RBF failures were partly repairable.** Higher polynomial rank
   and more/narrower RBF centers brought both much closer to the field. Their
   defaults were misleadingly weak, but their rescued forms still did not win.
7. **Do not judge structured input embeddings through a tied structured output
   head under the exact-zero metric.** Most reached perfect accuracy but could
   not saturate cross-entropy. An independent learned output classifier is the
   appropriate input-embedding ablation.

The exact-zero stopping event is noisy, the tuning values were selected on one
seed, and the 160-example post-check is not exhaustive. MPS compile-cache warmth
also makes the elapsed times less portable than the sample counts.

## Reproduction

Original baseline:

```bash
uv run python experiments/simple/mult_2x_embeddings.py \
  --embedding-type learned --embedding-projection linear \
  --output-head embedding --batch-size 16 --steps 5000 \
  --num-layers 4 --hidden-dim 64 --num-heads 4 --linear-bias \
  --attention-mode bidirectional --attend-to-bos --attention-window full \
  --digits 6 --learning-rate 0.002 --device mps --seed 1337
```

Helix candidate:

```bash
uv run python experiments/simple/mult_2x_embeddings.py \
  --embedding-type helix --embedding-projection linear \
  --output-head learned --fourier-harmonics 2 --helix-pitch 1 \
  --embedding-scale 1 --batch-size 16 --steps 5000 \
  --num-layers 4 --hidden-dim 64 --num-heads 4 --linear-bias \
  --attention-mode bidirectional --attend-to-bos --attention-window full \
  --digits 6 --learning-rate 0.002 --device mps --seed 1337
```

Raw runs, source snapshots, arguments, and results are preserved in
`experiments/results.sqlite3`.
