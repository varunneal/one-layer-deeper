# `mult_2x_encodings` autoresearch notes

Run date: 2026-07-27  
Device: Apple MPS  
Primary metric: total samples through three consecutive exact-zero-loss steps  
Diagnostic: exact accuracy on 10 deterministic post-check batches

This study copies `mult_2x.py` and holds its data generator, target alignment,
transformer body, optimizer, and stopping rule fixed while varying positional
encoding. The first screen uses the established wall-clock configuration:
batch size 16, four layers, width 64, four heads, linear biases, Adam at
learning rate 0.002, six-digit inputs, and seed 1337.

## Implemented families

- Fixed and learned absolute embeddings, both left-indexed and indexed from
  the final valid token.
- RoPE, partial/high-frequency RoPE, xPos, and alternating RoPE/NoPE layers.
- NoPE.
- Symmetric bidirectional ALiBi.
- T5 logarithmic relative bias.
- Shaw learned relative keys and values.
- Transformer-XL sinusoidal relative terms and learned global biases.
- TUPE-style untied position-position logits.
- DeBERTa-style content-to-position and position-to-content logits.
- KERPLE logarithmic relative bias.
- FIRE learned functional relative bias.
- A compact bidirectional CoPE adaptation using content-gated signed
  contextual distances.

Multimodal and post-hoc long-context methods are not included: M-RoPE,
VideoRoPE, Position Interpolation, NTK scaling, YaRN, and LongRoPE target
axes or context lengths that this seven-position experiment does not have.

## Coarse screen

These are single-seed results and are temperature checks, not final rankings.

| Encoding | Steps | Samples | Seconds | Post-check | Outcome |
|---|---:|---:|---:|---:|---|
| Shaw | 827 | 13,232 | 17.620 | 100% | solved |
| RoPE | 845 | 13,520 | 17.802 | 100% | solved |
| DeBERTa-style | 885 | 14,160 | 32.370 | 100% | solved |
| xPos | 948 | 15,168 | 16.214 | 100% | solved |
| CoPE adaptation | 1,182 | 18,912 | 19.812 | 100% | solved |
| Hybrid RoPE/NoPE | 1,346 | 21,536 | 17.748 | 100% | solved |
| Learned absolute | 1,357 | 21,712 | 18.752 | 100% | solved |
| Reverse sinusoidal | 1,382 | 22,112 | 18.804 | 100% | solved |
| TUPE-style | 1,808 | 28,928 | 34.900 | 100% | solved |
| T5 bias | 2,156 | 34,496 | 33.860 | 100% | solved |
| Learned absolute reverse | 2,167 | 34,672 | 29.365 | 100% | solved |
| Transformer-XL | 2,487 | 39,792 | 59.517 | 100% | solved |
| Sinusoidal absolute | 2,826 | 45,216 | 33.529 | 100% | solved |
| ALiBi | 5,000 | 80,000 | 64.060 | 98.125% | capped |
| KERPLE | 5,000 | 80,000 | 69.867 | 100% | capped |
| FIRE | 5,000 | 80,000 | 97.866 | 100% | capped |
| NoPE | 5,000 | 80,000 | 55.275 | 41.250% | capped |

The partial-RoPE job was externally interrupted after 382 steps and 6,112
samples at loss 0.000524. It remains recorded as aborted and is being retried
through the shared FIFO queue.

## Preliminary interpretation

- Shaw, RoPE, DeBERTa-style relative terms, and xPos form the leading group.
  Their one-seed separation is too small to trust without replication.
- Bidirectional NoPE lacks the causal-mask position leakage described in the
  NoPE literature and fails as expected on an order-sensitive digit task.
- Absolute encodings work, but canonical unit-amplitude sinusoids are poorly
  scaled beside token embeddings initialized at standard deviation 0.02.
  Reduced sinusoid amplitudes are queued for testing.
- Reverse indexing helps fixed sinusoids but not learned absolute embeddings.
  This is preliminary evidence that right-relative decimal significance can
  help, but it is not a universal effect.
- ALiBi nearly solves but its static short-range penalty is too strong or too
  inflexible at the default scale. Smaller slope scales are queued.
- KERPLE and FIRE reach 100% post-check accuracy without driving confidence
  to exact floating-point zero. Their capped status is therefore partly about
  the unusual stopping criterion, not ordinary task accuracy.
- FIRE fell back to eager mode because TorchInductor rejected the original
  graph. The scalar normalization expression has been simplified for future
  snapshots; the coarse FIRE wall time is not comparable.
- The experiment is only seven positions long. Results here test optimization
  and short arithmetic alignment, not long-context extrapolation.

Focused one-seed hyperparameter runs were executed after other researchers'
existing work, followed by matched-seed finalist comparisons.

## Focused tuning

The completed follow-up sweep produced:

| Family | Setting | Steps | Samples | Post-check |
|---|---|---:|---:|---:|
| Partial RoPE | fraction 0.25 | **670** | **10,720** | 100% |
| xPos | scale base 8 | 690 | 11,040 | 100% |
| DeBERTa-style | clip radius 6 | 767 | 12,272 | 100% |
| DeBERTa-style | clip radius 2 | 787 | 12,592 | 100% |
| RoPE | base 10 | 795 | 12,720 | 100% |
| Shaw | clip radius 2 | 818 | 13,088 | 100% |
| Shaw | clip radius 4 | 870 | 13,920 | 100% |
| Partial RoPE | fraction 0.75 | 1,028 | 16,448 | 100% |
| Shaw | clip radius 6 | 1,086 | 17,376 | 100% |
| xPos | scale base 32 | 1,101 | 17,616 | 100% |
| DeBERTa-style | clip radius 4 | 1,124 | 17,984 | 100% |
| Partial RoPE | fraction 0.50 | 1,136 | 18,176 | 100% |
| RoPE | base 100 | 1,226 | 19,616 | 100% |
| RoPE | base 1,000 | 1,243 | 19,888 | 100% |
| T5 bias | 32 buckets | 1,525 | 24,400 | 100% |
| Transformer-XL | base 100 | 1,830 | 29,280 | 100% |
| Sinusoidal | scale 0.10 | 3,473 | 55,568 | 100% |
| Reverse sinusoidal | scale 0.10 | 3,543 | 56,688 | 100% |
| ALiBi | scale 0.25 | 5,000 cap | 80,000 | 76.25% |
| ALiBi | scale 0.10 | 5,000 cap | 80,000 | 41.88% |
| Sinusoidal | scale 0.02 | 5,000 cap | 80,000 | 98.75% |
| Reverse sinusoidal | scale 0.02 | 5,000 cap | 80,000 | 100% |

The important temperature checks are:

- Standard RoPE's base 10,000 is not optimal for seven positions. Base 10
  helps, while bases 100 and 1,000 hurt on this seed.
- p-RoPE's proposed removal of slow bands is strongly supported: rotating
  only the highest-frequency quarter is the best single-seed result.
- xPos only differs materially from RoPE here when its scale base is reduced
  from the long-context default of 512 to a short-sequence value such as 8.
- Smaller ALiBi slopes do not rescue ALiBi. They erase too much order signal
  and make behavior converge toward NoPE.
- Reducing fixed-sinusoid amplitude is also harmful. The initial hypothesis
  that unit sinusoids overwhelm 0.02-standard-deviation token embeddings was
  wrong for optimization on this task.
- Shaw and DeBERTa clipping results are non-monotonic. Radius 2 is consistently
  competitive, but DeBERTa radius 6 happens to be fastest. These models also
  change their relative-table initialization when table size changes, so the
  one-seed differences should not be interpreted as a clean radius law.

Matched-seed confirmation covered partial RoPE 0.25, xPos base 8,
DeBERTa radius 6, RoPE base 10, and baseline RoPE.

## Three-seed confirmation

All five finalists solved every seed and scored 100% on every post-check.

| Encoding | Steps by seed 1337 / 1338 / 1339 | Median steps | Median samples | Median seconds |
|---|---:|---:|---:|---:|
| DeBERTa-style, radius 6 | 767 / 790 / 933 | **790** | **12,640** | 11.583 |
| RoPE, base 10 | 795 / 658 / 845 | 795 | 12,720 | **9.699** |
| xPos, scale base 8 | 690 / 800 / 929 | 800 | 12,800 | 10.427 |
| RoPE, base 10,000 | 845 / 810 / 1,417 | 845 | 13,520 | 15.222 |
| Partial RoPE, fraction 0.25 | 670 / 935 / 1,020 | 935 | 14,960 | 11.570 |

The apparent 25%-partial-RoPE win did not replicate: it is last by median
steps in the finalist group. DeBERTa radius 6 is technically best by median
samples, but its five-step advantage over base-10 RoPE is far below the noise
implied by the stopping event and comes with 1,664 extra parameters and more
complex attention. Base-10 RoPE is the strongest practical result: it improves
the baseline median from 845 to 795 steps, has the lowest median wall time, and
changes only one fixed hyperparameter.

## Final rescue checks

The earlier low-scale sweeps moved in the wrong direction, so the opposite
direction was checked:

| Encoding | Setting | Steps | Samples | Post-check |
|---|---|---:|---:|---:|
| Sinusoidal absolute | scale 2 | 2,001 | 32,016 | 100% |
| ALiBi | scale 4 | 2,960 | 47,360 | 100% |
| Sinusoidal absolute | scale 4 | 3,691 | 59,056 | 100% |
| ALiBi | scale 2 | 3,697 | 59,152 | 100% |

This rescues both families from the "does not solve" category, but not into the
leading group. Sinusoidal scale 2 is its local coarse winner; stronger ALiBi
slopes are necessary on this short bidirectional task, with scale 4 the best
tested value.

## Cursory field report

- **Most promising practical change:** RoPE base 10. It is essentially tied
  for median sample efficiency, fastest by median wall time, parameter-free,
  and requires only one constant change.
- **Most promising richer alternatives:** DeBERTa-style relative terms,
  xPos with a short scale base, and Shaw relative key/value embeddings.
  DeBERTa has the best confirmed median by five steps, which is not a
  meaningful lead under this stopping rule.
- **Promising but noisy:** partial/high-frequency RoPE. Its spectacular
  seed-1337 result did not replicate, but the frequency-ablation direction is
  still worth a more systematic study if selected for the next round.
- **Viable but clearly slower here:** CoPE adaptation, learned absolute
  embeddings, hybrid RoPE/NoPE, TUPE, T5 bias, Transformer-XL, and fixed
  sinusoids after amplitude tuning.
- **Weak under this formulation:** ALiBi, KERPLE, and FIRE. ALiBi can be
  rescued with stronger slopes; KERPLE and FIRE reach accurate predictions but
  struggle with the exact-zero confidence threshold.
- **Not viable:** bidirectional NoPE, because no causal mask leaks order.

Overall, 54 runs were recorded: 45 solved, eight reached the step cap, and one
was externally interrupted and preserved as aborted. They consumed 1,692,736
training samples and 1,395.9 seconds of measured experiment time. Queue wait
time and other researchers' jobs are not included.
