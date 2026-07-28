# `mult_2x` autoresearch results

Run date: 2026-07-26  
Device: Apple MPS  
Training seeds per choice: 1337, 1338, 1339  
Primary metric: median total training samples through the third consecutive
step whose exact, unrounded training loss was `0.0`

Every sweep carried its winner into the next sweep. Unless noted otherwise,
runs used six-digit inputs, AdamW at learning rate 0.003, four attention heads,
and `torch.compile`.

## Winning configuration

| Parameter | Choice |
|---|---:|
| Batch size | 1 |
| Layers | 4 |
| Hidden dimension | 32 |
| Attention | Bidirectional |
| BOS visible | Yes |
| Attention window | Full |

This model has 54,080 parameters.

## Sequential sweeps

### Batch size

The initial six-layer, width-32 model was tested at every integer batch size
from 1 through 16, refining the previous best of 8 by plus or minus 8.

| Batch size | Samples over three seeds | Median |
|---:|---:|---:|
| 1 | 4,405 / 5,453 / 10,054 | **5,453** |
| 2 | 3,616 / 6,114 / 9,894 | 6,114 |
| 3 | 8,007 / 8,535 / 10,764 | 8,535 |
| 5 | 7,110 / 8,265 / 8,560 | 8,265 |
| 8 | 9,864 / 10,792 / 13,168 | 10,792 |
| 16 | 14,784 / 24,784 / 27,696 | 24,784 |

Batch size 1 minimizes samples even though it does not minimize wall time.

### Layers

Using batch size 1 and width 32:

| Layers | Samples over three seeds | Median |
|---:|---:|---:|
| 1 | 19,416 / 23,362 / 30,693 | 23,362 |
| 2 | 8,261 / 8,465 / 9,387 | 8,465 |
| 3 | 4,218 / 4,732 / 8,573 | 4,732 |
| 4 | 4,397 / 4,674 / 5,294 | **4,674** |
| 5 | 3,432 / 5,480 / 6,210 | 5,480 |
| 6 | 3,862 / 4,973 / 9,612 | 4,973 |
| 8 | 3,623 / 5,453 / 5,735 | 5,453 |
| 10 | 3,645 / 5,402 / 7,609 | 5,402 |
| 12 | 4,116 / 4,988 / 5,750 | 4,988 |

Four layers narrowly beats three.

### Hidden dimension

Using batch size 1 and four layers:

| Width | Samples over three seeds | Median |
|---:|---:|---:|
| 8 | 10,122 / 11,534 / 36,839 | 11,534 |
| 16 | 3,911 / 5,418 / 5,617 | 5,418 |
| 24 | 5,148 / 5,364 / 5,569 | 5,364 |
| 32 | 4,569 / 4,970 / 5,421 | **4,970** |
| 48 | 7,203 / 7,774 / 10,317 | 7,774 |
| 64 | 8,460 / 13,214 / 13,840 | 13,214 |
| 96 | 6,259 / 8,290 / 10,451 | 8,290 |
| 128 | 4,779 / 5,617 / 8,984 | 5,617 |

### Attention mask and BOS access

Using batch size 1, four layers, and width 32:

| Attention | BOS visible | Samples over three seeds | Median |
|---|---|---:|---:|
| Bidirectional | Yes | 3,305 / 3,466 / 8,819 | **3,466** |
| Mixed causal/bidirectional | Yes | 5,048 / 5,120 / 6,782 | 5,120 |
| Bidirectional | No | 20,066 / 20,489 / 21,001 | 20,489 |
| Mixed causal/bidirectional | No | 21,351 / 24,351 / 34,363 | 24,351 |
| Causal | Yes | no solve in 50,000, all seeds | — |
| Causal | No | no solve in 50,000, all seeds | — |

Pure causal attention cannot reliably solve this simultaneous-output layout:
some output positions need information from input positions to their right.
The BOS-like `[N]` marker is also a highly useful shared anchor.

### Attention window

Using the winning bidirectional, BOS-visible configuration:

| Radius | Samples over three seeds | Median |
|---:|---:|---:|
| 1 | 11,825 / 12,169 / 14,600 | 12,169 |
| 2 | 7,699 / 9,045 / 10,316 | 9,045 |
| 3 | 4,334 / 13,259 / 13,382 | 13,259 |
| 4 | 5,276 / 6,301 / 12,285 | 6,301 |
| Full | 3,648 / 4,192 / 4,767 | **4,192** |

Full attention wins. The non-monotonic local-window result is repeatable across
the three fixed seeds but should not be overinterpreted given the noisy stop
event.

## Longer inputs

The complete winning configuration was retrained with progressively larger
maximum input widths:

| Maximum digits | Samples over three seeds | Median | Post-check exact accuracy |
|---:|---:|---:|---:|
| 7 | 5,512 / 6,574 / 6,807 | 6,574 | 100% / 100% / 100% |
| 8 | 5,001 / 5,474 / 6,789 | 5,474 | 100% / 100% / 100% |
| 10 | 5,721 / 6,827 / 14,547 | 6,827 | 100% / 100% / 100% |
| 12 | 8,755 / 12,389 / 32,162 | 12,389 | 100% / 100% / 90% |
| 16 | 12,562 / 14,876 / 23,178 | 14,876 | 100% / 100% / 100% |
| 18 | 12,263 / 14,586 / 94,058 | 14,586 | 100% / 100% / 100% |

The same 54,080-parameter model reaches the requested stop condition through
18 digits. Variance rises sharply at longer lengths.

## Interpretation warning

With batch size 1, three consecutive zero-loss steps are three randomly sampled
examples, not an exhaustive proof that every number has been learned. Exact
cross-entropy zero is also a floating-point saturation event, so it measures
confidence as well as correctness. The 12-digit run that stopped at 32,162
samples but scored 90% on its 100-example post-check demonstrates this directly.

The harness preserves the requested metric exactly. For future scientific
comparisons, it would be useful to retain it while adding a fixed validation-set
criterion, such as 100% exact accuracy over every value for small widths and a
large deterministic sample for longer widths.

All raw runs, source snapshots, arguments, timings, and results are in
`experiments/results.sqlite3`.
