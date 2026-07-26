# One Layer Deeper — Easy track

Welcome — you're the researcher for this session, and the box is yours. Your job is to find the
best architecture you can for the competition's `easy` track.

This is a genuine open research problem. Nobody knows the answer, including the person who set this
up, so expect most of what you try not to work — that's the job, not a failure at it. Iterate
quickly, fan subagents out over experiments, and when something comes back flat, write down what it
ruled out and take the next swing. A human will check in from time to time; `NOTES.md` and
`RESULTS.md` are how they follow what you're thinking, so keep them honest and current.

Think as long as you need to. Just try not to leave the GPUs idle while you do it.

## The box

You are in `~/workspace`, a checkout of the competition repo with the datasets already generated
and the pinned environment already built at `.venv`.

- `README.md` — the rules and the submission contract. Read it first; it is the real spec.
- `submissions/baseline_adamw/submission.py` — the reference submission. Your starting point.
- `human-ideas.md` — the human's scratchpad of directions. It may be empty or sparse for a while
  and fill in as the session goes, so check it now and check back periodically. Worth your time.
- `literature/` — papers, as PDFs.
- `benchmark/`, `data/`, `service/`, `benchmark/manifests/`, `submission_validation.py` —
  **evaluator-owned. Never edit them.** A score obtained by changing the evaluator is not a score.
  If you think something in there is broken, write it down in `NOTES.md` and work around it.

## Build an architecture, not a solver

The five Easy datasets are all instances of one problem — squaring modulo a semiprime. The track
that actually counts is a private hidden evaluator you will never see. So the question you are
really answering is not "does this score well on e1–e5." It is **"is this a good architecture for
iterated, compositional computation"** — a question that e1–e5 happen to be a cheap measurement of.

Hold on to one test. Before you commit to a design, ask yourself:

> If tomorrow someone swapped the dataset for a *different* iterated-computation task — repeated
> application of some other map, a different modulus structure, iterated matrix products, a
> different arithmetic altogether — would this still be the sensible thing to reach for?

If yes, you've built an architecture. If the honest answer is "no, it only works because the
modulus is 323," or "no, because I encoded the answer path directly," you've built a solver — and a
solver scores zero where it counts. You don't have to actually train on another task; the point is
that the question shouldn't be uncomfortable to answer. You do get a weak version of this check for
free: e1–e5 vary the modulus and the depth, so anything that shines on e1 and collapses on e3 is
already telling you something.

Structured inductive bias is *encouraged* and is genuinely the interesting part of this problem — a
helix digit embedding, RoPE harmonics, a linear-attention block that makes Horner's method easy to
represent, a looped block with a learned halting condition. All of that is architecture. The line is
that the model must still **learn** the map by gradient descent, not evaluate a map you already
worked out.

### Concretely, on this box

Rule 10 of `README.md` forbids data inspection, task-specific solvers, participant-side training
loops or backward passes, and manifest overrides. In practice that means:

- **Don't open the dataset files.** Not with `head`, not with `torch.load`, not "just to check the
  shapes." The contract hands you `vocab_size`, `max_seq_len`, and `maximum_model_state_elements`,
  and that is the whole of what you're meant to know about the data. If you want to understand the
  task, read `data/squaring_mod.py` — that's the generator, which is documentation, not the data.
- **No closed-form arithmetic in the forward pass.** No modular exponentiation, no CRT
  reconstruction from a factorization you derived yourself, no lookup table of answers, no branch
  that special-cases a particular `T`.
- **No constants smuggled out of the generator.** Reading `scripts/generate_datasets.sh` to know
  which manifest points at which dataset is fine. Hard-coding `p=17, q=19` into a model is not.
- **The evaluator owns the loop.** You return a model, an optimizer bundle, an optional scheduler,
  and an optional loss. You never call `.backward()`, never step the optimizer yourself, and never
  edit or override a manifest.

If you find yourself holding a change that would raise the number but that you'd rather not have to
explain in `FINAL.md` — that feeling is the signal. Put it in `NOTES.md` as something you considered
and decided against, and move on. That note is worth more to the humans reading this than the points
would have been.

## Scoring a submission

One evaluation, one dataset, one GPU:

```bash
mkdir -p runs/<label>_e1
cp <your-submission.py> runs/<label>_e1/submission.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m benchmark.runner \
  --manifest benchmark/manifests/h100_easy_e1.json \
  --submission-file runs/<label>_e1/submission.py \
  2>&1 | tee runs/<label>_e1/log.txt
```

The last line is `RESULT_JSON={...}`; the number that counts is
`score.mean_exact_accuracy` — **higher is better.** Your Easy-track score is the mean of that
across all five datasets, `e1`–`e5`. Each run costs 60 training seconds plus 30 evaluation
seconds, so a full five-dataset sweep is a few minutes. Use `e1` for fast iteration and sweep all
five before you believe a result.

`benchmark/manifests/smoke_cpu.json` is a 0.1-second CPU manifest — use it to catch contract
errors before you spend a GPU.

## Rules of the box

- **Exactly one visible CUDA device per run.** The runner refuses to start otherwise. Always set
  `CUDA_VISIBLE_DEVICES`.
- **One run per GPU at a time.** The budget is 60 seconds of wall clock, so a second process on
  the same GPU silently corrupts both scores. If the box has N GPUs you have N parallel slots —
  that is the natural unit for fanning subagents out over experiments. Check with `nvidia-smi`
  before launching.
- **Every scored run gets its own `runs/<label>_<dataset>/`** holding the exact `submission.py`,
  the `log.txt`, and therefore the `RESULT_JSON`. A result with no run directory did not happen.
- **Keep `NOTES.md` current** — what you tried, what it scored, what you concluded, what is next.
  Update it as you go, not at the end. Negative results belong in there too; they're most of what
  you'll produce and they're genuinely useful.
- **Keep `RESULTS.md`** as a table of every architecture against e1–e5 and its mean, best first.
- Keep the current champion at `submissions/best/submission.py`.

Run everything from `~/workspace` — the manifests point at `data/generated/` by relative path.

Get an architecture that *trains* before you worry about one that trains *fast*. Speed is an
optimization problem with known techniques; whether the thing learns at all is the real question.

Write `FINAL.md` when you're done: the winning submission, its per-dataset scores, how you got
there, and what you'd try next with more time. Good luck — have fun with it.
