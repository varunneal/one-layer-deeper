# One Layer Deeper

## Project purpose

This repository contains the evaluator, client, service, reference submissions,
and local research tools for the One Layer Deeper architecture-and-optimizer
competition.

Treat the root `README.md` and the evaluator code under `benchmark/` as the
authoritative description of the competition contract. Do not infer official
behavior from a local experiment when the evaluator can answer the question
directly.

## Repository map

- `benchmark/`: evaluator, manifests, data loading, metrics, and the public
  submission API.
- `submissions/`: standalone competition submissions and baselines.
- `client/`: command-line client for validation and hosted evaluation.
- `service/`: competition service and static assets.
- `tests/`: repository test suite.
- `scripts/`: dataset generation and maintenance utilities.
- `easy_kit/`: supporting material for the Easy tier.
- `experiments/`: local research harness and exploratory models. See the nested
  `experiments/AGENTS.md` before changing or running this area.

## Working principles

- Keep official evaluator behavior separate from exploratory harness behavior.
  A local experiment is evidence about that experiment, not a change to the
  competition contract.
- Preserve the evaluator-owned training loop and restrictions when working on
  submissions. In particular, a submission must remain self-contained and
  comply with the contract documented in `README.md`.
- Make narrowly scoped changes and preserve unrelated user work, generated
  data, experiment databases, and uncommitted files.
- Prefer inspecting existing manifests, tests, and implementation code over
  guessing about tensor shapes, masks, timing boundaries, or scoring.
- Use the repository's pinned Python environment through `uv` where practical.
- Validate in proportion to the change. Start with targeted tests or a smoke
  manifest; run the broader unit suite when shared evaluator behavior changes.
- Do not submit jobs, deploy services, regenerate large datasets, or mutate
  remote state unless the user asks for it.

## Common commands

Install or refresh the local environment:

```bash
uv sync
```

Run the unit suite:

```bash
uv run python -m unittest discover -s tests
```

Run the local CPU smoke evaluator:

```bash
uv run python -m benchmark.runner \
  --manifest benchmark/manifests/smoke_cpu.json \
  --submission-file submissions/baseline_adamw/submission.py
```

Validate a standalone submission before hosted use:

```bash
uv run one-layer validate path/to/submission.py
```

## Documentation

Update nearby documentation when a workflow or public contract changes.
Keep durable project guidance here, detailed operational instructions near the
relevant subsystem, and experiment-specific conclusions in notes or results
files rather than in `AGENTS.md`.
