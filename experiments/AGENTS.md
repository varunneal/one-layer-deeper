# Experiment harness

## Scope

This directory is a lightweight local research environment for rapidly testing
models, optimizers, data formulations, and training ideas. It is intentionally
separate from the official competition evaluator.

The harness should make experiments reproducible and comparable without
forcing every exploratory script into the production benchmark framework.
Do not treat its stopping rule, timing boundary, data generator, or results as
official competition behavior.

## Components

- `harness.py`: SQLite schema, experiment lifecycle, stopping logic, and
  `recent`/`best` result views.
- `queue.py`: persistent FIFO queue and single-worker execution.
- `results.sqlite3`: local source of truth for queued jobs and experiment runs.
  It and its sidecar files are intentionally ignored by Git.
- Experiment subdirectories such as `simple/`: self-contained research scripts
  and their notes.
- `README.md`: command reference and additional operational details.
- `RESULTS.md` and per-experiment notes: conclusions from completed research.
  Results belong there, not in this file.

## Run lifecycle

An experiment creates an `ExperimentRun` with:

- its script path;
- structured hyperparameters;
- the database path supplied by `--db`.

The harness snapshots the complete script source, its hash, selected
compute-affecting environment variables, queue linkage, and final metrics.
Queued jobs execute the source snapshot captured when they were enqueued, so
later edits do not silently alter an existing queue entry.

At every optimizer step, the script reports the exact unrounded scalar loss and
the number of training examples to `observe_step`. The current generic stopping
rule is three consecutive steps whose scalar loss is exactly `0.0`. Do not
round, threshold, smooth, or manually accumulate the value used by this rule.

`total_samples` is the sum of batch sizes through the confirming stop step.
`elapsed_seconds` begins immediately before model construction and ends at the
stop step. It includes lazy compilation but excludes post-training evaluation
and database bookkeeping.

Always finalize runs through the `ExperimentRun` context manager. Successful,
failed, and interrupted runs should all leave a terminal database record.

## Experiment script conventions

- Keep exploratory scripts self-contained enough that their saved source
  snapshot explains the run.
- Accept `--db`; the queue appends it automatically.
- Expose important choices as CLI arguments rather than editing constants
  between runs.
- Include a descriptive `--tag` so related sweeps can be queried together.
- Detect the requested compute device explicitly and record the resolved
  device in the result payload.
- Record experiment-specific evaluation metrics in `finish(...)`, separate
  from the generic stopping data.
- Use a generous step ceiling when the stopping rule is expected to terminate
  the run. A ceiling hit and a solved run are different outcomes.
- Put durable conclusions in a nearby notes file. Do not encode conclusions or
  preferred hyperparameters into this guidance file.

## Queue workflow

Add jobs:

```bash
uv run python experiments/queue.py add path/to/experiment.py \
  --tag example --seed 1337
```

Inspect and drain the queue:

```bash
uv run python experiments/queue.py list
uv run python experiments/queue.py work
```

The worker runs jobs sequentially, streams logs, and is protected by a
filesystem lock so only one worker owns a database. Use `--watch` only when a
persistent worker is intended.

Retry failed, aborted, or stale jobs explicitly:

```bash
uv run python experiments/queue.py retry <queue-id>
```

Inspect the queue before using `clear`; it deletes every pending job in the
selected database, including jobs another person may have queued:

```bash
uv run python experiments/queue.py clear
```

Do not edit queue or result rows manually during normal operation. If recovery
requires a database repair, first identify the exact stale rows and preserve
the historical record.

## Comparing experiments

- Decide the primary metric before launching a sweep: samples, optimizer steps,
  or wall-clock time answer different questions.
- Use multiple fixed seeds and prefer a robust aggregate such as the median.
  Keep individual results visible; the exact-zero stopping event can be noisy.
- Change one major factor at a time, then carry the selected configuration into
  the next sweep.
- Recheck the final configuration independently after sequential tuning.
- Keep device, compilation state, cache warmth, and timing boundaries
  comparable. Very short compiled runs can be dominated by compilation and
  cache effects.
- Treat post-training evaluation as a necessary diagnostic. Three zero-loss
  batches are sampled events, not an exhaustive proof of correctness.
- Preserve unsuccessful and capped runs. They are useful evidence and should
  not be silently excluded from conclusions.

## Inspecting results

Show recent runs:

```bash
uv run python experiments/harness.py recent
```

Rank solved runs by the harness's default ordering:

```bash
uv run python experiments/harness.py best
```

The default `best` view prioritizes total samples. For a step- or time-focused
study, query the recorded `steps` or `elapsed_seconds` explicitly instead of
assuming the default ordering matches the research objective.

## Changing the harness

- Preserve backward compatibility with existing SQLite databases where
  practical.
- Keep source snapshots and provenance fields intact.
- Never store credentials or unrestricted environment dumps.
- Ensure queue interruption, failure, and retry paths cannot leave phantom
  active experiment rows.
- Compile-check changed Python files and exercise the affected command path.
- Update `experiments/README.md` when commands, schema semantics, timing, or
  stopping behavior changes.
