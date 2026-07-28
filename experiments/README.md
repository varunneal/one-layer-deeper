# Experiment harness

Each experiment snapshots its source and hyperparameters into
`experiments/results.sqlite3`. A run is solved when its exact, unrounded
per-step training loss equals `0.0` for three consecutive steps.

The first sequential autoresearch sweep and its conclusions are recorded in
[`RESULTS.md`](RESULTS.md).

Run the first experiment from the repository root:

```bash
uv run python experiments/simple/mult_2x.py \
  --batch-size 256 --log-every 50
```

Show recent runs:

```bash
uv run python experiments/harness.py recent
```

Rank solved runs by total training samples, then steps and elapsed time:

```bash
uv run python experiments/harness.py best
```

Queue several runs and execute them in FIFO order:

```bash
uv run python experiments/queue.py add experiments/simple/mult_2x.py \
  --batch-size 128 --log-every 50
uv run python experiments/queue.py add experiments/simple/mult_2x.py \
  --batch-size 256 --log-every 50
uv run python experiments/queue.py list
uv run python experiments/queue.py work
```

`work` drains the queue and exits. Pass `--watch` to leave a worker waiting for
new jobs. A filesystem lock permits only one worker per database, preserving
strictly sequential execution. Failed, aborted, or stale `running` jobs can be
explicitly placed back at the end of the queue:

```bash
uv run python experiments/queue.py retry 3 7
```

Retrying a stale job marks its previously linked `running` experiment as
aborted before creating the replacement run, so the results table does not
retain phantom active runs.

Delete all jobs that are still pending, while preserving running and completed
jobs and all experiment results:

```bash
uv run python experiments/queue.py clear
```

Queue entries store the source snapshot taken when they are added. The worker
executes that snapshot, streams output to the terminal, retains a bounded log
tail in SQLite, and links the queue entry to the resulting experiment run.

The SQLite row contains the complete script source, its SHA-256 hash, structured
hyperparameters, status, stopping reason, steps, total samples, training time,
final train loss, and experiment-specific result JSON. The database and its WAL
files are intentionally ignored by Git.

Each new run also records an allowlisted snapshot of compute-affecting
environment variables for provenance. CUDA, PyTorch, TorchInductor,
thread-count, MPS, NCCL, and `EXPERIMENT_*` variables are included; credentials
and unrelated environment state are not stored.

The compact `recent` and `best` tables promote the useful CLI parameters into
columns, including batch size, step ceiling, digits, learning rate, seed,
compile mode, device, and queue ID.

`total_samples` counts training examples through the third confirming zero-loss
batch. `elapsed_seconds` starts immediately before model construction and stops
at that same batch, so it includes lazy `torch.compile` time but excludes the
post-training evaluation and database bookkeeping.

`mult_2x.py` has a one-million-step safety ceiling by default. It is expected to
stop much earlier through the three-consecutive-zero-loss rule.
