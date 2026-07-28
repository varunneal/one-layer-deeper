#!/usr/bin/env python3
"""SQLite-backed tracking and stopping for local architecture experiments."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import time
import traceback
from typing import Any


DEFAULT_DB_PATH = Path(__file__).resolve().parent / "results.sqlite3"
ZERO_LOSS_STREAK_TO_SOLVE = 3
TRACKED_ENVIRONMENT_PREFIXES = (
    "ACCELERATE_",
    "CUBLAS_",
    "CUDA_",
    "CUDNN_",
    "EXPERIMENT_",
    "HIP_",
    "HSA_",
    "MKL_",
    "MPS_",
    "NCCL_",
    "OMP_",
    "PYTORCH_",
    "ROCR_",
    "TORCH_",
    "TRITON_",
    "VECLIB_",
)
TRACKED_ENVIRONMENT_NAMES = frozenset(
    (
        "NVIDIA_DRIVER_CAPABILITIES",
        "NVIDIA_VISIBLE_DEVICES",
        "PYTHONHASHSEED",
    )
)
SENSITIVE_ENVIRONMENT_NAME_PARTS = (
    "AUTH",
    "COOKIE",
    "CREDENTIAL",
    "KEY",
    "PASSWORD",
    "PASSWD",
    "SECRET",
    "SESSION",
    "TOKEN",
)
SCHEMA = """
CREATE TABLE IF NOT EXISTS queued_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    enqueued_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    status TEXT NOT NULL,
    script_path TEXT NOT NULL,
    script_sha256 TEXT NOT NULL,
    script_source TEXT NOT NULL,
    argv_json TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    worker_pid INTEGER,
    experiment_run_id INTEGER,
    exit_code INTEGER,
    log_tail TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS queued_runs_fifo
ON queued_runs(status, id);

CREATE TABLE IF NOT EXISTS experiment_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    script_path TEXT NOT NULL,
    script_sha256 TEXT NOT NULL,
    script_source TEXT NOT NULL,
    hyperparameters_json TEXT NOT NULL,
    environment_json TEXT NOT NULL DEFAULT '{}',
    queue_id INTEGER,
    stop_reason TEXT,
    steps INTEGER,
    total_samples INTEGER,
    elapsed_seconds REAL,
    final_train_loss REAL,
    zero_loss_streak INTEGER NOT NULL DEFAULT 0,
    results_json TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS experiment_runs_ranking
ON experiment_runs(status, total_samples, steps, elapsed_seconds);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _json_default(value: Any) -> str:
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _json_dumps(value: Any) -> str:
    return json.dumps(
        value,
        default=_json_default,
        separators=(",", ":"),
        sort_keys=True,
    )


def _connect(database_path: Path) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=30.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA busy_timeout=30000")
    connection.executescript(SCHEMA)
    columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(experiment_runs)")
    }
    if "queue_id" not in columns:
        connection.execute(
            "ALTER TABLE experiment_runs ADD COLUMN queue_id INTEGER"
        )
    if "environment_json" not in columns:
        connection.execute(
            """
            ALTER TABLE experiment_runs
            ADD COLUMN environment_json TEXT NOT NULL DEFAULT '{}'
            """
        )
    return connection


def _display_script_path(script_path: Path) -> str:
    repository_root = Path(__file__).resolve().parent.parent
    try:
        return str(script_path.relative_to(repository_root))
    except ValueError:
        return str(script_path)


def _tracked_environment() -> dict[str, str]:
    return {
        name: value
        for name, value in sorted(os.environ.items())
        if not any(
            sensitive_part in name.upper()
            for sensitive_part in SENSITIVE_ENVIRONMENT_NAME_PARTS
        )
        and (
            name in TRACKED_ENVIRONMENT_NAMES
            or name.startswith(TRACKED_ENVIRONMENT_PREFIXES)
        )
    }


class ExperimentRun:
    """Track one training run and detect three exact zero-loss steps."""

    def __init__(
        self,
        *,
        script_path: str | Path,
        hyperparameters: dict[str, Any],
        database_path: str | Path = DEFAULT_DB_PATH,
    ) -> None:
        self.database_path = Path(database_path).expanduser().resolve()
        resolved_script = Path(script_path).resolve()
        script_source = resolved_script.read_text(encoding="utf-8")
        script_hash = hashlib.sha256(script_source.encode("utf-8")).hexdigest()
        hyperparameters_json = _json_dumps(hyperparameters)
        environment_json = _json_dumps(_tracked_environment())
        raw_queue_id = os.environ.get("ONE_LAYER_EXPERIMENT_QUEUE_ID")
        queue_id = int(raw_queue_id) if raw_queue_id is not None else None
        recorded_script_path = Path(
            os.environ.get(
                "ONE_LAYER_EXPERIMENT_ORIGINAL_SCRIPT_PATH",
                str(resolved_script),
            )
        ).resolve()

        with _connect(self.database_path) as connection:
            cursor = connection.execute(
                """
                INSERT INTO experiment_runs (
                    created_at, status, script_path, script_sha256,
                    script_source, hyperparameters_json, environment_json,
                    queue_id
                ) VALUES (?, 'running', ?, ?, ?, ?, ?, ?)
                """,
                (
                    _utc_now(),
                    _display_script_path(recorded_script_path),
                    script_hash,
                    script_source,
                    hyperparameters_json,
                    environment_json,
                    queue_id,
                ),
            )
            self.run_id = int(cursor.lastrowid)
            if queue_id is not None:
                updated = connection.execute(
                    """
                    UPDATE queued_runs
                    SET experiment_run_id = ?
                    WHERE id = ? AND status = 'running'
                    """,
                    (self.run_id, queue_id),
                )
                if updated.rowcount != 1:
                    raise RuntimeError(
                        f"queue item {queue_id} is not an active running job"
                    )

        # Database setup is bookkeeping rather than experiment runtime.
        self._started_at = time.perf_counter()
        self._last_step = 0
        self._total_samples = 0
        self._final_train_loss: float | None = None
        self._zero_loss_streak = 0
        self._stop_reason: str | None = None
        self._training_elapsed_seconds: float | None = None
        self._finished = False
        print(f"experiment_run_id={self.run_id} database={self.database_path}")

    @property
    def elapsed_seconds(self) -> float:
        if self._training_elapsed_seconds is not None:
            return self._training_elapsed_seconds
        return time.perf_counter() - self._started_at

    @property
    def total_samples(self) -> int:
        return self._total_samples

    @property
    def steps(self) -> int:
        return self._last_step

    @property
    def stop_reason(self) -> str | None:
        return self._stop_reason

    @property
    def zero_loss_streak(self) -> int:
        return self._zero_loss_streak

    def observe_step(self, *, step: int, loss: float, samples: int) -> bool:
        """Record a completed step and return True at the stopping condition."""

        if self._training_elapsed_seconds is not None:
            raise RuntimeError("cannot observe a step after training has stopped")
        if step <= self._last_step:
            raise ValueError("experiment steps must be strictly increasing")
        if samples < 1:
            raise ValueError("samples must be positive")

        scalar_loss = float(loss)
        if not math.isfinite(scalar_loss):
            raise FloatingPointError(f"non-finite training loss: {scalar_loss}")
        self._last_step = step
        self._total_samples += int(samples)
        self._final_train_loss = scalar_loss
        if scalar_loss == 0.0:
            self._zero_loss_streak += 1
        else:
            self._zero_loss_streak = 0

        if self._zero_loss_streak < ZERO_LOSS_STREAK_TO_SOLVE:
            return False
        self._stop_reason = "three_consecutive_zero_losses"
        self._training_elapsed_seconds = time.perf_counter() - self._started_at
        return True

    def mark_training_complete(self, reason: str = "max_steps") -> None:
        """Stop the training clock when the loop ends without solving."""

        if self._training_elapsed_seconds is not None:
            return
        self._stop_reason = reason
        self._training_elapsed_seconds = time.perf_counter() - self._started_at

    def finish(self, results: dict[str, Any] | None = None) -> None:
        if self._finished:
            raise RuntimeError("experiment run has already been finalized")
        self.mark_training_complete()
        status = (
            "solved"
            if self._stop_reason == "three_consecutive_zero_losses"
            else "completed"
        )
        self._write_final(status=status, results=results or {}, error=None)

    def _write_final(
        self,
        *,
        status: str,
        results: dict[str, Any],
        error: str | None,
    ) -> None:
        if self._finished:
            return
        if self._training_elapsed_seconds is None:
            self._training_elapsed_seconds = time.perf_counter() - self._started_at
        summary = {
            **results,
            "steps": self._last_step,
            "total_samples": self._total_samples,
            "elapsed_seconds": self._training_elapsed_seconds,
            "final_train_loss": self._final_train_loss,
            "zero_loss_streak": self._zero_loss_streak,
            "stop_reason": self._stop_reason,
        }
        with _connect(self.database_path) as connection:
            connection.execute(
                """
                UPDATE experiment_runs
                SET finished_at = ?, status = ?, stop_reason = ?, steps = ?,
                    total_samples = ?, elapsed_seconds = ?,
                    final_train_loss = ?, zero_loss_streak = ?,
                    results_json = ?, error = ?
                WHERE id = ?
                """,
                (
                    _utc_now(),
                    status,
                    self._stop_reason,
                    self._last_step,
                    self._total_samples,
                    self._training_elapsed_seconds,
                    self._final_train_loss,
                    self._zero_loss_streak,
                    _json_dumps(summary),
                    error,
                    self.run_id,
                ),
            )
        self._finished = True
        print(
            f"experiment_result run_id={self.run_id} status={status} "
            f"steps={self._last_step} samples={self._total_samples} "
            f"elapsed={self._training_elapsed_seconds:.3f}s "
            f"stop_reason={self._stop_reason}"
        )

    def __enter__(self) -> ExperimentRun:
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback) -> bool:
        if exc_type is None:
            if not self._finished:
                self.finish()
            return False

        status = "aborted" if issubclass(exc_type, KeyboardInterrupt) else "failed"
        formatted_error = "".join(
            traceback.format_exception(exc_type, exc_value, exc_traceback)
        )
        self._write_final(status=status, results={}, error=formatted_error)
        return False


def _print_rows(rows: list[sqlite3.Row]) -> None:
    if not rows:
        print("No experiment runs found.")
        return
    header = (
        f"{'ID':>4}  {'STATUS':<9} {'BS':>5} {'LYR':>3} {'DIM':>4} "
        f"{'MASK':<5} {'BOS':>3} {'WIN':>4} {'STEPS':>8} "
        f"{'SAMPLES':>12} {'SEC':>8} {'MAX':>9} {'DIG':>3} "
        f"{'LR':>7} {'SEED':>5} {'QID':>4} {'TAG':<12} SCRIPT"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        hyperparameters = json.loads(row["hyperparameters_json"])
        parameters = hyperparameters.get("cli", hyperparameters)
        model_parameters = hyperparameters.get("model", {})

        def parameter(
            name: str,
            default: str = "—",
            *,
            model_name: str | None = None,
        ) -> str:
            value = parameters.get(name)
            if value is None and model_name is not None:
                value = model_parameters.get(model_name)
            return default if value is None else str(value)

        batch_size = parameter("batch_size")
        steps = "—" if row["steps"] is None else f"{row['steps']:,}"
        samples = (
            "—"
            if row["total_samples"] is None
            else f"{row['total_samples']:,}"
        )
        seconds = (
            "—"
            if row["elapsed_seconds"] is None
            else f"{row['elapsed_seconds']:.3f}"
        )
        ceiling_value = parameters.get("steps")
        ceiling = "—" if ceiling_value is None else f"{int(ceiling_value):,}"
        learning_rate = parameters.get("learning_rate")
        formatted_lr = (
            "—" if learning_rate is None else f"{float(learning_rate):.3g}"
        )
        bos_value = parameters.get("attend_to_bos")
        if bos_value is None:
            bos_value = model_parameters.get("attend_to_bos")
        formatted_bos = (
            "yes"
            if bos_value is None
            else "yes"
            if bos_value
            else "no"
        )
        window = parameters.get("attention_window")
        if window is None and "attention_window" in model_parameters:
            window = model_parameters["attention_window"]
            window = "full" if window is None else window
        formatted_window = "full" if window is None else str(window)
        mask = parameter(
            "attention_mode",
            "bidir",
            model_name="attention_mode",
        ).replace("bidirectional", "bidir")
        queue_id = "—" if row["queue_id"] is None else str(row["queue_id"])
        print(
            f"{row['id']:>4}  {row['status']:<9} {batch_size:>5} "
            f"{parameter('num_layers', model_name='num_layers'):>3} "
            f"{parameter('hidden_dim', model_name='hidden_dim'):>4} "
            f"{mask:<5} {formatted_bos:>3} {formatted_window:>4} "
            f"{steps:>8} {samples:>12} {seconds:>8} {ceiling:>9} "
            f"{parameter('digits'):>3} {formatted_lr:>7} "
            f"{parameter('seed'):>5} {queue_id:>4} "
            f"{parameter('tag', 'legacy'):<12} {row['script_path']}"
        )


def _query_cli() -> None:
    parser = argparse.ArgumentParser(description="Inspect experiment results.")
    parser.add_argument(
        "view",
        nargs="?",
        choices=("recent", "best"),
        default="recent",
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    order = (
        "total_samples ASC, steps ASC, elapsed_seconds ASC, id ASC"
        if args.view == "best"
        else "id DESC"
    )
    where = "WHERE status = 'solved'" if args.view == "best" else ""
    with _connect(args.db.expanduser().resolve()) as connection:
        rows = connection.execute(
            f"""
            SELECT id, status, steps, total_samples, elapsed_seconds,
                   script_path, queue_id, hyperparameters_json
            FROM experiment_runs
            {where}
            ORDER BY {order}
            LIMIT ?
            """,
            (args.limit,),
        ).fetchall()
    _print_rows(rows)


if __name__ == "__main__":
    _query_cli()
