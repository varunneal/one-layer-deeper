#!/usr/bin/env python3
"""A minimal SQLite FIFO worker for local experiment scripts."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Iterator

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiments.harness import (  # noqa: E402
    DEFAULT_DB_PATH,
    _connect,
    _display_script_path,
    _utc_now,
)


MAX_LOG_CHARACTERS = 2 * 1024 * 1024


def _enqueue(
    *,
    database_path: Path,
    script_path: Path,
    script_arguments: list[str],
) -> int:
    resolved_script = script_path.expanduser().resolve()
    if resolved_script.suffix != ".py" or not resolved_script.is_file():
        raise ValueError("queued experiment must be an existing .py file")
    if any(
        argument == "--db" or argument.startswith("--db=")
        for argument in script_arguments
    ):
        raise ValueError(
            "do not pass --db to a queued experiment; the worker supplies it"
        )

    source = resolved_script.read_text(encoding="utf-8")
    source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
    with _connect(database_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO queued_runs (
                enqueued_at, status, script_path, script_sha256,
                script_source, argv_json
            ) VALUES (?, 'queued', ?, ?, ?, ?)
            """,
            (
                _utc_now(),
                str(resolved_script),
                source_hash,
                source,
                json.dumps(script_arguments, separators=(",", ":")),
            ),
        )
        queue_id = int(cursor.lastrowid)
    return queue_id


def _claim_next(database_path: Path) -> sqlite3.Row | None:
    connection = _connect(database_path)
    try:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            """
            SELECT *
            FROM queued_runs
            WHERE status = 'queued'
            ORDER BY enqueued_at, id
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            connection.commit()
            return None
        connection.execute(
            """
            UPDATE queued_runs
            SET status = 'running', started_at = ?, finished_at = NULL,
                worker_pid = ?, attempts = attempts + 1,
                experiment_run_id = NULL, exit_code = NULL,
                log_tail = NULL, error = NULL
            WHERE id = ?
            """,
            (_utc_now(), os.getpid(), row["id"]),
        )
        connection.commit()
        return connection.execute(
            "SELECT * FROM queued_runs WHERE id = ?",
            (row["id"],),
        ).fetchone()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def _finish_queue_item(
    *,
    database_path: Path,
    queue_id: int,
    status: str,
    exit_code: int | None,
    log_tail: str,
    error: str | None,
) -> None:
    with _connect(database_path) as connection:
        if status != "completed":
            experiment_status = "aborted" if status == "aborted" else "failed"
            connection.execute(
                """
                UPDATE experiment_runs
                SET finished_at = ?, status = ?, stop_reason = ?,
                    error = COALESCE(error, ?)
                WHERE id = (
                    SELECT experiment_run_id
                    FROM queued_runs
                    WHERE id = ?
                ) AND status = 'running'
                """,
                (
                    _utc_now(),
                    experiment_status,
                    f"queue_{status}",
                    error,
                    queue_id,
                ),
            )
        connection.execute(
            """
            UPDATE queued_runs
            SET status = ?, finished_at = ?, worker_pid = NULL,
                exit_code = ?, log_tail = ?, error = ?
            WHERE id = ?
            """,
            (
                status,
                _utc_now(),
                exit_code,
                log_tail[-MAX_LOG_CHARACTERS:],
                error,
                queue_id,
            ),
        )


@contextmanager
def _single_worker_lock(database_path: Path) -> Iterator[None]:
    lock_path = Path(f"{database_path}.worker.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"another queue worker already owns {lock_path}"
            ) from error
        lock_file.seek(0)
        lock_file.truncate()
        lock_file.write(f"pid={os.getpid()}\n")
        lock_file.flush()
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _materialize_snapshot(row: sqlite3.Row) -> Path:
    original_path = Path(row["script_path"])
    if not original_path.parent.is_dir():
        raise FileNotFoundError(
            f"experiment directory no longer exists: {original_path.parent}"
        )
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=original_path.parent,
        prefix=f".queued_{row['id']}_",
        suffix=f"_{original_path.name}",
        delete=False,
    ) as snapshot:
        snapshot.write(row["script_source"])
        return Path(snapshot.name)


def _run_claimed(database_path: Path, row: sqlite3.Row) -> None:
    queue_id = int(row["id"])
    original_path = Path(row["script_path"])
    arguments = json.loads(row["argv_json"])
    if not isinstance(arguments, list) or not all(
        isinstance(value, str) for value in arguments
    ):
        _finish_queue_item(
            database_path=database_path,
            queue_id=queue_id,
            status="failed",
            exit_code=None,
            log_tail="",
            error="queued argv_json is invalid",
        )
        return

    snapshot_path: Path | None = None
    process: subprocess.Popen[str] | None = None
    log_tail = ""
    try:
        snapshot_path = _materialize_snapshot(row)
        command = [
            sys.executable,
            str(snapshot_path),
            *arguments,
            "--db",
            str(database_path),
        ]
        environment = os.environ.copy()
        environment["PYTHONUNBUFFERED"] = "1"
        environment["ONE_LAYER_EXPERIMENT_QUEUE_ID"] = str(queue_id)
        environment["ONE_LAYER_EXPERIMENT_ORIGINAL_SCRIPT_PATH"] = str(
            original_path
        )
        print(
            f"queue_start id={queue_id} "
            f"script={_display_script_path(original_path)} "
            f"argv={json.dumps(arguments)}",
            flush=True,
        )
        process = subprocess.Popen(
            command,
            cwd=REPOSITORY_ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log_tail = (log_tail + line)[-MAX_LOG_CHARACTERS:]
        exit_code = process.wait()
        status = "completed" if exit_code == 0 else "failed"
        error = None if exit_code == 0 else f"experiment exited with code {exit_code}"
        _finish_queue_item(
            database_path=database_path,
            queue_id=queue_id,
            status=status,
            exit_code=exit_code,
            log_tail=log_tail,
            error=error,
        )
        print(
            f"queue_finish id={queue_id} status={status} exit_code={exit_code}",
            flush=True,
        )
    except KeyboardInterrupt:
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=10)
        _finish_queue_item(
            database_path=database_path,
            queue_id=queue_id,
            status="aborted",
            exit_code=None if process is None else process.returncode,
            log_tail=log_tail,
            error="queue worker interrupted",
        )
        raise
    except BaseException as error:
        _finish_queue_item(
            database_path=database_path,
            queue_id=queue_id,
            status="failed",
            exit_code=None if process is None else process.returncode,
            log_tail=log_tail,
            error=f"{type(error).__name__}: {error}",
        )
        print(
            f"queue_finish id={queue_id} status=failed error={error}",
            flush=True,
        )
    finally:
        if snapshot_path is not None:
            snapshot_path.unlink(missing_ok=True)


def _work(database_path: Path, *, watch: bool, poll_seconds: float) -> None:
    with _single_worker_lock(database_path):
        print(f"queue_worker pid={os.getpid()} database={database_path}")
        while True:
            row = _claim_next(database_path)
            if row is None:
                if not watch:
                    print("queue_empty")
                    return
                time.sleep(poll_seconds)
                continue
            _run_claimed(database_path, row)


def _list(database_path: Path, limit: int) -> None:
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT id, status, attempts, experiment_run_id, exit_code,
                   script_path, argv_json
            FROM queued_runs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    if not rows:
        print("Queue is empty.")
        return
    header = (
        f"{'ID':>5}  {'STATUS':<10} {'TRY':>3} {'RUN':>5} "
        f"{'EXIT':>4}  COMMAND"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        run_id = "—" if row["experiment_run_id"] is None else row["experiment_run_id"]
        exit_code = "—" if row["exit_code"] is None else row["exit_code"]
        arguments = json.loads(row["argv_json"])
        command = " ".join(
            (_display_script_path(Path(row["script_path"])), *arguments)
        )
        print(
            f"{row['id']:>5}  {row['status']:<10} {row['attempts']:>3} "
            f"{str(run_id):>5} {str(exit_code):>4}  {command}"
        )


def _retry(database_path: Path, queue_ids: list[int]) -> None:
    with _connect(database_path) as connection:
        for queue_id in queue_ids:
            row = connection.execute(
                """
                SELECT status, experiment_run_id
                FROM queued_runs
                WHERE id = ?
                """,
                (queue_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"unknown queue item {queue_id}")
            if row["status"] == "queued":
                print(f"queue_id={queue_id} is already queued")
                continue
            if row["status"] == "running":
                print(
                    f"queue_id={queue_id} was marked running; requeued explicitly"
                )
            if row["experiment_run_id"] is not None:
                connection.execute(
                    """
                    UPDATE experiment_runs
                    SET finished_at = ?, status = 'aborted',
                        stop_reason = 'queue_retried',
                        error = COALESCE(
                            error,
                            'queue item retried before run finalized'
                        )
                    WHERE id = ? AND status = 'running'
                    """,
                    (_utc_now(), row["experiment_run_id"]),
                )
            connection.execute(
                """
                UPDATE queued_runs
                SET status = 'queued', enqueued_at = ?,
                    started_at = NULL, finished_at = NULL,
                    worker_pid = NULL, experiment_run_id = NULL,
                    exit_code = NULL, log_tail = NULL, error = NULL
                WHERE id = ?
                """,
                (_utc_now(), queue_id),
            )
            print(f"requeued queue_id={queue_id}")


def _clear_pending(database_path: Path) -> None:
    with _connect(database_path) as connection:
        cursor = connection.execute(
            "DELETE FROM queued_runs WHERE status = 'queued'"
        )
    print(f"cleared queued_jobs={cursor.rowcount}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Queue local experiment runs.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    add = subparsers.add_parser("add", help="append one experiment to the queue")
    add.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    add.add_argument("script", type=Path)
    add.add_argument("script_arguments", nargs=argparse.REMAINDER)

    listing = subparsers.add_parser("list", help="show queued and completed jobs")
    listing.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    listing.add_argument("--limit", type=int, default=50)

    work = subparsers.add_parser("work", help="run queued jobs sequentially")
    work.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    work.add_argument(
        "--watch",
        action="store_true",
        help="wait for new jobs instead of exiting when the queue is empty",
    )
    work.add_argument("--poll-seconds", type=float, default=1.0)

    retry = subparsers.add_parser("retry", help="requeue failed or interrupted jobs")
    retry.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    retry.add_argument("queue_ids", type=int, nargs="+")

    clear = subparsers.add_parser(
        "clear",
        help="delete pending jobs without touching active or completed runs",
    )
    clear.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)

    args = parser.parse_args()
    if getattr(args, "limit", 1) < 1:
        parser.error("--limit must be positive")
    if getattr(args, "poll_seconds", 1.0) <= 0:
        parser.error("--poll-seconds must be positive")
    return args


def main() -> None:
    args = parse_args()
    database_path = args.db.expanduser().resolve()
    if args.command == "add":
        script_arguments = list(args.script_arguments)
        if script_arguments[:1] == ["--"]:
            script_arguments = script_arguments[1:]
        queue_id = _enqueue(
            database_path=database_path,
            script_path=args.script,
            script_arguments=script_arguments,
        )
        print(f"queued queue_id={queue_id}")
        return
    if args.command == "list":
        _list(database_path, args.limit)
        return
    if args.command == "work":
        _work(
            database_path,
            watch=args.watch,
            poll_seconds=args.poll_seconds,
        )
        return
    if args.command == "retry":
        _retry(database_path, args.queue_ids)
        return
    if args.command == "clear":
        _clear_pending(database_path)
        return
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    main()
