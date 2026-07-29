#!/usr/bin/env python3
"""Summarize ``x_squared_modN`` runs grouped by embedding arm.

Reads the experiment database written by ``experiments/harness.py`` and prints
one row per run plus a per-arm median, so embedding formats can be compared on
the harness metric without hand-querying SQLite.

Example:
    uv run python experiments/simple/summarize_x_squared.py --tag-prefix xsq_
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import statistics
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from experiments.harness import DEFAULT_DB_PATH  # noqa: E402


def arm_label(hyperparameters: dict) -> str:
    """Name the embedding variant only, so arms can be paired within a setting."""

    embedding = hyperparameters.get("embedding", {})
    cli = hyperparameters.get("cli", {})
    fmt = embedding.get("format", "learned")
    head = embedding.get("output_head", cli.get("output_head", "tied"))
    parts = [f"{fmt}+{head}"]
    if embedding.get("segment_indicator"):
        parts.append("seg")
    if not embedding.get("rope", True):
        parts.append("norope")
    if embedding.get("trainable"):
        parts.append("trainable")
    scale = embedding.get("scale", 1.0)
    if scale != 1.0:
        parts.append(f"scale{scale:g}")
    return " ".join(parts)


def setting_label(hyperparameters: dict, pairs: int | None) -> str:
    """Name the task/architecture context an arm was run in.

    Runs are only comparable within one of these. Pooling across settings
    hides that a 3-digit run and a 5-digit run answer different questions.
    """

    cli = hyperparameters.get("cli", {})
    bits = cli.get("modulus_bits")
    if isinstance(bits, (list, tuple)):
        bits = ",".join(str(b) for b in bits)
    count = cli.get("modulus_count")
    moduli = "all" if count == 0 else str(count)
    epochs = ""
    if pairs:
        seen = (cli.get("steps") or 0) * (cli.get("batch_size") or 0)
        epochs = f" ~{seen / pairs:.0f}ep" if pairs else ""
    return (
        f"bits={bits} N={moduli} L={cli.get('num_layers')} "
        f"W={cli.get('hidden_dim')} bs={cli.get('batch_size')} "
        f"steps={cli.get('steps')}{epochs}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument(
        "--tag-prefix",
        default="",
        help="only include runs whose --tag starts with this prefix",
    )
    parser.add_argument("--script", default="x_squared_modN.py")
    args = parser.parse_args()

    connection = sqlite3.connect(args.db)
    connection.row_factory = sqlite3.Row
    rows = connection.execute(
        """
        SELECT id, status, steps, total_samples, elapsed_seconds,
               hyperparameters_json, results_json, script_path
        FROM experiment_runs
        ORDER BY id
        """
    ).fetchall()

    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        if args.script not in row["script_path"]:
            continue
        hyperparameters = json.loads(row["hyperparameters_json"])
        cli = hyperparameters.get("cli", {})
        tag = str(cli.get("tag", ""))
        if not tag.startswith(args.tag_prefix):
            continue
        data = hyperparameters.get("data", {})
        pool = data.get("modulus_pool") or []
        pairs = sum(pool) if pool else None
        results = json.loads(row["results_json"] or "{}")
        grouped.setdefault(
            (setting_label(hyperparameters, pairs), arm_label(hyperparameters)),
            [],
        ).append(
            {
                "id": row["id"],
                "status": row["status"],
                "seed": cli.get("seed"),
                "samples": row["total_samples"],
                "steps": row["steps"],
                "accuracy": results.get("final_exact_accuracy"),
            }
        )

    # Runs are only comparable inside one setting, so report per setting.
    for setting in sorted({key[0] for key in grouped}):
        print(f"\n### {setting}")
        print(f"{'ARM':<34} {'N':>3} {'SOLVED':>6} {'SEEDS':<18} "
              f"{'MED ACC':>8}  PER-SEED")
        print("-" * 100)
        arms = sorted(key[1] for key in grouped if key[0] == setting)
        for arm in arms:
            records = sorted(
                grouped[(setting, arm)], key=lambda r: (r["seed"] or 0)
            )
            solved = [r for r in records if r["status"] == "solved"]
            accuracies = [
                r["accuracy"] for r in records if r["accuracy"] is not None
            ]
            median_accuracy = (
                f"{statistics.median(accuracies):.4f}" if accuracies else "—"
            )
            seeds = ",".join(str(r["seed"]) for r in records)
            per_seed = " ".join(
                "—" if r["accuracy"] is None else f"{r['accuracy']:.4f}"
                for r in records
            )
            print(
                f"{arm:<34} {len(records):>3} {len(solved):>6} "
                f"{seeds:<18} {median_accuracy:>8}  {per_seed}"
            )


if __name__ == "__main__":
    main()
