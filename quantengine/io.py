"""Read one strictly ordered price series and emit a replayable JSON ledger."""

from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime
from decimal import Decimal
from typing import TextIO

from . import __version__
from .core import Bar, Result, checked_bars, number
from .risk import Stress, max_drawdown


def read_csv(stream: TextIO, *, with_targets: bool = True) -> tuple[tuple[Bar, ...], tuple[int, ...]]:
    """Read named columns. Explicit UTC offsets are required for all timestamps."""
    reader = csv.DictReader(stream, strict=True)
    fields = reader.fieldnames or []
    required = {"time", "open", "high", "low", "close"}
    if with_targets:
        required.add("target")
    missing = required.difference(fields)
    if missing:
        raise ValueError("missing columns: " + ", ".join(sorted(missing)))
    if len(fields) != len(set(fields)):
        raise ValueError("duplicate column names")

    bars, targets = [], []
    for row in reader:
        try:
            if None in row or None in row.values():
                raise ValueError("unexpected number of columns")
            try:
                time = datetime.fromisoformat(row["time"])
            except ValueError:
                # fromisoformat includes the original cell in its exception.
                raise ValueError("invalid timestamp") from None
            prices = [number(row[key], key) for key in ("open", "high", "low", "close")]
            bar = Bar(time, *prices)
            if bars and bars[-1].time >= bar.time:
                raise ValueError("timestamps must be unique and strictly increasing")
            bars.append(bar)
            if with_targets:
                value = row["target"].strip()
                if value not in ("0", "1"):
                    raise ValueError("target must be 0 or 1")
                targets.append(int(value))
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"CSV line {reader.line_num}: {exc}") from exc
    return checked_bars(bars), tuple(targets)


def encode(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat().replace("+00:00", "Z")
    if isinstance(value, Decimal):
        return str(value)
    raise TypeError(f"cannot serialize {type(value)}")


def ledger(result: Result, *, window: int | None, stress: Stress | None) -> dict:
    return {
        "version": __version__,
        "config": asdict(result.config),
        "strategy": {"name": "above_average", "window": window} if window else {"name": "targets"},
        "summary": {
            "final_equity": result.equity[-1],
            "total_return": result.total_return,
            "max_drawdown": max_drawdown(result.equity),
            "fees": result.fees,
            "open_position": bool(result.marks[-1].units),
        },
        "marks": [asdict(mark) for mark in result.marks],
        "fills": [asdict(fill) for fill in result.fills],
        "stress": asdict(stress) if stress else None,
    }
