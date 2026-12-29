"""Command line for portfolio replay, validation and reporting."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from . import __version__
from .core import Config
from .demo import synthetic_panel
from .io import encode, read_csv
from .portfolio import run_portfolio
from .report import portfolio_ledger, render_report
from .validation import above_average
from .walkforward import validate_windows


def _pairs(items: list[str]) -> dict[str, str]:
    result = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not name or not sep or not value:
            raise ValueError("expected NAME=VALUE")
        if name in result:
            raise ValueError(f"duplicate asset or weight: {name}")
        result[name] = value
    return result


def _replay(args: argparse.Namespace) -> dict:
    config = Config(args.cash, args.fee_bps, args.slippage_bps, args.delay)
    weights = _pairs(args.weight) if args.weight else None
    signals = {}
    if args.demo:
        if args.targets:
            raise ValueError("--targets requires CSV assets")
        panel = synthetic_panel()
    else:
        panel = {}
        for name, path in _pairs(args.asset).items():
            with Path(path).open(encoding="utf-8-sig", newline="") as stream:
                try:
                    panel[name], signals[name] = read_csv(stream, with_targets=args.targets)
                except (ValueError, csv.Error) as exc:
                    if len(args.asset) == 1:
                        raise
                    raise ValueError(f"{name}: {exc}") from exc

    if args.targets or args.window is not None:
        if any(x is not None for x in (args.train, args.test, args.gap)):
            raise ValueError("--train, --test and --gap only apply to walk-forward validation")
        if args.window is not None:
            signals = {s: above_average(bars, args.window) for s, bars in panel.items()}
        result = run_portfolio(panel, signals, config, weights=weights)
    else:
        result = validate_windows(
            panel, args.windows or [5, 10, 20, 40], config=config, weights=weights,
            train=90 if args.train is None else args.train,
            test=30 if args.test is None else args.test,
            gap=2 if args.gap is None else args.gap,
        )
    return portfolio_ledger(result, synthetic=args.demo, window=args.window)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="w24-quant-engine portfolio",
        description="Replay synchronized assets. Default: rolling selection of a trailing mean.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="three fictional assets, 272 bars")
    source.add_argument("--asset", action="append", metavar="NAME=CSV", help="repeat per instrument")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--targets", action="store_true", help="use each CSV's target column")
    mode.add_argument("--window", type=int, help="one fixed trailing mean, without fitting")
    mode.add_argument("--windows", type=int, nargs="+", help="candidates (default: 5 10 20 40)")
    parser.add_argument("--train", type=int, help="training bars (default: 90)")
    parser.add_argument("--test", type=int, help="bars per full test fold (default: 30)")
    parser.add_argument("--gap", type=int, help="bars excluded from fitting (default: 2)")
    parser.add_argument("--weight", action="append", metavar="NAME=FRACTION",
                        help="starting fraction per instrument, equal by default")
    parser.add_argument("--cash", default="10000", help="total cash (default: 10000)")
    parser.add_argument("--fee-bps", default="5", help="fee in basis points (default: 5)")
    parser.add_argument("--slippage-bps", default="2", help="slippage in basis points (default: 2)")
    parser.add_argument("--delay", type=int, default=1, help="delay in bars (default: 1)")
    parser.add_argument("--json", action="store_true", help="print the exact ledger as JSON")
    parser.add_argument("--report", type=Path, metavar="NEW.html", help="write an offline dashboard")
    args = parser.parse_args(argv)
    try:
        data = _replay(args)
        if args.report:
            if args.report.suffix.lower() != ".html":
                raise ValueError("choose a new .html file for --report")
            html = render_report(data)
            with args.report.open("x", encoding="utf-8", newline="") as stream:
                stream.write(html)
    except (OSError, ArithmeticError, csv.Error, ValueError) as exc:
        parser.error(str(exc))

    if args.json:
        print(json.dumps(data, default=encode, indent=2))
        return
    source_name = "Synthetic demo" if args.demo else "CSV portfolio"
    summary = data["summary"]
    print(f"W24 Quant Engine {__version__}  |  {source_name}  |  {len(data['assets'])} assets")
    if check := data["validation"]:
        print(f"Out of sample: {len(check['folds'])} folds, {len(data['time'])} bars, "
              f"unused trailing bars: {check['unused_tail']}")
        for i, fold in enumerate(check["folds"], 1):
            print(f"  Fold {i:02}  {encode(fold['test_start'])}  "
                  f"window {fold['window']:>3}  net {fold['net_return']:+.2%}")
    print(f"Equity {data['config']['initial_cash']:.2f} -> {summary['final_equity']:.2f}  |  "
          f"Return {summary['total_return']:+.2%}  |  Drawdown {summary['max_drawdown']:.2%}")
    print(f"Fills {len(data['fills'])}  |  Fees {summary['fees']:.2f}  |  Reserve {data['reserve']:.2f}")
    if args.report:
        print(f"Report: {args.report}")
