from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .analysis import (
    create_figures,
    load_prices,
    render_dashboard_html,
    render_summary_markdown,
    summarize_prices,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a reproducible TMUS stock analysis report."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/tmus.csv"),
        help="Path to the raw TMUS OHLCV CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports"),
        help="Directory where report artifacts will be written.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    prices = load_prices(args.input)
    summary = summarize_prices(prices)

    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "summary.md"
    summary_path.write_text(render_summary_markdown(summary), encoding="utf-8")

    figures = create_figures(prices, args.output / "figures")
    dashboard_path = args.output / "dashboard.html"
    dashboard_path.write_text(render_dashboard_html(summary), encoding="utf-8")

    print(
        "Generated TMUS analysis for "
        f"{summary['observations']:,} trading days "
        f"({summary['start_date']} to {summary['end_date']})."
    )
    print(f"Report: {summary_path}")
    print(f"Dashboard: {dashboard_path}")
    for figure in figures:
        print(f"Figure: {figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
