from __future__ import annotations

from math import sqrt
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


REQUIRED_COLUMNS = ("Date", "Open", "High", "Low", "Close", "Volume")
TRADING_DAYS_PER_YEAR = 252


def load_prices(csv_path: str | Path) -> pd.DataFrame:
    """Load, validate, and enrich the TMUS OHLCV dataset."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Input CSV not found: {path}")

    prices = pd.read_csv(path)
    missing_columns = set(REQUIRED_COLUMNS) - set(prices.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns: {missing}")

    prices = prices.loc[:, REQUIRED_COLUMNS].copy()
    prices.columns = ("date", "open", "high", "low", "close", "volume")

    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    for column in ("open", "high", "low", "close", "volume"):
        prices[column] = pd.to_numeric(prices[column], errors="coerce")

    invalid_rows = prices[prices.isna().any(axis=1)]
    if not invalid_rows.empty:
        raise ValueError(f"Found {len(invalid_rows)} rows with invalid or missing values")

    prices = (
        prices.sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .reset_index(drop=True)
    )
    prices["volume"] = prices["volume"].astype("int64")
    prices["daily_return"] = prices["close"].pct_change()
    prices["ma_20"] = prices["close"].rolling(window=20).mean()
    prices["ma_50"] = prices["close"].rolling(window=50).mean()
    prices["volatility_20d"] = (
        prices["daily_return"].rolling(window=20).std() * sqrt(TRADING_DAYS_PER_YEAR)
    )
    prices["drawdown"] = prices["close"] / prices["close"].cummax() - 1
    return prices


def summarize_prices(prices: pd.DataFrame) -> dict[str, Any]:
    """Return the headline metrics used in the report."""
    if prices.empty:
        raise ValueError("Cannot summarize an empty price dataset")

    start = prices.iloc[0]
    end = prices.iloc[-1]
    start_close = float(start["close"])
    end_close = float(end["close"])
    cumulative_return = end_close / start_close - 1

    elapsed_days = max((end["date"] - start["date"]).days, 1)
    elapsed_years = elapsed_days / 365.25
    annualized_return = (1 + cumulative_return) ** (1 / elapsed_years) - 1

    returns = prices["daily_return"].dropna()
    best_day_index = returns.idxmax() if not returns.empty else None
    worst_day_index = returns.idxmin() if not returns.empty else None

    return {
        "start_date": start["date"].date().isoformat(),
        "end_date": end["date"].date().isoformat(),
        "observations": int(len(prices)),
        "start_close": start_close,
        "end_close": end_close,
        "min_close": float(prices["close"].min()),
        "max_close": float(prices["close"].max()),
        "cumulative_return": float(cumulative_return),
        "annualized_return": float(annualized_return),
        "annualized_volatility": float(returns.std() * sqrt(TRADING_DAYS_PER_YEAR)),
        "max_drawdown": float(prices["drawdown"].min()),
        "average_volume": float(prices["volume"].mean()),
        "best_day": _daily_move(prices, returns, best_day_index),
        "worst_day": _daily_move(prices, returns, worst_day_index),
    }


def render_summary_markdown(summary: dict[str, Any]) -> str:
    """Render summary metrics as a compact Markdown report."""
    best_day = summary["best_day"]
    worst_day = summary["worst_day"]

    return "\n".join(
        [
            "# TMUS Stock Analysis Summary",
            "",
            f"Dataset period: **{summary['start_date']}** to **{summary['end_date']}**",
            f"Observations: **{summary['observations']:,} trading days**",
            "",
            "## Headline Metrics",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Starting close | ${summary['start_close']:,.2f} |",
            f"| Ending close | ${summary['end_close']:,.2f} |",
            f"| Lowest close | ${summary['min_close']:,.2f} |",
            f"| Highest close | ${summary['max_close']:,.2f} |",
            f"| Cumulative return | {_format_percent(summary['cumulative_return'])} |",
            f"| Annualized return | {_format_percent(summary['annualized_return'])} |",
            f"| Annualized volatility | {_format_percent(summary['annualized_volatility'])} |",
            f"| Maximum drawdown | {_format_percent(summary['max_drawdown'])} |",
            f"| Average daily volume | {summary['average_volume']:,.0f} shares |",
            "",
            "## Daily Moves",
            "",
            "| Move | Date | Return | Close |",
            "| --- | --- | ---: | ---: |",
            _move_row("Best day", best_day),
            _move_row("Worst day", worst_day),
            "",
        ]
    )


def create_figures(prices: pd.DataFrame, output_dir: str | Path) -> list[Path]:
    """Create reusable figures for the README and report."""
    figures_dir = Path(output_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    generated_paths = [
        _plot_price_trend(prices, figures_dir / "tmus_price_trend.png"),
        _plot_returns_distribution(prices, figures_dir / "tmus_returns_distribution.png"),
        _plot_drawdown(prices, figures_dir / "tmus_drawdown.png"),
    ]
    return generated_paths


def _daily_move(
    prices: pd.DataFrame, returns: pd.Series, index: int | None
) -> dict[str, Any] | None:
    if index is None:
        return None

    row = prices.loc[index]
    return {
        "date": row["date"].date().isoformat(),
        "return": float(returns.loc[index]),
        "close": float(row["close"]),
    }


def _move_row(label: str, move: dict[str, Any] | None) -> str:
    if move is None:
        return f"| {label} | n/a | n/a | n/a |"
    return (
        f"| {label} | {move['date']} | {_format_percent(move['return'])} | "
        f"${move['close']:,.2f} |"
    )


def _format_percent(value: float) -> str:
    return f"{value:.2%}"


def _plot_price_trend(prices: pd.DataFrame, output_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 6), dpi=160)
    ax.plot(prices["date"], prices["close"], label="Close", color="#234f9d", linewidth=1.8)
    ax.plot(prices["date"], prices["ma_20"], label="20-day moving average", color="#00a6a6")
    ax.plot(prices["date"], prices["ma_50"], label="50-day moving average", color="#f28e2b")
    ax.set_title("TMUS Closing Price Trend")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_returns_distribution(prices: pd.DataFrame, output_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6), dpi=160)
    returns = prices["daily_return"].dropna()
    ax.hist(returns, bins=60, color="#234f9d", alpha=0.86)
    ax.axvline(0, color="#242424", linewidth=1)
    ax.set_title("TMUS Daily Returns Distribution")
    ax.set_xlabel("Daily return")
    ax.set_ylabel("Trading days")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_drawdown(prices: pd.DataFrame, output_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5), dpi=160)
    ax.fill_between(prices["date"], prices["drawdown"], 0, color="#c43c39", alpha=0.8)
    ax.set_title("TMUS Drawdown From Prior High")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
