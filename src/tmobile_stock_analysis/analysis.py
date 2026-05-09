from __future__ import annotations

from html import escape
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


def render_dashboard_html(summary: dict[str, Any]) -> str:
    """Render a static HTML dashboard around the generated report figures."""
    best_day = summary["best_day"]
    worst_day = summary["worst_day"]
    metric_cards = [
        ("Ending close", _format_currency(summary["end_close"]), "Latest close in the dataset"),
        ("Cumulative return", _format_percent(summary["cumulative_return"]), "Total price return"),
        ("Annualized return", _format_percent(summary["annualized_return"]), "Compounded yearly pace"),
        (
            "Annualized volatility",
            _format_percent(summary["annualized_volatility"]),
            "Daily-return risk scaled to a year",
        ),
        ("Maximum drawdown", _format_percent(summary["max_drawdown"]), "Largest retreat from a prior high"),
        ("Average volume", f"{summary['average_volume']:,.0f}", "Average daily shares traded"),
    ]

    return "\n".join(
        [
            "<!doctype html>",
            '<html lang="en">',
            "<head>",
            '  <meta charset="utf-8">',
            '  <meta name="viewport" content="width=device-width, initial-scale=1">',
            "  <title>TMUS Performance Dashboard</title>",
            "  <style>",
            _dashboard_styles(),
            "  </style>",
            "</head>",
            "<body>",
            '  <main class="dashboard-shell">',
            '    <section class="hero">',
            '      <div class="hero-copy">',
            '        <p class="eyebrow">T-Mobile US, Inc. / TMUS</p>',
            "        <h1>Performance Dashboard</h1>",
            f"        <p>Historical stock view from {_html(summary['start_date'])} to {_html(summary['end_date'])}, covering {summary['observations']:,} trading days.</p>",
            "      </div>",
            '      <div class="hero-stat">',
            "        <span>Price range</span>",
            f"        <strong>{_format_currency(summary['min_close'])} - {_format_currency(summary['max_close'])}</strong>",
            "      </div>",
            "    </section>",
            '    <section class="metrics-grid" aria-label="Headline metrics">',
            *[_metric_card(label, value, detail) for label, value, detail in metric_cards],
            "    </section>",
            '    <section class="insight-band" aria-label="Daily move summary">',
            _move_summary("Best day", best_day),
            _move_summary("Worst day", worst_day),
            f'      <article><span>Starting close</span><strong>{_format_currency(summary["start_close"])}</strong><small>First close in the dataset</small></article>',
            "    </section>",
            '    <section class="chart-grid" aria-label="Analysis charts">',
            _chart_panel(
                "Closing Price Trend",
                "Close price with 20-day and 50-day moving averages.",
                "figures/tmus_price_trend.png",
            ),
            _chart_panel(
                "Daily Returns Distribution",
                "Histogram of daily percentage moves across the dataset.",
                "figures/tmus_returns_distribution.png",
            ),
            _chart_panel(
                "Drawdown From Prior High",
                "Depth of each decline from the previous closing-price peak.",
                "figures/tmus_drawdown.png",
            ),
            "    </section>",
            '    <footer class="dashboard-footer">',
            "      <span>Generated from data/raw/tmus.csv</span>",
            "      <span>Educational analysis only; not financial advice.</span>",
            "    </footer>",
            "  </main>",
            "</body>",
            "</html>",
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


def _format_currency(value: float) -> str:
    return f"${value:,.2f}"


def _html(value: object) -> str:
    return escape(str(value), quote=True)


def _metric_card(label: str, value: str, detail: str) -> str:
    return "\n".join(
        [
            '      <article class="metric-card">',
            f"        <span>{_html(label)}</span>",
            f"        <strong>{_html(value)}</strong>",
            f"        <small>{_html(detail)}</small>",
            "      </article>",
        ]
    )


def _move_summary(label: str, move: dict[str, Any] | None) -> str:
    if move is None:
        value = "n/a"
        detail = "No daily-return data available"
    else:
        value = _format_percent(move["return"])
        detail = f"{move['date']} close {_format_currency(move['close'])}"

    return "\n".join(
        [
            "      <article>",
            f"        <span>{_html(label)}</span>",
            f"        <strong>{_html(value)}</strong>",
            f"        <small>{_html(detail)}</small>",
            "      </article>",
        ]
    )


def _chart_panel(title: str, description: str, image_path: str) -> str:
    return "\n".join(
        [
            '      <article class="chart-panel">',
            "        <header>",
            f"          <h2>{_html(title)}</h2>",
            f"          <p>{_html(description)}</p>",
            "        </header>",
            f'        <img src="{_html(image_path)}" alt="{_html(title)} chart">',
            "      </article>",
        ]
    )


def _dashboard_styles() -> str:
    return """
    :root {
      color-scheme: light;
      --ink: #17202a;
      --muted: #5d6673;
      --panel: #ffffff;
      --paper: #f5f7fb;
      --line: #d9dee8;
      --accent: #e20074;
      --teal: #007a78;
      --gold: #b87503;
      --shadow: 0 18px 44px rgba(23, 32, 42, 0.08);
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      min-width: 320px;
      color: var(--ink);
      background: var(--paper);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      line-height: 1.5;
    }

    .dashboard-shell {
      width: min(1180px, calc(100% - 32px));
      margin: 0 auto;
      padding: 28px 0 36px;
    }

    .hero {
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(240px, 340px);
      gap: 20px;
      align-items: stretch;
      margin-bottom: 20px;
    }

    .hero-copy,
    .hero-stat,
    .metric-card,
    .insight-band article,
    .chart-panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
    }

    .hero-copy {
      padding: 34px;
      border-top: 5px solid var(--accent);
    }

    .eyebrow {
      margin: 0 0 10px;
      color: var(--accent);
      font-size: 0.78rem;
      font-weight: 800;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }

    h1,
    h2,
    p {
      margin-top: 0;
    }

    h1 {
      margin-bottom: 12px;
      font-size: clamp(2.3rem, 4vw, 4.2rem);
      line-height: 0.95;
      letter-spacing: 0;
    }

    .hero-copy p:last-child {
      margin-bottom: 0;
      max-width: 720px;
      color: var(--muted);
      font-size: 1.02rem;
    }

    .hero-stat {
      display: flex;
      min-height: 180px;
      flex-direction: column;
      justify-content: space-between;
      padding: 28px;
      background: #17202a;
      color: #ffffff;
    }

    .hero-stat span,
    .metric-card span,
    .insight-band span {
      color: inherit;
      font-size: 0.76rem;
      font-weight: 800;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }

    .hero-stat strong {
      font-size: 2rem;
      line-height: 1.05;
    }

    .metrics-grid {
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }

    .metric-card {
      min-height: 156px;
      padding: 18px;
    }

    .metric-card strong {
      display: block;
      margin: 16px 0 10px;
      color: var(--teal);
      font-size: 1.65rem;
      line-height: 1.05;
      overflow-wrap: anywhere;
    }

    .metric-card small,
    .insight-band small,
    .chart-panel p,
    .dashboard-footer {
      color: var(--muted);
    }

    .insight-band {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }

    .insight-band article {
      min-height: 128px;
      padding: 20px;
      border-left: 5px solid var(--gold);
    }

    .insight-band strong {
      display: block;
      margin: 10px 0 6px;
      font-size: 1.65rem;
      line-height: 1.05;
    }

    .chart-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 20px;
    }

    .chart-panel {
      display: grid;
      gap: 14px;
      padding: 20px;
    }

    .chart-panel:first-child {
      grid-column: 1 / -1;
    }

    .chart-panel h2 {
      margin-bottom: 6px;
      font-size: 1.15rem;
      letter-spacing: 0;
    }

    .chart-panel p {
      margin-bottom: 0;
    }

    .chart-panel img {
      display: block;
      width: 100%;
      min-height: 280px;
      object-fit: contain;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #ffffff;
    }

    .dashboard-footer {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 12px;
      padding: 22px 2px 0;
      font-size: 0.9rem;
    }

    @media (max-width: 980px) {
      .hero,
      .chart-grid {
        grid-template-columns: 1fr;
      }

      .metrics-grid {
        grid-template-columns: repeat(3, minmax(0, 1fr));
      }
    }

    @media (max-width: 720px) {
      .dashboard-shell {
        width: min(100% - 20px, 680px);
        padding-top: 10px;
      }

      .hero-copy,
      .hero-stat,
      .metric-card,
      .insight-band article,
      .chart-panel {
        box-shadow: none;
      }

      .hero-copy,
      .hero-stat {
        padding: 22px;
      }

      .metrics-grid,
      .insight-band {
        grid-template-columns: 1fr;
      }

      .metric-card {
        min-height: 132px;
      }

      .chart-panel img {
        min-height: 220px;
      }
    }
    """.strip()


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
