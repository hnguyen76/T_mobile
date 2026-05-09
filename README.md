# T-Mobile (TMUS) Stock Analysis

A reproducible Python data project that explores historical T-Mobile US, Inc.
(`TMUS`) stock prices from a raw OHLCV CSV file. The project cleans the input
data, calculates core risk and return metrics, and generates charts that can be
used in a portfolio, report, or GitHub README.

![TMUS closing price trend](reports/figures/tmus_price_trend.png)

## Project Highlights

- Validates and sorts raw OHLCV data from `data/raw/tmus.csv`.
- Calculates daily returns, 20-day and 50-day moving averages, rolling
  volatility, cumulative return, annualized return, and maximum drawdown.
- Generates a Markdown summary report, a static HTML dashboard, and reusable
  PNG figures.
- Includes automated tests and a GitHub Actions CI workflow.

## Repository Structure

```text
.
├── data/
│   └── raw/tmus.csv
├── reports/
│   ├── figures/
│   └── summary.md
├── src/
│   └── tmobile_stock_analysis/
├── tests/
├── .github/workflows/ci.yml
├── pyproject.toml
└── README.md
```

## Dataset

The included dataset contains 2,420 trading days of historical `TMUS` prices,
from May 1, 2013 through December 7, 2022.

Columns:

- `Date`
- `Open`
- `High`
- `Low`
- `Close`
- `Volume`

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
tmus-analysis
python -m unittest discover -s tests
```

The analysis command writes:

- `reports/summary.md`
- `reports/dashboard.html`
- `reports/figures/tmus_price_trend.png`
- `reports/figures/tmus_returns_distribution.png`
- `reports/figures/tmus_drawdown.png`

Open `reports/dashboard.html` in a browser for a polished dashboard layer with
headline metrics, daily-move highlights, and the generated charts.

## Example Results

After running the analysis, see `reports/summary.md` for the latest generated
metrics. The report includes cumulative return, annualized return, annualized
volatility, maximum drawdown, average volume, and the best and worst daily
price moves in the dataset.

## Notes

This repository is for educational data analysis only. It is not financial
advice, and the historical dataset does not include prices after December 7,
2022.
