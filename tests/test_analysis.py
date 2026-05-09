import unittest
from pathlib import Path


from tmobile_stock_analysis.analysis import (
    load_prices,
    render_dashboard_html,
    summarize_prices,
)


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_tmus.csv"


class AnalysisTestCase(unittest.TestCase):
    def test_load_prices_sorts_dates_and_adds_features(self) -> None:
        prices = load_prices(FIXTURE_PATH)

        self.assertEqual(
            prices["date"].dt.strftime("%Y-%m-%d").tolist(),
            ["2023-01-02", "2023-01-03", "2023-01-04"],
        )
        self.assertAlmostEqual(prices.loc[1, "daily_return"], 0.2)
        self.assertAlmostEqual(prices.loc[2, "drawdown"], -0.25)

    def test_summarize_prices_returns_headline_metrics(self) -> None:
        summary = summarize_prices(load_prices(FIXTURE_PATH))

        self.assertEqual(summary["start_date"], "2023-01-02")
        self.assertEqual(summary["end_date"], "2023-01-04")
        self.assertEqual(summary["observations"], 3)
        self.assertEqual(summary["start_close"], 10)
        self.assertEqual(summary["end_close"], 9)
        self.assertAlmostEqual(summary["cumulative_return"], -0.1)
        self.assertEqual(summary["best_day"]["date"], "2023-01-03")
        self.assertEqual(summary["worst_day"]["date"], "2023-01-04")

    def test_render_dashboard_html_includes_metrics_and_figures(self) -> None:
        summary = summarize_prices(load_prices(FIXTURE_PATH))

        html = render_dashboard_html(summary)

        self.assertIn("<title>TMUS Performance Dashboard</title>", html)
        self.assertIn("Historical stock view from 2023-01-02 to 2023-01-04", html)
        self.assertIn("Cumulative return", html)
        self.assertIn("-10.00%", html)
        self.assertIn("figures/tmus_price_trend.png", html)
        self.assertIn("figures/tmus_drawdown.png", html)


if __name__ == "__main__":
    unittest.main()
