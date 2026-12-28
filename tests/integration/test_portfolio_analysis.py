import numpy as np
import pandas as pd
import pytest

from app.analytics.performance import calculate_cagr, calculate_total_return
from app.data.providers.base import MarketDataProvider
from app.engine import analyze_portfolio


class FakeMarketDataProvider(MarketDataProvider):
    """Deterministic provider used solely by integration tests."""

    def __init__(self, prices_by_symbol: dict[str, pd.Series], error: Exception | None = None):
        self.prices_by_symbol = prices_by_symbol
        self.error = error
        self.requests: list[list[str]] = []

    def fetch_prices(self, symbols: list[str], start: str, end: str) -> pd.DataFrame:
        self.requests.append(symbols.copy())
        if self.error is not None:
            raise self.error
        return pd.concat([self.prices_by_symbol[symbol] for symbol in symbols], axis=1, keys=symbols)


@pytest.fixture
def market_data():
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    return {
        "AAA": pd.Series([100, 105, 100, 108, 106], index=dates),
        "BBB": pd.Series([200, 196, 202, 198, 204], index=dates),
        "INDEX": pd.Series([300, 306, 300, 309, 312], index=dates),
    }


def test_successful_analysis_without_benchmark_and_correct_core_metrics(market_data):
    weights = pd.Series({"AAA": 0.6, "BBB": 0.4})
    result = analyze_portfolio(
        ["AAA", "BBB"], weights, "2024-01-01", "2024-01-06", provider=FakeMarketDataProvider(market_data)
    )

    expected_returns = result.asset_returns["AAA"] * 0.6 + result.asset_returns["BBB"] * 0.4
    pd.testing.assert_series_equal(result.portfolio_returns, expected_returns, check_names=False)
    assert result.total_return == pytest.approx(calculate_total_return(expected_returns))
    assert result.cagr == pytest.approx(calculate_cagr(expected_returns))
    assert result.annualized_volatility > 0
    assert np.isfinite(result.sharpe_ratio)
    assert np.isfinite(result.sortino_ratio)
    assert result.benchmark is None


def test_successful_analysis_with_separate_benchmark_and_date_alignment(market_data):
    benchmark_dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-06"])
    market_data["INDEX"] = pd.Series([300, 306, 300, 309, 312], index=benchmark_dates)
    provider = FakeMarketDataProvider(market_data)
    weights = pd.Series({"AAA": 0.6, "BBB": 0.4})

    result = analyze_portfolio(
        ["AAA", "BBB"], weights, "2024-01-01", "2024-01-07", "INDEX", provider
    )

    assert provider.requests == [["AAA", "BBB"], ["INDEX"]]
    assert list(result.asset_returns.columns) == ["AAA", "BBB"]
    assert list(result.marginal_risk_contribution.index) == ["AAA", "BBB"]
    assert result.benchmark is not None
    assert result.benchmark.symbol == "INDEX"
    assert result.benchmark.aligned_portfolio_returns.index.equals(
        result.benchmark.aligned_benchmark_returns.index
    )
    assert result.benchmark.aligned_portfolio_returns.index.min() == pd.Timestamp("2024-01-03")
    assert result.benchmark.excess_returns.index.equals(
        result.benchmark.aligned_portfolio_returns.index
    )


def test_risk_contribution_outputs_reconcile_to_portfolio_volatility(market_data):
    result = analyze_portfolio(
        ["AAA", "BBB"], pd.Series({"AAA": 0.5, "BBB": 0.5}), "2024-01-01", "2024-01-06",
        provider=FakeMarketDataProvider(market_data),
    )

    assert result.component_risk_contribution.sum() == pytest.approx(
        result.annualized_volatility / np.sqrt(250)
    )
    assert result.percentage_risk_contribution.sum() == pytest.approx(100.0)


def test_invalid_prices_symbols_weights_and_provider_errors_are_meaningful(market_data):
    with pytest.raises(ValueError, match="non-empty list"):
        analyze_portfolio([], pd.Series(dtype=float), "2024-01-01", "2024-01-06", provider=FakeMarketDataProvider(market_data))
    with pytest.raises(ValueError, match="exactly match"):
        analyze_portfolio(["AAA", "BBB"], pd.Series({"AAA": 0.5, "OTHER": 0.5}), "2024-01-01", "2024-01-06", provider=FakeMarketDataProvider(market_data))
    with pytest.raises(RuntimeError, match="Failed to fetch portfolio prices"):
        analyze_portfolio(["AAA", "BBB"], pd.Series({"AAA": 0.5, "BBB": 0.5}), "2024-01-01", "2024-01-06", provider=FakeMarketDataProvider(market_data, RuntimeError("offline")))

    invalid_data = market_data.copy()
    invalid_data["AAA"] = invalid_data["AAA"].copy()
    invalid_data["AAA"].iloc[1] = np.nan
    with pytest.raises(ValueError, match="Missing prices"):
        analyze_portfolio(["AAA", "BBB"], pd.Series({"AAA": 0.5, "BBB": 0.5}), "2024-01-01", "2024-01-06", provider=FakeMarketDataProvider(invalid_data))


def test_original_weights_are_not_mutated(market_data):
    weights = pd.Series({"AAA": 0.6, "BBB": 0.4})
    original_weights = weights.copy(deep=True)

    analyze_portfolio(["AAA", "BBB"], weights, "2024-01-01", "2024-01-06", provider=FakeMarketDataProvider(market_data))

    pd.testing.assert_series_equal(weights, original_weights)
