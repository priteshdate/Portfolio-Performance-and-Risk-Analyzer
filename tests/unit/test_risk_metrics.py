import numpy as np
import pandas as pd
import pytest

from app.risk.metrics import (
    calculate_drawdowns,
    calculate_historical_cvar,
    calculate_historical_var,
    calculate_max_drawdown,
    calculate_max_drawdown_duration,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
)


def test_sharpe_ratio_matches_manual_daily_risk_free_conversion():
    returns = pd.Series([0.01, 0.03, -0.01, 0.02])
    annual_rate = 0.05
    trading_days = 250
    daily_rate = (1 + annual_rate) ** (1 / trading_days) - 1
    excess = returns - daily_rate
    expected = excess.mean() / excess.std(ddof=1) * np.sqrt(trading_days)

    assert calculate_sharpe_ratio(returns, annual_rate, trading_days) == pytest.approx(expected)


def test_sortino_ratio_matches_manual_downside_deviation():
    returns = pd.Series([0.02, -0.01, 0.03, -0.02])
    daily_rate = 0.0
    downside = np.sqrt(np.mean(np.minimum((returns - daily_rate).to_numpy(), 0.0) ** 2))
    expected = (returns - daily_rate).mean() / downside * np.sqrt(250)

    assert calculate_sortino_ratio(returns) == pytest.approx(expected)


def test_annual_rate_is_geometrically_converted_to_daily_rate():
    returns = pd.Series([0.01, 0.02, -0.01])
    annual_rate = 0.21
    days = 2
    daily_rate = (1 + annual_rate) ** (1 / days) - 1
    expected = (returns - daily_rate).mean() / (returns - daily_rate).std(ddof=1) * np.sqrt(days)

    assert calculate_sharpe_ratio(returns, annual_rate, days) == pytest.approx(expected)


def test_sharpe_and_sortino_reject_zero_denominators():
    with pytest.raises(ValueError, match="zero volatility"):
        calculate_sharpe_ratio(pd.Series([0.01, 0.01]))
    with pytest.raises(ValueError, match="zero downside"):
        calculate_sortino_ratio(pd.Series([0.01, 0.02]))


def test_drawdowns_include_losses_recovery_and_preserve_index():
    index = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])
    returns = pd.Series([0.10, -0.10, 0.0, 1 / 9], index=index)

    drawdowns = calculate_drawdowns(returns)

    expected = pd.Series([0.0, -0.10, -0.10, 0.0], index=index)
    pd.testing.assert_series_equal(drawdowns, expected)
    assert calculate_max_drawdown(returns) == pytest.approx(-0.10)


def test_max_drawdown_duration_counts_observations_below_peak():
    returns = pd.Series([0.10, -0.05, -0.05, 0.0, 0.12])

    assert calculate_max_drawdown_duration(returns) == 3


def test_historical_var_matches_manually_calculated_quantile():
    returns = pd.Series([-0.10, -0.04, 0.01, 0.03, 0.08])
    expected = -returns.quantile(0.20, interpolation="linear")

    assert calculate_historical_var(returns, confidence_level=0.80) == pytest.approx(expected)


def test_historical_cvar_matches_tail_average_including_threshold():
    returns = pd.Series([-0.10, -0.04, 0.01, 0.03, 0.08])
    threshold = returns.quantile(0.40, interpolation="linear")
    expected = -returns[returns <= threshold].mean()

    assert calculate_historical_cvar(returns, confidence_level=0.60) == pytest.approx(expected)


@pytest.mark.parametrize("confidence_level", [0, 1, -0.1, 1.1, np.nan])
def test_rejects_invalid_confidence_levels(confidence_level):
    with pytest.raises(ValueError):
        calculate_historical_var(pd.Series([0.01, -0.01]), confidence_level)


@pytest.mark.parametrize(
    "returns",
    [
        pd.Series(dtype=float),
        pd.Series([0.01, np.nan]),
        pd.Series([0.01, np.inf]),
        pd.Series(["invalid", 0.01]),
        pd.Series([-1.01, 0.01]),
    ],
)
def test_rejects_invalid_returns(returns):
    with pytest.raises(ValueError):
        calculate_drawdowns(returns)


@pytest.mark.parametrize("risk_free_rate", [-1.0, np.inf, "0.05"])
def test_rejects_invalid_risk_free_rates(risk_free_rate):
    with pytest.raises(ValueError):
        calculate_sharpe_ratio(pd.Series([0.01, 0.02]), risk_free_rate)


@pytest.mark.parametrize("trading_days", [0, -250, 250.0, True])
def test_rejects_invalid_trading_days(trading_days):
    with pytest.raises(ValueError):
        calculate_sortino_ratio(pd.Series([0.01, -0.01]), trading_days=trading_days)


def test_does_not_mutate_input_returns():
    returns = pd.Series([0.10, -0.05, 0.02], index=["first", "second", "third"])
    original = returns.copy(deep=True)

    calculate_sharpe_ratio(returns)
    calculate_drawdowns(returns)
    calculate_historical_cvar(returns)

    pd.testing.assert_series_equal(returns, original)
