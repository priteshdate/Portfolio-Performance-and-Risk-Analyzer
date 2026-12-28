import numpy as np
import pandas as pd
import pytest

from app.analytics.performance import (
    calculate_beta,
    calculate_cagr,
    calculate_cumulative_returns,
    calculate_excess_returns,
    calculate_total_return,
)


def test_cumulative_returns_compound_positive_and_negative_returns():
    returns = pd.Series([0.10, -0.05, 0.02], index=["a", "b", "c"])

    result = calculate_cumulative_returns(returns)

    expected = pd.Series([0.10, 0.045, 0.0659], index=returns.index)
    pd.testing.assert_series_equal(result, expected)
    assert result.iloc[-1] != pytest.approx(returns.sum())


def test_total_return_is_compounded():
    returns = pd.Series([0.10, -0.05, 0.02])

    assert calculate_total_return(returns) == pytest.approx(0.0659)


def test_cagr_uses_actual_elapsed_calendar_days():
    dates = pd.to_datetime(["2024-01-01", "2025-01-01"])
    returns = pd.Series([0.10, 0.0], index=dates)

    expected = 1.10 ** (365.25 / 366) - 1.0
    assert calculate_cagr(returns) == pytest.approx(expected)


def test_cagr_rejects_non_positive_compounded_wealth():
    returns = pd.Series([-1.0, 0.10], index=pd.to_datetime(["2024-01-01", "2024-01-02"]))

    with pytest.raises(ValueError, match="positive compounded wealth"):
        calculate_cagr(returns)


def test_excess_returns_aligns_dates_for_outperformance_and_underperformance():
    portfolio = pd.Series(
        [0.03, -0.02, 0.01], index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
    )
    benchmark = pd.Series(
        [0.01, 0.02, 0.00], index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    )

    result = calculate_excess_returns(portfolio, benchmark)

    expected = pd.Series([-0.03, -0.01], index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
    pd.testing.assert_series_equal(result, expected)


def test_beta_matches_independently_calculated_sample_covariance_ratio():
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    portfolio = pd.Series([0.03, -0.01, 0.05, 0.00], index=dates)
    benchmark = pd.Series([0.02, -0.02, 0.03, 0.01], index=dates)

    expected = np.cov(portfolio.to_numpy(), benchmark.to_numpy(), ddof=1)[0, 1] / np.var(
        benchmark.to_numpy(), ddof=1
    )
    assert calculate_beta(portfolio, benchmark) == pytest.approx(expected)


def test_rejects_missing_values_and_duplicate_dates():
    dated_returns = pd.Series([0.01, np.nan], index=pd.to_datetime(["2024-01-01", "2024-01-02"]))
    with pytest.raises(ValueError, match="missing"):
        calculate_cagr(dated_returns)

    duplicate_dates = pd.Series([0.01, 0.02], index=pd.to_datetime(["2024-01-01", "2024-01-01"]))
    with pytest.raises(ValueError, match="duplicate"):
        calculate_excess_returns(duplicate_dates, duplicate_dates)


def test_beta_rejects_zero_variance_and_insufficient_overlap():
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    portfolio = pd.Series([0.01, 0.02], index=dates)
    constant_benchmark = pd.Series([0.01, 0.01], index=dates)
    with pytest.raises(ValueError, match="non-zero variance"):
        calculate_beta(portfolio, constant_benchmark)

    single_overlap_benchmark = pd.Series([0.01], index=pd.to_datetime(["2024-01-02"]))
    with pytest.raises(ValueError, match="At least two"):
        calculate_beta(portfolio, single_overlap_benchmark)


def test_rejects_invalid_series_type_and_non_datetime_comparisons():
    with pytest.raises(ValueError, match="pandas Series"):
        calculate_total_return([0.01, 0.02])

    with pytest.raises(ValueError, match="DatetimeIndex"):
        calculate_excess_returns(pd.Series([0.01]), pd.Series([0.00]))
