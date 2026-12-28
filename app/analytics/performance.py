import numpy as np
import pandas as pd


def _validate_returns(returns: pd.Series, name: str) -> pd.Series:
    """Validate a non-empty, finite numeric return series without altering it."""
    if not isinstance(returns, pd.Series):
        raise ValueError(f"{name} must be a pandas Series.")
    if returns.empty:
        raise ValueError(f"{name} cannot be empty.")

    try:
        values = returns.to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain numeric values.") from error

    if not np.isfinite(values).all():
        raise ValueError(f"{name} must not contain missing or infinite values.")
    return returns.astype(float)


def _validate_dated_returns(returns: pd.Series, name: str) -> pd.Series:
    """Validate returns that must be indexed by unique calendar dates."""
    validated_returns = _validate_returns(returns, name)
    if not isinstance(validated_returns.index, pd.DatetimeIndex):
        raise ValueError(f"{name} must have a DatetimeIndex.")
    if validated_returns.index.hasnans:
        raise ValueError(f"{name} index must not contain missing dates.")
    if validated_returns.index.has_duplicates:
        raise ValueError(f"{name} index must not contain duplicate dates.")
    return validated_returns


def _aligned_returns(
    portfolio_returns: pd.Series, benchmark_returns: pd.Series
) -> pd.DataFrame:
    """Validate two dated series and return only their exact date intersection."""
    portfolio = _validate_dated_returns(portfolio_returns, "Portfolio returns")
    benchmark = _validate_dated_returns(benchmark_returns, "Benchmark returns")
    aligned = pd.concat([portfolio, benchmark], axis=1, join="inner")
    if aligned.empty:
        raise ValueError("Portfolio and benchmark returns have no overlapping dates.")
    aligned.columns = ["portfolio", "benchmark"]
    return aligned


def calculate_cumulative_returns(returns: pd.Series) -> pd.Series:
    """Calculate compounded cumulative returns for every observation in ``returns``."""
    validated_returns = _validate_returns(returns, "Returns")
    return (1.0 + validated_returns).cumprod() - 1.0


def calculate_total_return(returns: pd.Series) -> float:
    """Calculate the compounded return across the full return series."""
    validated_returns = _validate_returns(returns, "Returns")
    return float((1.0 + validated_returns).prod() - 1.0)


def calculate_cagr(returns: pd.Series) -> float:
    """Calculate CAGR from compounded wealth and actual elapsed calendar days."""
    validated_returns = _validate_dated_returns(returns, "Returns")
    elapsed_days = (validated_returns.index.max() - validated_returns.index.min()).total_seconds() / 86400
    if elapsed_days <= 0:
        raise ValueError("Returns must span a positive calendar duration.")

    ending_wealth = float((1.0 + validated_returns).prod())
    if ending_wealth <= 0:
        raise ValueError("Returns must produce positive compounded wealth for CAGR.")

    return float(ending_wealth ** (365.25 / elapsed_days) - 1.0)


def calculate_excess_returns(
    portfolio_returns: pd.Series, benchmark_returns: pd.Series
) -> pd.Series:
    """Calculate portfolio return minus benchmark return on overlapping dates only."""
    aligned = _aligned_returns(portfolio_returns, benchmark_returns)
    return aligned["portfolio"] - aligned["benchmark"]


def calculate_beta(portfolio_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Calculate beta using sample covariance divided by sample benchmark variance."""
    aligned = _aligned_returns(portfolio_returns, benchmark_returns)
    if len(aligned) < 2:
        raise ValueError("At least two overlapping return observations are required for beta.")

    benchmark_variance = float(aligned["benchmark"].var(ddof=1))
    if np.isclose(benchmark_variance, 0.0):
        raise ValueError("Benchmark returns must have non-zero variance.")

    covariance = float(aligned["portfolio"].cov(aligned["benchmark"]))
    return covariance / benchmark_variance
