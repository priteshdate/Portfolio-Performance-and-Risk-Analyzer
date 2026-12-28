
import pandas as pd


def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate daily simple returns from historical asset prices."""

    if prices.empty:
        raise ValueError("Price data cannot be empty.")

    if prices.isnull().any().any():
        raise ValueError("Price data contains missing values.")

    if (prices <= 0).any().any():
        raise ValueError("Prices must be greater than zero.")

    return prices.pct_change(fill_method=None).iloc[1:]


def calculate_mean_returns(returns: pd.DataFrame) -> pd.Series:
    """Calculate the arithmetic mean return for each asset."""

    if returns.empty:
        raise ValueError("Return data cannot be empty.")

    if returns.isnull().any().any():
        raise ValueError("Return data contains missing values.")

    return returns.mean()


def calculate_volatility(returns: pd.DataFrame) -> pd.Series:
    """Calculate historical daily volatility for each asset."""

    if returns.empty:
        raise ValueError("Return data cannot be empty.")

    if returns.isnull().any().any():
        raise ValueError("Return data contains missing values.")

    if len(returns) < 2:
        raise ValueError("At least two observations are required.")

    return returns.std()


def annualize_volatility(
    daily_volatility: pd.Series,
    trading_days: int = 250
) -> pd.Series:
    """Convert daily volatility into annualized volatility."""

    if daily_volatility.empty:
        raise ValueError("Daily volatility cannot be empty.")

    if daily_volatility.isnull().any():
        raise ValueError("Daily volatility contains missing values.")

    if (daily_volatility < 0).any():
        raise ValueError("Volatility cannot be negative.")

    if trading_days <= 0:
        raise ValueError("Trading days must be positive.")

    return daily_volatility * (trading_days ** 0.5)


def calculate_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Calculate sample covariance between asset returns."""

    if returns.empty:
        raise ValueError("Return data cannot be empty.")

    if returns.isnull().any().any():
        raise ValueError("Return data contains missing values.")

    if len(returns) < 2:
        raise ValueError("At least two observations are required.")

    return returns.cov()


def calculate_correlation(returns: pd.DataFrame) -> pd.DataFrame:
    """Calculate pairwise correlation between asset returns."""

    if returns.empty:
        raise ValueError("Return data cannot be empty.")

    if returns.isnull().any().any():
        raise ValueError("Return data contains missing values.")

    if len(returns) < 2:
        raise ValueError("At least two observations are required.")

    return returns.corr()
