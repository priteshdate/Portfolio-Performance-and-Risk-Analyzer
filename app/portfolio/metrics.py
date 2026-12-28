import numpy as np
import pandas as pd


_WEIGHT_TOLERANCE = 1e-8


def _validate_returns(asset_returns: pd.DataFrame, *, min_observations: int = 1) -> None:
    """Validate historical asset-return observations."""
    if not isinstance(asset_returns, pd.DataFrame):
        raise ValueError("Asset returns must be a pandas DataFrame.")
    if asset_returns.empty:
        raise ValueError("Asset returns cannot be empty.")
    if asset_returns.shape[1] == 0:
        raise ValueError("Asset returns must contain at least one asset.")
    if len(asset_returns) < min_observations:
        raise ValueError(f"At least {min_observations} return observations are required.")
    if asset_returns.columns.has_duplicates:
        raise ValueError("Asset return columns must be unique.")

    try:
        values = asset_returns.to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Asset returns must contain numeric values.") from error

    if not np.isfinite(values).all():
        raise ValueError("Asset returns must not contain missing or non-finite values.")


def _validate_weights(weights: pd.Series, asset_returns: pd.DataFrame) -> pd.Series:
    """Validate and align labelled portfolio weights to return columns."""
    if not isinstance(weights, pd.Series):
        raise ValueError("Weights must be a pandas Series indexed by asset name.")
    if weights.empty:
        raise ValueError("Weights cannot be empty.")
    if weights.index.has_duplicates:
        raise ValueError("Weight index must contain unique asset names.")
    if not weights.index.equals(asset_returns.columns):
        raise ValueError("Weight asset names must exactly match asset return columns.")

    try:
        numeric_weights = weights.astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError("Weights must contain numeric values.") from error

    values = numeric_weights.to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Weights must not contain missing or non-finite values.")
    if (values < 0).any():
        raise ValueError("Weights must be non-negative.")
    if not np.isclose(values.sum(), 1.0, rtol=0.0, atol=_WEIGHT_TOLERANCE):
        raise ValueError("Weights must sum to 1.")

    return numeric_weights


def calculate_portfolio_returns(
    weights: pd.Series, asset_returns: pd.DataFrame
) -> pd.Series:
    """Calculate each period's portfolio return as the weighted asset return sum."""
    _validate_returns(asset_returns)
    validated_weights = _validate_weights(weights, asset_returns)
    return asset_returns.dot(validated_weights)


def calculate_expected_portfolio_return(
    weights: pd.Series, asset_returns: pd.DataFrame
) -> float:
    """Calculate the arithmetic mean of historical portfolio returns."""
    portfolio_returns = calculate_portfolio_returns(weights, asset_returns)
    return float(portfolio_returns.mean())


def calculate_portfolio_variance(
    weights: pd.Series, asset_returns: pd.DataFrame
) -> float:
    """Calculate sample portfolio variance using the asset covariance matrix."""
    _validate_returns(asset_returns, min_observations=2)
    validated_weights = _validate_weights(weights, asset_returns)
    covariance_matrix = asset_returns.cov().to_numpy()
    weight_values = validated_weights.to_numpy()
    return float(weight_values @ covariance_matrix @ weight_values)


def calculate_portfolio_volatility(
    weights: pd.Series, asset_returns: pd.DataFrame
) -> float:
    """Calculate portfolio volatility as the square root of portfolio variance."""
    variance = calculate_portfolio_variance(weights, asset_returns)
    return float(np.sqrt(variance))
