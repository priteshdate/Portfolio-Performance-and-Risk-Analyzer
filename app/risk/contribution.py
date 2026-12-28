import numpy as np
import pandas as pd

from app.portfolio.metrics import calculate_portfolio_volatility


def _calculate_risk_components(
    weights: pd.Series,
    asset_returns: pd.DataFrame,
) -> tuple[pd.Series, float, pd.Series]:
    """Calculate validated weights, portfolio volatility and marginal contributions."""

    portfolio_volatility = calculate_portfolio_volatility(
        weights, asset_returns
    )

    if portfolio_volatility == 0.0:
        raise ValueError(
            "Risk contributions are undefined for zero portfolio volatility."
        )

    numeric_weights = weights.astype(float)

    covariance_matrix = asset_returns.cov()

    if not np.isfinite(covariance_matrix.to_numpy()).all():
        raise ValueError("Covariance matrix contains non-finite values.")

    marginal_contributions = (
        covariance_matrix.dot(numeric_weights) / portfolio_volatility
    )

    if not np.isfinite(marginal_contributions.to_numpy()).all():
        raise ValueError("Marginal risk contributions are non-finite.")

    return (
        numeric_weights,
        portfolio_volatility,
        marginal_contributions,
    )


def calculate_marginal_risk_contribution(
    weights: pd.Series,
    asset_returns: pd.DataFrame,
) -> pd.Series:
    """Calculate each asset's marginal contribution to portfolio volatility.

    MRC_i = (Sigma @ w)_i / portfolio_volatility
    """
    _, _, marginal_contributions = _calculate_risk_components(
        weights, asset_returns
    )

    return marginal_contributions


def calculate_component_risk_contribution(
    weights: pd.Series,
    asset_returns: pd.DataFrame,
) -> pd.Series:
    """Calculate each asset's absolute contribution to portfolio volatility.

    CRC_i = w_i * MRC_i
    """
    numeric_weights, _, marginal_contributions = (
        _calculate_risk_components(weights, asset_returns)
    )

    return numeric_weights * marginal_contributions


def calculate_percentage_risk_contribution(
    weights: pd.Series,
    asset_returns: pd.DataFrame,
) -> pd.Series:
    """Calculate each asset's percentage contribution to portfolio volatility.

    PCR_i = (CRC_i / portfolio_volatility) * 100
    """
    (
        numeric_weights,
        portfolio_volatility,
        marginal_contributions,
    ) = _calculate_risk_components(weights, asset_returns)

    component_contributions = (
        numeric_weights * marginal_contributions
    )

    return (
        component_contributions / portfolio_volatility * 100.0
    )
