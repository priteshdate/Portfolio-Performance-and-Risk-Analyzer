import numbers

import numpy as np
import pandas as pd


def _validate_returns(returns: pd.Series) -> pd.Series:
    """Validate a non-empty Series of finite simple returns without mutating it."""
    if not isinstance(returns, pd.Series):
        raise ValueError("Returns must be a pandas Series.")

    if returns.empty:
        raise ValueError("Returns cannot be empty.")

    try:
        values = returns.to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Returns must contain numeric values.") from error

    if not np.isfinite(values).all():
        raise ValueError("Returns must not contain missing or infinite values.")

    if (values < -1.0).any():
        raise ValueError("Simple returns cannot be below -100%.")

    return returns.astype(float)


def _validate_risk_free_rate(risk_free_rate: float) -> float:
    """Validate an annual decimal risk-free rate."""
    if isinstance(risk_free_rate, bool) or not isinstance(
        risk_free_rate, numbers.Real
    ):
        raise ValueError("Risk-free rate must be a finite numeric value.")

    rate = float(risk_free_rate)

    if not np.isfinite(rate) or rate <= -1.0:
        raise ValueError(
            "Risk-free rate must be finite and greater than -100%."
        )

    return rate


def _validate_trading_days(trading_days: int) -> int:
    """Validate the number of periods used for annualization."""
    if isinstance(trading_days, bool) or not isinstance(
        trading_days, numbers.Integral
    ):
        raise ValueError("Trading days must be a positive integer.")

    if trading_days <= 0:
        raise ValueError("Trading days must be a positive integer.")

    return int(trading_days)


def _daily_risk_free_rate(
    risk_free_rate: float, trading_days: int
) -> float:
    """Convert an annual rate to its geometrically equivalent daily rate."""
    annual_rate = _validate_risk_free_rate(risk_free_rate)
    periods = _validate_trading_days(trading_days)

    return float((1.0 + annual_rate) ** (1.0 / periods) - 1.0)


def _validate_confidence_level(confidence_level: float) -> float:
    """Validate a strictly interior confidence level."""
    if isinstance(confidence_level, bool) or not isinstance(
        confidence_level, numbers.Real
    ):
        raise ValueError(
            "Confidence level must be a finite numeric value between 0 and 1."
        )

    confidence = float(confidence_level)

    if not np.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("Confidence level must be strictly between 0 and 1.")

    return confidence


def calculate_sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    trading_days: int = 250,
) -> float:
    """Calculate annualized Sharpe ratio using sample volatility."""
    validated_returns = _validate_returns(returns)

    if len(validated_returns) < 2:
        raise ValueError(
            "At least two return observations are required for the Sharpe ratio."
        )

    periods = _validate_trading_days(trading_days)
    daily_rate = _daily_risk_free_rate(risk_free_rate, periods)

    excess_returns = validated_returns - daily_rate
    volatility = float(excess_returns.std(ddof=1))

    if volatility == 0.0:
        raise ValueError("Sharpe ratio is undefined for zero volatility.")

    return float(
        excess_returns.mean() / volatility * np.sqrt(periods)
    )


def calculate_sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    trading_days: int = 250,
) -> float:
    """Calculate annualized Sortino ratio using all observations in downside deviation."""
    validated_returns = _validate_returns(returns)

    periods = _validate_trading_days(trading_days)
    daily_rate = _daily_risk_free_rate(risk_free_rate, periods)

    excess_returns = validated_returns - daily_rate

    negative_excess_returns = np.minimum(
        excess_returns.to_numpy(), 0.0
    )

    downside_deviation = float(
        np.sqrt(np.mean(negative_excess_returns ** 2))
    )

    if downside_deviation == 0.0:
        raise ValueError(
            "Sortino ratio is undefined for zero downside deviation."
        )

    return float(
        excess_returns.mean() / downside_deviation * np.sqrt(periods)
    )


def calculate_drawdowns(returns: pd.Series) -> pd.Series:
    """Return drawdowns from the highest wealth reached, including initial wealth of 1."""
    validated_returns = _validate_returns(returns)

    wealth = (1.0 + validated_returns).cumprod()

    if not np.isfinite(wealth.to_numpy()).all():
        raise ValueError(
            "Compounded portfolio wealth overflowed or became non-finite."
        )

    running_peak = wealth.cummax().clip(lower=1.0)
    drawdowns = wealth / running_peak - 1.0

    if not np.isfinite(drawdowns.to_numpy()).all():
        raise ValueError("Drawdown calculation produced non-finite values.")

    return drawdowns


def calculate_max_drawdown(returns: pd.Series) -> float:
    """Return the most negative drawdown in the return history."""
    return float(calculate_drawdowns(returns).min())


def calculate_max_drawdown_duration(returns: pd.Series) -> int:
    """Return the longest consecutive count of observations below the running peak.

    Each observation with a negative drawdown increments the duration.
    An observation at a previous or new peak resets the duration to zero.
    """
    drawdowns = calculate_drawdowns(returns)

    longest_duration = 0
    current_duration = 0

    for drawdown in drawdowns:
        if drawdown < 0.0:
            current_duration += 1
            longest_duration = max(
                longest_duration, current_duration
            )
        else:
            current_duration = 0

    return longest_duration


def calculate_historical_var(
    returns: pd.Series,
    confidence_level: float = 0.95,
) -> float:
    """Return historical VaR as the negative lower-tail return quantile."""
    validated_returns = _validate_returns(returns)
    confidence = _validate_confidence_level(confidence_level)

    threshold = float(
        validated_returns.quantile(
            1.0 - confidence,
            interpolation="linear",
        )
    )

    return -threshold


def calculate_historical_cvar(
    returns: pd.Series,
    confidence_level: float = 0.95,
) -> float:
    """Return historical CVaR as the negative mean of returns at or below VaR.

    Uses a linearly interpolated empirical quantile. All observations
    equal to or below the threshold are included in the tail average.
    """
    validated_returns = _validate_returns(returns)
    confidence = _validate_confidence_level(confidence_level)

    threshold = float(
        validated_returns.quantile(
            1.0 - confidence,
            interpolation="linear",
        )
    )

    tail_returns = validated_returns[
        validated_returns <= threshold
    ]

    return -float(tail_returns.mean())
