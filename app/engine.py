"""Orchestration layer for end-to-end portfolio performance and risk analysis."""

from dataclasses import dataclass

import pandas as pd

from app.analytics.performance import (
    calculate_beta,
    calculate_cagr,
    calculate_cumulative_returns,
    calculate_excess_returns,
    calculate_total_return,
)
from app.analytics.returns import annualize_volatility, calculate_returns
from app.data.providers.base import MarketDataProvider
from app.data.providers.yahoo import YahooFinanceProvider
from app.data.validation import PriceDataValidator
from app.portfolio.metrics import (
    calculate_portfolio_returns,
    calculate_portfolio_volatility,
)
from app.risk.contribution import (
    calculate_component_risk_contribution,
    calculate_marginal_risk_contribution,
    calculate_percentage_risk_contribution,
)
from app.risk.metrics import (
    calculate_historical_cvar,
    calculate_historical_var,
    calculate_max_drawdown,
    calculate_max_drawdown_duration,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
)


@dataclass(frozen=True)
class BenchmarkAnalysis:
    """Benchmark metrics and the exact observations shared with the portfolio."""

    symbol: str
    prices: pd.DataFrame
    returns: pd.Series
    cumulative_returns: pd.Series
    total_return: float
    excess_returns: pd.Series
    beta: float
    aligned_portfolio_returns: pd.Series
    aligned_benchmark_returns: pd.Series


@dataclass(frozen=True)
class PortfolioAnalysis:
    """Complete, auditable output of one portfolio analysis request."""

    symbols: tuple[str, ...]
    weights: pd.Series
    prices: pd.DataFrame
    asset_returns: pd.DataFrame
    portfolio_returns: pd.Series
    cumulative_returns: pd.Series
    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_duration: int
    historical_var: float
    historical_cvar: float
    marginal_risk_contribution: pd.Series
    component_risk_contribution: pd.Series
    percentage_risk_contribution: pd.Series
    benchmark: BenchmarkAnalysis | None = None


def _validate_symbols(symbols: list[str]) -> list[str]:
    """Validate the ordered portfolio asset-symbol request."""
    if not isinstance(symbols, list) or not symbols:
        raise ValueError("Symbols must be a non-empty list of asset symbols.")
    if any(not isinstance(symbol, str) or not symbol.strip() for symbol in symbols):
        raise ValueError("Each symbol must be a non-empty string.")
    if len(set(symbols)) != len(symbols):
        raise ValueError("Portfolio symbols must be unique.")
    return symbols.copy()


def _validate_date_range(start: object, end: object) -> tuple[str, str]:
    """Validate a finite, strictly increasing requested calendar-date range."""
    try:
        start_date = pd.Timestamp(start)
        end_date = pd.Timestamp(end)
    except (TypeError, ValueError) as error:
        raise ValueError("Start and end must be valid dates.") from error
    if pd.isna(start_date) or pd.isna(end_date) or start_date >= end_date:
        raise ValueError("Start date must be earlier than end date.")
    return start_date.isoformat(), end_date.isoformat()


def _validate_request_weights(weights: pd.Series, symbols: list[str]) -> pd.Series:
    """Validate portfolio weights using the established portfolio-metrics contract."""
    placeholder_returns = pd.DataFrame([[0.0] * len(symbols)], columns=symbols)
    # This invokes the canonical index, numeric, finite, long-only and sum checks.
    calculate_portfolio_returns(weights, placeholder_returns)
    return weights.astype(float).copy()


def _fetch_and_validate_prices(
    provider: MarketDataProvider,
    symbols: list[str],
    start: str,
    end: str,
    *,
    label: str,
) -> pd.DataFrame:
    """Retrieve prices and enforce the provider's requested-symbol contract."""
    try:
        prices = provider.fetch_prices(symbols, start, end)
    except Exception as error:
        raise RuntimeError(f"Failed to fetch {label} prices: {error}") from error
    if not isinstance(prices, pd.DataFrame):
        raise ValueError(f"{label.capitalize()} provider must return a pandas DataFrame.")
    if list(prices.columns) != symbols:
        raise ValueError(f"{label.capitalize()} price columns must exactly match requested symbols.")
    return PriceDataValidator.validate(prices)


def analyze_portfolio(
    symbols: list[str],
    weights: pd.Series,
    start: str,
    end: str,
    benchmark_symbol: str | None = None,
    provider: MarketDataProvider | None = None,
) -> PortfolioAnalysis:
    """Fetch market data and calculate portfolio performance and risk metrics.

    The provider is injectable for deterministic execution. A benchmark is fetched
    independently and is never included in portfolio prices, returns, or weights.
    """
    portfolio_symbols = _validate_symbols(symbols)
    start_date, end_date = _validate_date_range(start, end)
    validated_weights = _validate_request_weights(weights, portfolio_symbols)

    if benchmark_symbol is not None and (
        not isinstance(benchmark_symbol, str) or not benchmark_symbol.strip()
    ):
        raise ValueError("Benchmark symbol must be a non-empty string when provided.")
    market_data_provider = provider if provider is not None else YahooFinanceProvider()
    if not isinstance(market_data_provider, MarketDataProvider):
        raise ValueError("Provider must be a MarketDataProvider instance.")

    prices = _fetch_and_validate_prices(
        market_data_provider, portfolio_symbols, start_date, end_date, label="portfolio"
    )
    asset_returns = calculate_returns(prices)
    portfolio_returns = calculate_portfolio_returns(validated_weights, asset_returns)
    daily_volatility = calculate_portfolio_volatility(validated_weights, asset_returns)

    benchmark_analysis = None
    if benchmark_symbol is not None:
        benchmark_prices = _fetch_and_validate_prices(
            market_data_provider, [benchmark_symbol], start_date, end_date, label="benchmark"
        )
        benchmark_returns = calculate_returns(benchmark_prices).iloc[:, 0]
        aligned = pd.concat(
            [portfolio_returns.rename("portfolio"), benchmark_returns.rename("benchmark")],
            axis=1,
            join="inner",
        )
        if aligned.empty:
            raise ValueError("Portfolio and benchmark returns have no overlapping dates.")
        benchmark_analysis = BenchmarkAnalysis(
            symbol=benchmark_symbol,
            prices=benchmark_prices,
            returns=benchmark_returns,
            cumulative_returns=calculate_cumulative_returns(benchmark_returns),
            total_return=calculate_total_return(benchmark_returns),
            excess_returns=calculate_excess_returns(portfolio_returns, benchmark_returns),
            beta=calculate_beta(portfolio_returns, benchmark_returns),
            aligned_portfolio_returns=aligned["portfolio"],
            aligned_benchmark_returns=aligned["benchmark"],
        )

    return PortfolioAnalysis(
        symbols=tuple(portfolio_symbols),
        weights=validated_weights,
        prices=prices,
        asset_returns=asset_returns,
        portfolio_returns=portfolio_returns,
        cumulative_returns=calculate_cumulative_returns(portfolio_returns),
        total_return=calculate_total_return(portfolio_returns),
        cagr=calculate_cagr(portfolio_returns),
        annualized_volatility=float(
            annualize_volatility(pd.Series([daily_volatility])).iloc[0]
        ),
        sharpe_ratio=calculate_sharpe_ratio(portfolio_returns),
        sortino_ratio=calculate_sortino_ratio(portfolio_returns),
        max_drawdown=calculate_max_drawdown(portfolio_returns),
        max_drawdown_duration=calculate_max_drawdown_duration(portfolio_returns),
        historical_var=calculate_historical_var(portfolio_returns),
        historical_cvar=calculate_historical_cvar(portfolio_returns),
        marginal_risk_contribution=calculate_marginal_risk_contribution(
            validated_weights, asset_returns
        ),
        component_risk_contribution=calculate_component_risk_contribution(
            validated_weights, asset_returns
        ),
        percentage_risk_contribution=calculate_percentage_risk_contribution(
            validated_weights, asset_returns
        ),
        benchmark=benchmark_analysis,
    )
