"""Yahoo Finance instrument discovery, separate from portfolio analytics."""

from dataclasses import dataclass
import logging

import yfinance as yf

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StockSearchResult:
    name: str
    ticker: str
    exchange: str


def _exchange(quote: dict) -> str | None:
    exchange = str(quote.get("exchange", "")).upper()
    symbol = str(quote.get("symbol", "")).upper()
    if exchange in {"NSI", "NSE"} or symbol.endswith(".NS"):
        return "NSE"
    if exchange in {"BSE", "BOM"} or symbol.endswith(".BO"):
        return "BSE"
    return None


def _normalize_quote(quote: dict) -> StockSearchResult | None:
    quote_type = str(quote.get("quoteType", "")).upper()
    ticker = str(quote.get("symbol", "")).strip().upper()
    name = str(quote.get("longname") or quote.get("shortname") or "").strip()
    exchange = _exchange(quote)
    if quote_type not in {"EQUITY", "COMMON STOCK"} or not ticker or not name or exchange is None:
        return None
    return StockSearchResult(name=name, ticker=ticker, exchange=exchange)


def search_stocks(query: str, limit: int = 10) -> tuple[StockSearchResult, ...]:
    """Search Yahoo for Indian equities by company name or ticker."""
    normalized = query.strip()
    if len(normalized) < 2 or limit <= 0:
        return ()
    try:
        quotes = yf.Search(normalized, timeout=8).quotes
    except Exception as error:
        logger.exception("Yahoo instrument search failed for query %r", normalized)
        raise RuntimeError(f"Stock search failed for '{normalized}': {error}") from error
    # Yahoo commonly returns NSE listings before their BSE counterparts. Build
    # exchange buckets first so the result limit does not hide all BSE matches.
    exchange_results = {"NSE": [], "BSE": []}
    seen = set()
    for quote in quotes or ():
        result = _normalize_quote(quote)
        if result is not None and result.ticker not in seen:
            exchange_results[result.exchange].append(result)
            seen.add(result.ticker)

    results = []
    while len(results) < limit and any(exchange_results.values()):
        for exchange in ("NSE", "BSE"):
            if exchange_results[exchange] and len(results) < limit:
                results.append(exchange_results[exchange].pop(0))
    return tuple(results)
