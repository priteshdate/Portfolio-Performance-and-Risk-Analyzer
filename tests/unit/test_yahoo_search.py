import pytest

from app.data.yahoo_search import search_stocks


def _search_result(monkeypatch, quotes):
    class Search:
        def __init__(self, query, timeout):
            assert query == "reliance"
            assert timeout == 8
            self.quotes = quotes

    monkeypatch.setattr("app.data.yahoo_search.yf.Search", Search)


def test_search_filters_indian_equities_and_keeps_both_listings(monkeypatch):
    _search_result(monkeypatch, [
        {"quoteType": "EQUITY", "symbol": "RELIANCE.NS", "longname": "Reliance Industries", "exchange": "NSI"},
        {"quoteType": "EQUITY", "symbol": "RELIANCE.BO", "longname": "Reliance Industries", "exchange": "BSE"},
        {"quoteType": "INDEX", "symbol": "^NSEI", "shortname": "NIFTY 50", "exchange": "NSI"},
        {"quoteType": "OPTION", "symbol": "RELIANCE.NS2601C", "shortname": "option", "exchange": "NSI"},
    ])
    results = search_stocks("reliance")
    assert [result.ticker for result in results] == ["RELIANCE.NS", "RELIANCE.BO"]
    assert [result.exchange for result in results] == ["NSE", "BSE"]


def test_search_requires_two_characters(monkeypatch):
    monkeypatch.setattr("app.data.yahoo_search.yf.Search", lambda *_args, **_kwargs: pytest.fail())
    assert search_stocks("r") == ()


def test_search_empty_results(monkeypatch):
    _search_result(monkeypatch, [])
    assert search_stocks("reliance") == ()


def test_search_failure_is_distinct(monkeypatch):
    def fail(*_args, **_kwargs):
        raise OSError("offline")

    monkeypatch.setattr("app.data.yahoo_search.yf.Search", fail)
    with pytest.raises(RuntimeError, match="Stock search failed"):
        search_stocks("reliance")
