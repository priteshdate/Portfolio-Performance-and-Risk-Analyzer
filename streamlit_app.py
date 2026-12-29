from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.analytics.performance import calculate_cagr
from app.data.yahoo_search import search_stocks
from app.engine import PortfolioAnalysis, analyze_portfolio
from app.risk.metrics import calculate_drawdowns


st.set_page_config(page_title="Portfolio Performance & Risk Analyzer", layout="wide")

NAVY = "#07111f"
PANEL = "#0d1b2a"
TEXT = "#e8eef6"
MUTED = "#91a4b8"
GREEN = "#35d07f"
RED = "#ff6b7a"
BLUE = "#55a7ff"

st.markdown(
    f"""<style>
    .stApp {{ background: {NAVY}; color: {TEXT}; }}
    [data-testid="stHeader"] {{ background: {NAVY}; }}
    [data-testid="stSidebar"] {{ background: #091827; border-right: 1px solid #1d3043; }}
    h1, h2, h3 {{ color: {TEXT}; letter-spacing: -0.02em; }}
    .kpi {{ background: {PANEL}; border: 1px solid #1d3043; border-radius: 10px;
            padding: 16px 18px; min-height: 104px; }}
    .kpi-label {{ color: {MUTED}; font-size: .78rem; text-transform: uppercase;
                  letter-spacing: .08em; }}
    .kpi-value {{ color: {TEXT}; font-size: 1.55rem; font-weight: 650; margin-top: 9px; }}
    .positive {{ color: {GREEN}; }} .negative {{ color: {RED}; }}
    div[data-testid="stDataFrame"] {{ border: 1px solid #1d3043; }}
    </style>""",
    unsafe_allow_html=True,
)


def _pct(value: float | None) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:.2%}"


def _num(value: float | None) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:.2f}"


def _chart(fig: go.Figure) -> None:
    fig.update_layout(template="plotly_dark", paper_bgcolor=PANEL, plot_bgcolor=PANEL,
                      font_color=TEXT, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      legend={"orientation": "h", "y": 1.08})
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#1d3043")
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})


@st.cache_data(show_spinner=False)
def _run_analysis(symbols: tuple[str, ...], weights: tuple[float, ...], start: str,
                  end: str, benchmark: str | None) -> PortfolioAnalysis:
    return analyze_portfolio(list(symbols), pd.Series(weights, index=symbols), start, end, benchmark)


@st.cache_data(ttl=300, show_spinner=False)
def _search_stocks(query: str):
    return search_stocks(query)


def _metric_card(label: str, value: str, positive: bool | None = None) -> None:
    cls = ""
    if positive is not None:
        cls = "positive" if positive else "negative"
    st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div>'
                f'<div class="kpi-value {cls}">{value}</div></div>', unsafe_allow_html=True)


def _performance_chart(analysis: PortfolioAnalysis, benchmark: bool = False) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=analysis.cumulative_returns.index,
                             y=analysis.cumulative_returns * 100,
                             name="Portfolio", line={"color": BLUE, "width": 2.5}))
    if benchmark and analysis.benchmark:
        b = analysis.benchmark
        fig.add_trace(go.Scatter(x=b.cumulative_returns.index, y=b.cumulative_returns * 100,
                                 name=b.symbol, line={"color": "#d7a8ff", "width": 2}))
    fig.update_layout(yaxis_title="Cumulative return (%)")
    return fig


def main() -> None:
    if "assets" not in st.session_state:
        st.session_state.assets = []
    st.title("Portfolio Performance & Risk Analyzer")

    with st.sidebar:
        st.subheader("Portfolio configuration")
        search_query = st.text_input("Search company or ticker", key="asset_search",
                                     placeholder="Type at least 2 characters") if st.session_state.get("add_asset_open", False) else ""
        if len(search_query.strip()) >= 2:
            try:
                suggestions = _search_stocks(search_query)
            except RuntimeError as error:
                st.warning(str(error))
                suggestions = ()
            if suggestions:
                st.caption("Select a result to add it to the portfolio")
                for stock in suggestions:
                    if st.button(f"{stock.name} · {stock.ticker} · {stock.exchange}",
                                 key=f"suggest_{stock.ticker}", use_container_width=True):
                        if not any(asset["symbol"] == stock.ticker for asset in st.session_state.assets):
                            st.session_state.assets.append({"name": stock.name, "symbol": stock.ticker,
                                                             "exchange": stock.exchange, "weight": 0.0})
                        st.session_state.add_asset_open = False
                        st.rerun()
            else:
                st.caption("No matching NSE/BSE equity found.")
        remove = None
        for i, asset in enumerate(st.session_state.assets):
            cols = st.columns([2.1, 1.2, .45])
            cols[0].markdown(f"**{asset.get('name', asset['symbol'])}**  \n`{asset['symbol']}` · {asset.get('exchange', '')}")
            asset["weight"] = cols[1].number_input("Weight %", min_value=0.0, max_value=100.0,
                                                    value=float(asset["weight"]), step=1.0, key=f"weight_{i}")
            if cols[2].button("×", key=f"remove_{i}"):
                remove = i
        if remove is not None:
            st.session_state.assets.pop(remove)
            st.rerun()
        if st.button("+ Add Asset", use_container_width=True):
            st.session_state.add_asset_open = True
            st.rerun()
        if not st.session_state.assets:
            st.info("No assets added yet.\n\nAdd stocks to start building your portfolio.")
        st.divider()
        today = date.today()
        start = st.date_input("Start date", today - timedelta(days=5 * 365), max_value=today)
        end = st.date_input("End date", today, max_value=today)
        benchmark = st.text_input("Benchmark (optional)", "").strip().upper() or None
        analyze = st.button("Analyze Portfolio", type="primary", use_container_width=True)

    current_signature = (tuple(a["symbol"] for a in st.session_state.assets),
                         tuple(a["weight"] for a in st.session_state.assets), str(start), str(end), benchmark)
    if st.session_state.get("analysis_signature") != current_signature:
        st.session_state.pop("analysis", None)

    if analyze:
        symbols = [a["symbol"] for a in st.session_state.assets]
        weights = [a["weight"] for a in st.session_state.assets]
        errors = []
        if any(not symbol for symbol in symbols): errors.append("Every asset needs a symbol.")
        if len(set(symbols)) != len(symbols): errors.append("Asset symbols must be unique.")
        if any(weight <= 0 for weight in weights): errors.append("All weights must be positive.")
        if abs(sum(weights) - 100.0) > 1e-6: errors.append("Weights must sum to 100%.")
        if start >= end: errors.append("Start date must be earlier than end date.")
        if errors:
            if analyze:
                for error in errors: st.error(error)
            st.info("Configure a valid portfolio and select Analyze portfolio.")
            return
        try:
            with st.spinner("Fetching historical prices and calculating analytics…"):
                st.session_state.analysis = _run_analysis(tuple(symbols), tuple(w / 100 for w in weights),
                                                          str(start), str(end), benchmark)
                st.session_state.analysis_signature = current_signature
        except (RuntimeError, ValueError) as error:
            st.error(str(error))
            return

    if "analysis" not in st.session_state:
        return

    analysis = st.session_state.analysis
    st.caption(f"{len(analysis.prices):,} trading observations · {analysis.prices.index.min():%d %b %Y} to "
               f"{analysis.prices.index.max():%d %b %Y}")
    cards = st.columns(4)
    for col, label, value, positive in zip(cards, ["Total return", "CAGR", "Annualized volatility", "Sharpe ratio"],
                                            [_pct(analysis.total_return), _pct(analysis.cagr),
                                             _pct(analysis.annualized_volatility), _num(analysis.sharpe_ratio)],
                                            [analysis.total_return >= 0, analysis.cagr >= 0, None,
                                             analysis.sharpe_ratio >= 0]):
        with col: _metric_card(label, value, positive)
    st.subheader("Overview")
    _chart(_performance_chart(analysis))

    overview, prices_tab, performance, risk, contribution = st.tabs(
        ["Overview", "Historical prices", "Performance analysis", "Risk analysis", "Risk contribution"])
    with overview:
        st.dataframe(pd.DataFrame({"Asset": analysis.symbols, "Weight": analysis.weights.map(_pct)}),
                     hide_index=True, use_container_width=True)
    with prices_tab:
        fig = go.Figure([go.Scatter(x=analysis.prices.index, y=analysis.prices[s], name=s)
                         for s in analysis.symbols])
        _chart(fig)
        st.dataframe(analysis.prices, use_container_width=True)
        if analysis.benchmark:
            st.caption(f"Benchmark: {analysis.benchmark.symbol}")
            st.dataframe(analysis.benchmark.prices, use_container_width=True)
    with performance:
        if not analysis.benchmark:
            st.info("Select a benchmark to enable relative performance analysis.")
        else:
            b = analysis.benchmark
            _chart(_performance_chart(analysis, True))
            rows = {"Portfolio": [analysis.total_return, analysis.cagr], b.symbol: [b.total_return,
                    calculate_cagr(b.returns)]}
            st.dataframe(pd.DataFrame(rows, index=["Total return", "CAGR"]).map(_pct), use_container_width=True)
            c1, c2 = st.columns(2)
            c1.metric("Beta", _num(b.beta))
            c2.metric("Excess return", _pct(b.excess_returns.sum()), delta_color="normal")
    with risk:
        cols = st.columns(6)
        for col, label, value in zip(cols, ["Volatility", "Sharpe", "Sortino", "Max drawdown", "Historical VaR", "Historical CVaR"],
                                     [_pct(analysis.annualized_volatility), _num(analysis.sharpe_ratio), _num(analysis.sortino_ratio),
                                      _pct(analysis.max_drawdown), _pct(analysis.historical_var), _pct(analysis.historical_cvar)]):
            with col: _metric_card(label, value)
        dd = calculate_drawdowns(analysis.portfolio_returns)
        fig = go.Figure(go.Scatter(x=dd.index, y=dd * 100, fill="tozeroy", line={"color": RED}))
        fig.update_layout(yaxis_title="Drawdown (%)")
        _chart(fig)
        st.caption(f"Longest drawdown duration: {analysis.max_drawdown_duration} trading observations")
    with contribution:
        contribution_data = pd.DataFrame({"Asset": analysis.symbols, "Weight": analysis.weights,
            "Marginal contribution": analysis.marginal_risk_contribution,
            "Component contribution": analysis.component_risk_contribution,
            "Risk contribution": analysis.percentage_risk_contribution}).set_index("Asset")
        fig = go.Figure(go.Bar(x=contribution_data.index, y=contribution_data["Risk contribution"],
                               marker_color=BLUE))
        fig.update_layout(yaxis_title="Contribution (%)")
        _chart(fig)
        st.dataframe(contribution_data.style.format("{:.2%}", subset=["Weight", "Risk contribution"]),
                     use_container_width=True)


if __name__ == "__main__":
    main()
