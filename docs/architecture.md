
# System Architecture

## Overview

The Portfolio Performance & Risk Analyzer is a modular Python application for
historical portfolio performance and risk analysis.

It separates market-data retrieval, validation, portfolio calculations,
performance analytics, risk analytics, and presentation.

## Core Modules

- data: Market data ingestion, normalization and validation.
- portfolio: Portfolio return and volatility calculations.
- analytics: Asset returns and performance measurement.
- risk: Portfolio risk measurement and risk contribution.
- engine: Integration of retrieval, validation, analytics, and risk outputs.
- Streamlit UI: Interactive visualization of engine results (to be added).

## Design Principles

1. Separate financial calculations from the user interface.
2. Make calculations independently testable.
3. Record data sources and assumptions.
4. Preserve labels and dates through calculations.
5. Make results reproducible and independently testable.
