import numpy as np
import pandas as pd
import pytest

from app.risk.contribution import (
    calculate_component_risk_contribution,
    calculate_marginal_risk_contribution,
    calculate_percentage_risk_contribution,
)


@pytest.fixture
def asset_returns():
    return pd.DataFrame(
        {
            "ASSET_A": [0.01, 0.02, -0.01, 0.03, 0.00],
            "ASSET_B": [0.03, -0.02, 0.04, 0.01, -0.01],
        }
    )


@pytest.fixture
def weights():
    return pd.Series({"ASSET_A": 0.6, "ASSET_B": 0.4})


def test_marginal_risk_contributions_match_manual_covariance_calculation(asset_returns, weights):
    covariance = asset_returns.cov()
    weight_values = weights.to_numpy()
    portfolio_volatility = np.sqrt(weight_values @ covariance.to_numpy() @ weight_values)
    expected = covariance.dot(weights) / portfolio_volatility

    result = calculate_marginal_risk_contribution(weights, asset_returns)

    pd.testing.assert_series_equal(result, expected, check_names=False)


def test_component_and_percentage_contributions_match_formulas(asset_returns, weights):
    covariance = asset_returns.cov()
    portfolio_volatility = np.sqrt(weights.to_numpy() @ covariance.to_numpy() @ weights.to_numpy())
    expected_marginal = covariance.dot(weights) / portfolio_volatility
    expected_component = weights * expected_marginal
    expected_percentage = expected_component / portfolio_volatility * 100.0

    component = calculate_component_risk_contribution(weights, asset_returns)
    percentage = calculate_percentage_risk_contribution(weights, asset_returns)

    pd.testing.assert_series_equal(component, expected_component, check_names=False)
    pd.testing.assert_series_equal(percentage, expected_percentage, check_names=False)
    assert component.sum() == pytest.approx(portfolio_volatility)
    assert percentage.sum() == pytest.approx(100.0)


def test_highly_volatile_asset_can_contribute_disproportionately_to_risk():
    returns = pd.DataFrame(
        {
            "LOW_VOL": [0.01, 0.011, 0.009, 0.010, 0.012],
            "HIGH_VOL": [0.12, -0.10, 0.08, -0.11, 0.09],
        }
    )
    weights = pd.Series({"LOW_VOL": 0.5, "HIGH_VOL": 0.5})

    contributions = calculate_percentage_risk_contribution(weights, returns)

    assert contributions["HIGH_VOL"] > 50.0


def test_equal_weight_portfolio_contributions_are_calculated_correctly(asset_returns):
    equal_weights = pd.Series({"ASSET_A": 0.5, "ASSET_B": 0.5})

    component = calculate_component_risk_contribution(equal_weights, asset_returns)
    percentage = calculate_percentage_risk_contribution(equal_weights, asset_returns)

    assert list(component.index) == ["ASSET_A", "ASSET_B"]
    assert component.sum() > 0.0
    assert percentage.sum() == pytest.approx(100.0)


@pytest.mark.parametrize(
    "invalid_weights",
    [
        pd.Series(dtype=float),
        pd.Series({"ASSET_A": 0.7, "ASSET_B": 0.4}),
        pd.Series({"ASSET_A": 1.1, "ASSET_B": -0.1}),
        pd.Series({"ASSET_A": np.nan, "ASSET_B": 1.0}),
        pd.Series({"ASSET_A": 0.5, "OTHER": 0.5}),
    ],
)
def test_rejects_invalid_weights_and_mismatched_assets(asset_returns, invalid_weights):
    with pytest.raises(ValueError):
        calculate_marginal_risk_contribution(invalid_weights, asset_returns)


@pytest.mark.parametrize(
    "invalid_returns",
    [
        pd.DataFrame({"ASSET_A": [0.01], "ASSET_B": [0.02]}),
        pd.DataFrame({"ASSET_A": [0.01, np.nan], "ASSET_B": [0.02, 0.03]}),
        pd.DataFrame({"ASSET_A": [0.01, np.inf], "ASSET_B": [0.02, 0.03]}),
        pd.DataFrame({"ASSET_A": [0.01, "invalid"], "ASSET_B": [0.02, 0.03]}),
    ],
)
def test_rejects_invalid_return_observations(weights, invalid_returns):
    with pytest.raises(ValueError):
        calculate_component_risk_contribution(weights, invalid_returns)


def test_rejects_zero_portfolio_volatility():
    returns = pd.DataFrame({"ASSET_A": [0.01, 0.01], "ASSET_B": [0.02, 0.02]})
    weights = pd.Series({"ASSET_A": 0.5, "ASSET_B": 0.5})

    with pytest.raises(ValueError, match="zero portfolio volatility"):
        calculate_percentage_risk_contribution(weights, returns)


def test_does_not_mutate_input_data(asset_returns, weights):
    original_returns = asset_returns.copy(deep=True)
    original_weights = weights.copy(deep=True)

    calculate_marginal_risk_contribution(weights, asset_returns)
    calculate_component_risk_contribution(weights, asset_returns)
    calculate_percentage_risk_contribution(weights, asset_returns)

    pd.testing.assert_frame_equal(asset_returns, original_returns)
    pd.testing.assert_series_equal(weights, original_weights)
