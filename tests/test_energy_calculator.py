"""Unit tests for WattShift AI electricity calculations and simulations."""

import pandas as pd
import pytest

from energy_calculator import (
    calculate_daily_kwh,
    calculate_monthly_cost,
    calculate_monthly_kwh,
    calculate_percentage_change,
    find_missing_fields,
    get_sample_appliances,
    parse_dataframe_to_appliances,
    simulate_what_if,
    summarize_consumption,
    validate_rate,
)
from models import Appliance, ExtractedAppliance


class TestBasicCalculations:
    """Tests for daily kWh, monthly kWh, and monthly cost formulas."""

    def test_daily_kwh_two_fans(self):
        # 2 fans * 75W * 12h / 1000 = 1.8 kWh/day
        assert calculate_daily_kwh(wattage=75, quantity=2, hours_per_day=12) == pytest.approx(1.8)

    def test_daily_kwh_single_tv(self):
        # 1 TV * 150W * 5h / 1000 = 0.75 kWh/day
        assert calculate_daily_kwh(wattage=150, quantity=1, hours_per_day=5) == pytest.approx(0.75)

    def test_daily_kwh_zero_usage(self):
        assert calculate_daily_kwh(wattage=100, quantity=2, hours_per_day=0) == 0.0
        assert calculate_daily_kwh(wattage=0, quantity=1, hours_per_day=5) == 0.0

    def test_monthly_kwh_30_day_assumption(self):
        assert calculate_monthly_kwh(1.8) == pytest.approx(54.0)
        assert calculate_monthly_kwh(0.0) == 0.0

    def test_monthly_cost_flat_rate(self):
        # 54 kWh * 8.0 = 432.0
        assert calculate_monthly_cost(54.0, 8.0) == pytest.approx(432.0)
        assert calculate_monthly_cost(54.0, 0.0) == 0.0


class TestValidationErrors:
    """Tests ensuring invalid values raise clear errors."""

    def test_negative_wattage_rejected(self):
        with pytest.raises(ValueError, match="negative"):
            calculate_daily_kwh(wattage=-50, quantity=1, hours_per_day=5)

    @pytest.mark.parametrize("qty", [0, -1, -5])
    def test_zero_or_negative_quantity_rejected(self, qty):
        with pytest.raises(ValueError, match="at least 1"):
            calculate_daily_kwh(wattage=75, quantity=qty, hours_per_day=5)

    @pytest.mark.parametrize("hours", [-0.5, 24.5, 30])
    def test_hours_out_of_range_rejected(self, hours):
        with pytest.raises(ValueError, match="0 and 24"):
            calculate_daily_kwh(wattage=75, quantity=1, hours_per_day=hours)

    def test_negative_rate_rejected(self):
        with pytest.raises(ValueError, match="negative"):
            validate_rate(-2.5)
        with pytest.raises(ValueError, match="negative"):
            calculate_monthly_cost(10.0, -5.0)

    def test_negative_daily_or_monthly_kwh_rejected(self):
        with pytest.raises(ValueError):
            calculate_monthly_kwh(-1.0)
        with pytest.raises(ValueError):
            calculate_monthly_cost(-5.0, 8.0)

    def test_parse_dataframe_reports_missing_and_invalid_rows(self):
        df = pd.DataFrame(
            [
                {"name": "Fan", "wattage": 75.0, "quantity": 2, "hours_per_day": 12.0},
                {"name": "AC", "wattage": None, "quantity": 1, "hours_per_day": 8.0},
                {"name": "Heater", "wattage": -100.0, "quantity": 1, "hours_per_day": 2.0},
                {"name": "Lamp", "wattage": 15.0, "quantity": 0, "hours_per_day": 4.0},
                {"name": "TV", "wattage": 120.0, "quantity": 1, "hours_per_day": 25.0},
                {"name": "", "wattage": None, "quantity": None, "hours_per_day": None},
            ]
        )
        appliances, errors = parse_dataframe_to_appliances(df)
        assert len(appliances) == 1
        assert appliances[0].name == "Fan"
        assert len(errors) == 4  # AC missing wattage, Heater neg wattage, Lamp 0 qty, TV >24h
        # Ensure Pydantic ValidationError returns a short message, not a raw traceback.
        assert all("validation error for Appliance" not in err for err in errors)

    def test_find_missing_fields(self):
        extracted = [
            ExtractedAppliance(name="Ceiling Fan", wattage=None, quantity=2, hours_per_day=10.0),
            ExtractedAppliance(name="Heater", wattage=1500.0, quantity=None, hours_per_day=None),
        ]
        messages = find_missing_fields(extracted)
        assert len(messages) == 2
        assert "wattage" in messages[0]
        assert "quantity" in messages[1]
        assert "daily usage hours" in messages[1]


class TestSummaryAndSimulation:
    """Tests for consumption summary and what-if savings simulation."""

    def test_summary_finds_highest_consuming_appliance(self):
        items = [
            Appliance(name="Ceiling Fan", wattage=75, quantity=2, hours_per_day=12),  # 54 kWh/mo
            Appliance(name="Television", wattage=150, quantity=1, hours_per_day=5),   # 22.5 kWh/mo
        ]
        summary = summarize_consumption(items, rate_per_kwh=10.0)
        assert summary["total_daily_kwh"] == pytest.approx(2.55)
        assert summary["total_monthly_kwh"] == pytest.approx(76.5)
        assert summary["estimated_monthly_cost"] == pytest.approx(765.0)
        assert summary["highest_consuming_appliance"] == "Ceiling Fan"

    def test_summary_empty_and_zero_usage(self):
        empty = summarize_consumption([], rate_per_kwh=8.0)
        assert empty["total_monthly_kwh"] == 0.0
        assert empty["highest_consuming_appliance"] == "None"

        zero_items = [Appliance(name="Standby Fan", wattage=75, quantity=1, hours_per_day=0)]
        zero_summary = summarize_consumption(zero_items, rate_per_kwh=8.0)
        assert zero_summary["total_monthly_kwh"] == 0.0
        assert zero_summary["highest_consuming_appliance"] == "None (0 kWh usage)"

    def test_what_if_savings_matches_prompt_example(self):
        # Two 75W fans: 12h/day -> 9h/day saves 13.5 kWh/month
        items = [Appliance(name="Ceiling Fan", wattage=75, quantity=2, hours_per_day=12)]
        result = simulate_what_if(items, proposed_hours=[9.0], rate_per_kwh=8.0)
        assert result["original_monthly_kwh"] == pytest.approx(54.0)
        assert result["new_monthly_kwh"] == pytest.approx(40.5)
        assert result["monthly_kwh_savings"] == pytest.approx(13.5)
        assert result["monthly_cost_savings"] == pytest.approx(108.0)
        assert result["percentage_change"] == pytest.approx(-25.0)
        assert result["status"] == "savings"

    def test_what_if_increased_usage(self):
        items = [Appliance(name="Ceiling Fan", wattage=75, quantity=2, hours_per_day=10)]
        result = simulate_what_if(items, proposed_hours=[15.0], rate_per_kwh=8.0)
        assert result["status"] == "increase"
        assert result["monthly_kwh_savings"] < 0
        assert result["monthly_cost_savings"] < 0
        assert result["percentage_change"] == pytest.approx(50.0)

    def test_what_if_unchanged_usage(self):
        items = [Appliance(name="TV", wattage=150, quantity=1, hours_per_day=5)]
        result = simulate_what_if(items, proposed_hours=[5.0], rate_per_kwh=8.0)
        assert result["status"] == "unchanged"
        assert result["monthly_kwh_savings"] == 0.0
        assert result["percentage_change"] == 0.0

    def test_percentage_change_division_by_zero_safe(self):
        assert calculate_percentage_change(0.0, 10.0) is None
        items = [Appliance(name="Fan", wattage=75, quantity=1, hours_per_day=0)]
        result = simulate_what_if(items, proposed_hours=[4.0], rate_per_kwh=8.0)
        assert result["percentage_change"] is None
        assert result["status"] == "increase"

    def test_what_if_mismatched_or_invalid_hours(self):
        items = [Appliance(name="Fan", wattage=75, quantity=1, hours_per_day=8)]
        with pytest.raises(ValueError, match="match"):
            simulate_what_if(items, proposed_hours=[4.0, 5.0], rate_per_kwh=8.0)
        with pytest.raises(ValueError, match="0 and 24"):
            simulate_what_if(items, proposed_hours=[26.0], rate_per_kwh=8.0)

    def test_sample_appliances_are_valid(self):
        df = pd.DataFrame(get_sample_appliances())
        appliances, errors = parse_dataframe_to_appliances(df)
        assert errors == []
        assert len(appliances) == 4
