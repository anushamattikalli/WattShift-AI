"""Pure Python electricity consumption calculator and what-if simulator.

All math happens here — never inside the LLM — so every number shown in the
app is accurate, transparent, and easy to unit test.

Assumptions:
- 1 month = 30 days (fixed).
- Flat electricity rate (cost per kWh does not change by slab/time-of-day).
"""

from typing import Dict, List, Optional, Tuple

import pandas as pd
from pydantic import ValidationError

from models import Appliance, ExtractedAppliance

DAYS_PER_MONTH = 30


def validate_rate(rate_per_kwh: float) -> float:
    """Validate that the electricity rate is zero or positive."""
    if rate_per_kwh is None:
        raise ValueError("Electricity rate is required.")
    if rate_per_kwh < 0:
        raise ValueError("Electricity rate cannot be negative.")
    return float(rate_per_kwh)


def calculate_daily_kwh(wattage: float, quantity: int, hours_per_day: float) -> float:
    """Calculate daily electricity usage in kWh for one appliance entry.

    Formula: (Wattage * Quantity * Hours per day) / 1000
    """
    if wattage < 0:
        raise ValueError("Wattage cannot be negative.")
    if quantity <= 0:
        raise ValueError("Quantity must be at least 1.")
    if hours_per_day < 0 or hours_per_day > 24:
        raise ValueError("Daily usage hours must be between 0 and 24.")

    return round((wattage * quantity * hours_per_day) / 1000.0, 4)


def calculate_monthly_kwh(daily_kwh: float, days: int = DAYS_PER_MONTH) -> float:
    """Convert daily kWh into monthly kWh using a 30-day assumption."""
    if daily_kwh < 0:
        raise ValueError("Daily kWh cannot be negative.")
    if days <= 0:
        raise ValueError("Number of days must be positive.")

    return round(daily_kwh * days, 4)


def calculate_monthly_cost(monthly_kwh: float, rate_per_kwh: float) -> float:
    """Estimate monthly electricity cost using a flat rate per kWh."""
    if monthly_kwh < 0:
        raise ValueError("Monthly kWh cannot be negative.")
    rate = validate_rate(rate_per_kwh)

    return round(monthly_kwh * rate, 2)


def calculate_appliance_breakdown(
    appliances: List[Appliance],
    rate_per_kwh: float,
) -> pd.DataFrame:
    """Return a Pandas DataFrame with per-appliance daily/monthly consumption and cost."""
    rate = validate_rate(rate_per_kwh)

    columns = [
        "Appliance",
        "Wattage (W)",
        "Quantity",
        "Hours/Day",
        "Daily kWh",
        "Monthly kWh",
        "Monthly Cost",
    ]
    if not appliances:
        return pd.DataFrame(columns=columns)

    rows = []
    for item in appliances:
        daily_kwh = calculate_daily_kwh(item.wattage, item.quantity, item.hours_per_day)
        monthly_kwh = calculate_monthly_kwh(daily_kwh)
        monthly_cost = calculate_monthly_cost(monthly_kwh, rate)
        rows.append(
            {
                "Appliance": item.name,
                "Wattage (W)": item.wattage,
                "Quantity": item.quantity,
                "Hours/Day": item.hours_per_day,
                "Daily kWh": round(daily_kwh, 2),
                "Monthly kWh": round(monthly_kwh, 2),
                "Monthly Cost": round(monthly_cost, 2),
            }
        )

    return pd.DataFrame(rows, columns=columns)


def summarize_consumption(
    appliances: List[Appliance],
    rate_per_kwh: float,
) -> Dict[str, object]:
    """Calculate total daily kWh, monthly kWh, monthly cost, and top appliance."""
    rate = validate_rate(rate_per_kwh)

    if not appliances:
        return {
            "total_daily_kwh": 0.0,
            "total_monthly_kwh": 0.0,
            "estimated_monthly_cost": 0.0,
            "highest_consuming_appliance": "None",
            "highest_consuming_monthly_kwh": 0.0,
            "breakdown": calculate_appliance_breakdown([], rate),
        }

    total_daily = 0.0
    highest_name = "None"
    highest_monthly = -1.0

    for item in appliances:
        daily = calculate_daily_kwh(item.wattage, item.quantity, item.hours_per_day)
        monthly = calculate_monthly_kwh(daily)
        total_daily += daily
        if monthly > highest_monthly:
            highest_monthly = monthly
            highest_name = item.name

    total_monthly = calculate_monthly_kwh(total_daily)
    total_cost = calculate_monthly_cost(total_monthly, rate)

    # If every appliance has 0 usage, label clearly instead of picking arbitrarily.
    if highest_monthly == 0:
        highest_name = "None (0 kWh usage)"

    return {
        "total_daily_kwh": round(total_daily, 2),
        "total_monthly_kwh": round(total_monthly, 2),
        "estimated_monthly_cost": round(total_cost, 2),
        "highest_consuming_appliance": highest_name,
        "highest_consuming_monthly_kwh": round(max(highest_monthly, 0.0), 2),
        "breakdown": calculate_appliance_breakdown(appliances, rate),
    }


def calculate_percentage_change(original_value: float, new_value: float) -> Optional[float]:
    """Calculate percentage change from original to new value.

    Returns None when original_value is 0 to avoid division by zero.
    Negative result means a reduction (savings); positive means an increase.
    """
    if original_value == 0:
        return None
    change = ((new_value - original_value) / original_value) * 100.0
    return round(change, 2)


def simulate_what_if(
    original_appliances: List[Appliance],
    proposed_hours: List[float],
    rate_per_kwh: float,
) -> Dict[str, object]:
    """Compare current appliance usage with proposed daily usage hours.

    Returns monthly totals, savings (positive = saved, negative = increased),
    percentage change, status label, and a comparison DataFrame for charts.
    """
    rate = validate_rate(rate_per_kwh)

    if len(original_appliances) != len(proposed_hours):
        raise ValueError("Proposed hours list must match the number of appliances.")

    proposed_appliances: List[Appliance] = []
    for item, new_hours in zip(original_appliances, proposed_hours):
        if new_hours < 0 or new_hours > 24:
            raise ValueError(
                f"Proposed hours for '{item.name}' must be between 0 and 24."
            )
        proposed_appliances.append(
            Appliance(
                name=item.name,
                wattage=item.wattage,
                quantity=item.quantity,
                hours_per_day=float(new_hours),
            )
        )

    original_summary = summarize_consumption(original_appliances, rate)
    proposed_summary = summarize_consumption(proposed_appliances, rate)

    orig_monthly = float(original_summary["total_monthly_kwh"])
    new_monthly = float(proposed_summary["total_monthly_kwh"])
    orig_cost = float(original_summary["estimated_monthly_cost"])
    new_cost = float(proposed_summary["estimated_monthly_cost"])

    # Positive savings means electricity/money was saved.
    monthly_kwh_savings = round(orig_monthly - new_monthly, 2)
    monthly_cost_savings = round(orig_cost - new_cost, 2)
    percentage_change = calculate_percentage_change(orig_monthly, new_monthly)

    if monthly_kwh_savings > 0:
        status = "savings"
    elif monthly_kwh_savings < 0:
        status = "increase"
    else:
        status = "unchanged"

    chart_rows = []
    for orig_item, new_item in zip(original_appliances, proposed_appliances):
        orig_item_monthly = calculate_monthly_kwh(
            calculate_daily_kwh(orig_item.wattage, orig_item.quantity, orig_item.hours_per_day)
        )
        new_item_monthly = calculate_monthly_kwh(
            calculate_daily_kwh(new_item.wattage, new_item.quantity, new_item.hours_per_day)
        )
        chart_rows.append(
            {
                "Appliance": orig_item.name,
                "Current (kWh/month)": round(orig_item_monthly, 2),
                "Proposed (kWh/month)": round(new_item_monthly, 2),
            }
        )

    return {
        "original_monthly_kwh": orig_monthly,
        "new_monthly_kwh": new_monthly,
        "monthly_kwh_savings": monthly_kwh_savings,
        "original_monthly_cost": orig_cost,
        "new_monthly_cost": new_cost,
        "monthly_cost_savings": monthly_cost_savings,
        "percentage_change": percentage_change,
        "status": status,
        "proposed_appliances": proposed_appliances,
        "comparison_df": pd.DataFrame(
            chart_rows,
            columns=["Appliance", "Current (kWh/month)", "Proposed (kWh/month)"],
        ),
    }


def parse_dataframe_to_appliances(df: pd.DataFrame) -> Tuple[List[Appliance], List[str]]:
    """Convert an editable Streamlit DataFrame into validated Appliance objects.

    Returns (valid_appliances, error_messages). Skips completely blank rows.
    """
    valid_appliances: List[Appliance] = []
    errors: List[str] = []

    if df is None or df.empty:
        return valid_appliances, errors

    for row_index, row in df.iterrows():
        row_num = int(row_index) + 1 if isinstance(row_index, int) else 1
        name_val = row.get("name")
        wattage_val = row.get("wattage")
        quantity_val = row.get("quantity")
        hours_val = row.get("hours_per_day")

        # Skip fully empty rows created when users clear a row in st.data_editor.
        all_blank = all(
            pd.isna(v) or str(v).strip() == ""
            for v in (name_val, wattage_val, quantity_val, hours_val)
        )
        if all_blank:
            continue

        row_missing = []
        if pd.isna(name_val) or str(name_val).strip() == "":
            row_missing.append("name")
        if pd.isna(wattage_val):
            row_missing.append("wattage")
        if pd.isna(quantity_val):
            row_missing.append("quantity")
        if pd.isna(hours_val):
            row_missing.append("hours_per_day")

        if row_missing:
            errors.append(
                f"Row {row_num}: Missing required field(s): {', '.join(row_missing)}."
            )
            continue

        try:
            quantity_float = float(quantity_val)
            if not quantity_float.is_integer():
                errors.append(f"Row {row_num}: Quantity must be a whole number.")
                continue

            appliance = Appliance(
                name=str(name_val),
                wattage=float(wattage_val),
                quantity=int(quantity_float),
                hours_per_day=float(hours_val),
            )
            valid_appliances.append(appliance)
        except ValidationError as exc:
            first_msg = exc.errors()[0]["msg"]
            errors.append(f"Row {row_num}: {first_msg}")
        except (ValueError, TypeError) as exc:
            errors.append(f"Row {row_num}: Invalid value ({exc}).")

    return valid_appliances, errors


def find_missing_fields(extracted: List[ExtractedAppliance]) -> List[str]:
    """Identify any missing or invalid details in AI-extracted appliances."""
    messages: List[str] = []
    for item in extracted:
        missing = []
        if item.wattage is None:
            missing.append("wattage (W)")
        elif item.wattage < 0:
            missing.append("valid non-negative wattage (W)")

        if item.quantity is None:
            missing.append("quantity")
        elif item.quantity < 1:
            missing.append("valid quantity (>= 1)")

        if item.hours_per_day is None:
            missing.append("daily usage hours")
        elif item.hours_per_day < 0 or item.hours_per_day > 24:
            missing.append("valid daily usage hours (0–24)")

        if missing:
            messages.append(
                f"Please provide {', '.join(missing)} for **{item.name}**."
            )
    return messages


def get_sample_appliances() -> List[Dict[str, object]]:
    """Return friendly sample household appliance rows for Demo Mode."""
    return [
        {"name": "Ceiling Fan", "wattage": 75.0, "quantity": 2, "hours_per_day": 12.0},
        {"name": "LED Television", "wattage": 150.0, "quantity": 1, "hours_per_day": 5.0},
        {"name": "LED Tube Light", "wattage": 20.0, "quantity": 4, "hours_per_day": 6.0},
        {"name": "Wi-Fi Router", "wattage": 12.0, "quantity": 1, "hours_per_day": 24.0},
    ]
