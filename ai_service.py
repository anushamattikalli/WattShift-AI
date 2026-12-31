"""Google Gemini API integration for WattShift AI.

Uses the official Google GenAI Python SDK (`google-genai`) with Pydantic
structured outputs so responses are validated before reaching the UI.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import ValidationError

from energy_calculator import find_missing_fields
from models import Appliance, ApplianceExtractionResult, SavingsAdvice

# Load variables from WattShift-AI/.env regardless of current working directory.
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

DEFAULT_MODEL = "gemini-2.5-flash"


class AIServiceError(Exception):
    """Friendly error raised when Gemini cannot be reached or returns bad data."""


def get_api_key() -> Optional[str]:
    """Read the Gemini API key from the environment."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "your_gemini_api_key_here":
        return None
    return key


def get_model_name(model_name: Optional[str] = None) -> str:
    """Return the configured Gemini model name."""
    if model_name and model_name.strip():
        return model_name.strip()
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def is_api_configured() -> bool:
    """Check whether a usable Gemini API key is present."""
    return get_api_key() is not None


def _create_client(api_key: Optional[str] = None) -> genai.Client:
    """Create a Google GenAI client using the provided or environment key."""
    resolved_key = (api_key or "").strip() or get_api_key()
    if not resolved_key:
        raise AIServiceError(
            "Gemini API key is missing. Add GEMINI_API_KEY to your .env file "
            "or environment variables to use live AI features. You can still use "
            "Manual Entry and Demo Mode right now!"
        )
    return genai.Client(api_key=resolved_key)


def _handle_api_error(exc: Exception) -> AIServiceError:
    """Translate SDK and network errors into clear, beginner-friendly messages."""
    text = str(exc).lower()
    if "429" in text or "rate limit" in text or "quota" in text or "resource_exhausted" in text:
        return AIServiceError(
            "Gemini API rate limit reached. Please wait a moment and try again, "
            "or continue with Manual Entry / Demo Mode."
        )
    if "401" in text or "403" in text or "api key" in text or "permission" in text:
        return AIServiceError(
            "Gemini API authentication failed. Please check that your GEMINI_API_KEY "
            "is valid and active."
        )
    if "timeout" in text or "connection" in text or "network" in text:
        return AIServiceError(
            "Could not connect to the Gemini API. Please check your internet connection "
            "and try again."
        )
    return AIServiceError(
        "The Gemini API request failed. Please try again later or use Demo Mode."
    )


def _validate_structured_response(response: object, schema_cls):
    """Validate a Gemini response into the target Pydantic model."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema_cls):
        return parsed

    raw_text = getattr(response, "text", None)
    if not raw_text or not isinstance(raw_text, str):
        raise AIServiceError(
            "Gemini returned an empty or unreadable response. Please try again."
        )

    try:
        return schema_cls.model_validate_json(raw_text)
    except ValidationError as exc:
        raise AIServiceError(
            f"Gemini returned data that did not match the expected format: {exc.errors()[0]['msg']}"
        ) from exc


def extract_appliances_from_text(
    user_text: str,
    model_name: Optional[str] = None,
    client: Optional[genai.Client] = None,
) -> Dict[str, object]:
    """Extract appliance details from plain English using Gemini structured output.

    Returns a dictionary containing:
    - extraction: ApplianceExtractionResult
    - missing_messages: list[str]
    """
    if not user_text or not user_text.strip():
        raise ValueError("Please describe your appliances before clicking Extract.")

    genai_client = client if client is not None else _create_client()
    chosen_model = get_model_name(model_name)

    prompt = f"""
You are a careful electricity-appliance data extractor.
Extract every household or office appliance mentioned in the user's text below.

Strict rules:
1. NEVER invent, estimate, or assume wattage or daily usage hours.
   If wattage or hours_per_day are not explicitly stated, set them to null.
2. Only set quantity if clearly implied (e.g., "one fan" -> 1, "a TV" -> 1, "two fans" -> 2).
   If quantity is unclear, set it to null.
3. Keep appliance names short and clear (e.g., "Ceiling Fan", "Television").
4. If any field is null, add a short, polite follow-up question in follow_up_questions
   asking the user to provide the missing information.
5. Do not perform any kWh or cost calculations.

User text:
\"\"\"{user_text.strip()}\"\"\"
"""

    try:
        response = genai_client.models.generate_content(
            model=chosen_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ApplianceExtractionResult,
                temperature=0.0,
            ),
        )
    except (genai_errors.APIError, ConnectionError, TimeoutError, OSError) as exc:
        raise _handle_api_error(exc) from exc
    except Exception as exc:
        raise _handle_api_error(exc) from exc

    extraction: ApplianceExtractionResult = _validate_structured_response(
        response, ApplianceExtractionResult
    )

    # Double-check missing fields in Python so nothing slips through.
    missing_messages = find_missing_fields(extraction.appliances)

    # Include any extra clarifying questions Gemini added if they aren't duplicates.
    if not missing_messages and extraction.follow_up_questions:
        missing_messages.extend(extraction.follow_up_questions)

    return {
        "extraction": extraction,
        "missing_messages": missing_messages,
    }


def generate_savings_advice(
    appliances: List[Appliance],
    simulation_result: Dict[str, object],
    currency_symbol: str = "₹",
    model_name: Optional[str] = None,
    client: Optional[genai.Client] = None,
) -> SavingsAdvice:
    """Ask Gemini to explain Python-calculated results and suggest up to 3 tips."""
    if not appliances:
        raise ValueError("Please add at least one appliance before generating advice.")

    genai_client = client if client is not None else _create_client()
    chosen_model = get_model_name(model_name)

    appliance_lines = [
        f"- {a.name}: {a.quantity} unit(s), {a.wattage}W each, {a.hours_per_day} hrs/day"
        for a in appliances
    ]
    appliance_block = "\n".join(appliance_lines)

    status = simulation_result.get("status", "unchanged")
    orig_kwh = simulation_result.get("original_monthly_kwh", 0.0)
    new_kwh = simulation_result.get("new_monthly_kwh", 0.0)
    kwh_savings = simulation_result.get("monthly_kwh_savings", 0.0)
    cost_savings = simulation_result.get("monthly_cost_savings", 0.0)
    pct_change = simulation_result.get("percentage_change")
    pct_text = "N/A (original usage was 0 kWh)" if pct_change is None else f"{pct_change:+.2f}%"

    prompt = f"""
You are a friendly, beginner-friendly energy savings advisor for WattShift AI.
Explain the Python-calculated results below in clear, simple English suitable for
students, families, and older adults.

Calculated facts (DO NOT alter, recalculate, or invent new numbers):
- Current monthly usage: {orig_kwh:.2f} kWh
- Proposed monthly usage: {new_kwh:.2f} kWh
- Monthly electricity difference (positive = saved, negative = increase): {kwh_savings:.2f} kWh
- Estimated monthly money difference: {currency_symbol}{cost_savings:.2f}
- Percentage change: {pct_text}
- Scenario status: {status}

Current appliances:
{appliance_block}

Strict rules:
1. Use ONLY the calculated numbers provided above. Never invent savings.
2. Provide at most 3 practical, personalized suggestions based on the listed appliances.
3. NEVER advise sacrificing necessary cooling, lighting, health, safety, or essential needs.
   Focus on reducing unnecessary/idle runtime or switching off unused appliances.
4. In environmental_note, briefly explain that reducing unnecessary electricity use
   helps lower demand for electricity generation. Do NOT invent CO2 or carbon figures.
"""

    try:
        response = genai_client.models.generate_content(
            model=chosen_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=SavingsAdvice,
                temperature=0.2,
            ),
        )
    except (genai_errors.APIError, ConnectionError, TimeoutError, OSError) as exc:
        raise _handle_api_error(exc) from exc
    except Exception as exc:
        raise _handle_api_error(exc) from exc

    return _validate_structured_response(response, SavingsAdvice)


def build_demo_advice(
    simulation_result: Dict[str, object],
    highest_appliance: str,
    currency_symbol: str = "₹",
) -> SavingsAdvice:
    """Create clearly labeled offline sample advice using Python-calculated numbers."""
    orig_kwh = float(simulation_result.get("original_monthly_kwh", 0.0))
    new_kwh = float(simulation_result.get("new_monthly_kwh", 0.0))
    kwh_savings = float(simulation_result.get("monthly_kwh_savings", 0.0))
    cost_savings = float(simulation_result.get("monthly_cost_savings", 0.0))
    status = simulation_result.get("status", "unchanged")

    if status == "savings":
        summary = (
            f"Demo explanation: Lowering your proposed schedule reduces estimated "
            f"monthly consumption from {orig_kwh:.2f} kWh to {new_kwh:.2f} kWh — "
            f"a potential saving of {kwh_savings:.2f} kWh ({currency_symbol}{cost_savings:.2f}) "
            f"per 30-day month."
        )
    elif status == "increase":
        summary = (
            f"Demo explanation: Your proposed schedule increases estimated monthly "
            f"consumption from {orig_kwh:.2f} kWh to {new_kwh:.2f} kWh — "
            f"an extra {abs(kwh_savings):.2f} kWh ({currency_symbol}{abs(cost_savings):.2f}) "
            f"per 30-day month."
        )
    else:
        summary = (
            f"Demo explanation: Your proposed schedule keeps estimated monthly "
            f"consumption unchanged at {orig_kwh:.2f} kWh per 30-day month. "
            f"Try lowering hours on an unused appliance in the simulator to explore savings."
        )

    suggestions = [
        f"Check {highest_appliance} first, as it is currently your highest-consuming appliance — only turn it off when a room is empty.",
        "Switch off TVs and entertainment devices at the plug when no one is actively watching them.",
        "Make use of natural daylight where comfortable so lights only run when needed.",
    ]

    environmental_note = (
        f"Using less unnecessary electricity directly reduces the demand placed on power "
        f"generation plants. In this scenario, the monthly electricity difference is "
        f"{abs(kwh_savings):.2f} kWh (no CO₂ figure is estimated without a documented local emission factor)."
    )

    return SavingsAdvice(
        summary=summary,
        suggestions=suggestions,
        environmental_note=environmental_note,
    )
