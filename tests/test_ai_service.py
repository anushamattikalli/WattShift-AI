"""Mocked automated tests for Gemini AI service and Pydantic validation.

No real API key is required and no network calls are made.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from ai_service import (
    AIServiceError,
    build_demo_advice,
    extract_appliances_from_text,
    generate_savings_advice,
)
from energy_calculator import simulate_what_if
from models import (
    Appliance,
    ApplianceExtractionResult,
    ExtractedAppliance,
    SavingsAdvice,
)


def _mock_client_returning(parsed=None, text=None):
    """Create a mock google-genai client returning a fake generate_content response."""
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        parsed=parsed,
        text=text,
    )
    return mock_client


class TestPydanticValidation:
    """Tests for strict Pydantic schema checks."""

    def test_appliance_rejects_blank_name(self):
        with pytest.raises(ValidationError):
            Appliance(name="   ", wattage=75, quantity=1, hours_per_day=5)

    def test_appliance_rejects_invalid_numbers(self):
        with pytest.raises(ValidationError):
            Appliance(name="Fan", wattage=-10, quantity=1, hours_per_day=5)
        with pytest.raises(ValidationError):
            Appliance(name="Fan", wattage=75, quantity=0, hours_per_day=5)
        with pytest.raises(ValidationError):
            Appliance(name="Fan", wattage=75, quantity=1, hours_per_day=25)

    def test_savings_advice_allows_at_most_three_suggestions(self):
        valid = SavingsAdvice(
            summary="You could save 13.50 kWh per month.",
            suggestions=["Tip 1", "Tip 2", "Tip 3"],
            environmental_note="Lower demand reduces required electricity generation.",
        )
        assert len(valid.suggestions) == 3

        with pytest.raises(ValidationError, match="at most 3"):
            SavingsAdvice(
                summary="Summary",
                suggestions=["Tip 1", "Tip 2", "Tip 3", "Tip 4"],
                environmental_note="Env note",
            )


class TestExtractAppliances:
    """Mocked tests for natural language appliance extraction."""

    def test_extract_complete_input(self):
        fake_result = ApplianceExtractionResult(
            appliances=[
                ExtractedAppliance(name="Fan", wattage=75, quantity=2, hours_per_day=12),
                ExtractedAppliance(name="Television", wattage=150, quantity=1, hours_per_day=5),
            ],
            follow_up_questions=[],
        )
        mock_client = _mock_client_returning(parsed=fake_result)

        output = extract_appliances_from_text(
            "I use two 75-watt fans for 12 hours daily and one 150-watt television for 5 hours daily.",
            model_name="gemini-2.5-flash",
            client=mock_client,
        )

        assert len(output["extraction"].appliances) == 2
        assert output["missing_messages"] == []
        mock_client.models.generate_content.assert_called_once()

    def test_extract_flags_missing_values_without_inventing(self):
        fake_result = ApplianceExtractionResult(
            appliances=[
                ExtractedAppliance(name="Fan", wattage=None, quantity=2, hours_per_day=None),
            ],
            follow_up_questions=["What is the wattage and daily usage of the fans?"],
        )
        mock_client = _mock_client_returning(parsed=fake_result)

        output = extract_appliances_from_text("I use two fans.", client=mock_client)

        assert output["extraction"].appliances[0].wattage is None
        assert output["extraction"].appliances[0].hours_per_day is None
        assert len(output["missing_messages"]) == 1
        assert "wattage" in output["missing_messages"][0]
        assert "daily usage hours" in output["missing_messages"][0]

    def test_extract_parses_raw_json_when_parsed_is_none(self):
        raw_json = (
            '{"appliances":[{"name":"LED Bulb","wattage":10,"quantity":3,"hours_per_day":6}],'
            '"follow_up_questions":[]}'
        )
        mock_client = _mock_client_returning(parsed=None, text=raw_json)

        output = extract_appliances_from_text("Three 10W LED bulbs for 6 hours.", client=mock_client)
        assert output["extraction"].appliances[0].name == "LED Bulb"
        assert output["missing_messages"] == []

    def test_extract_rejects_empty_input(self):
        with pytest.raises(ValueError, match="describe your appliances"):
            extract_appliances_from_text("   ", client=MagicMock())

    def test_extract_handles_invalid_ai_json(self):
        mock_client = _mock_client_returning(parsed=None, text="{not valid json")
        with pytest.raises(AIServiceError, match="expected format"):
            extract_appliances_from_text("One 75W fan for 5 hours.", client=mock_client)

    def test_extract_handles_empty_ai_response(self):
        mock_client = _mock_client_returning(parsed=None, text=None)
        with pytest.raises(AIServiceError, match="empty or unreadable"):
            extract_appliances_from_text("One 75W fan for 5 hours.", client=mock_client)

    def test_extract_handles_missing_api_key(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(AIServiceError, match="API key is missing"):
            extract_appliances_from_text("One 75W fan for 5 hours.")

    def test_extract_handles_rate_limit_error(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")
        with pytest.raises(AIServiceError, match="rate limit"):
            extract_appliances_from_text("One 75W fan for 5 hours.", client=mock_client)

    def test_extract_handles_connection_error(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = ConnectionError("network timeout")
        with pytest.raises(AIServiceError, match="connect"):
            extract_appliances_from_text("One 75W fan for 5 hours.", client=mock_client)


class TestSavingsAdvisor:
    """Mocked tests for GenAI savings advisor and offline demo advice."""

    def _sample_simulation(self):
        items = [Appliance(name="Ceiling Fan", wattage=75, quantity=2, hours_per_day=12)]
        sim = simulate_what_if(items, proposed_hours=[9.0], rate_per_kwh=8.0)
        return items, sim

    def test_generate_savings_advice_success(self):
        items, sim = self._sample_simulation()
        fake_advice = SavingsAdvice(
            summary="Reducing fan runtime by 3 hours saves 13.50 kWh per month.",
            suggestions=[
                "Turn off fans in unoccupied rooms.",
                "Use cross-ventilation when outdoor air is cool.",
            ],
            environmental_note="Saving 13.50 kWh reduces demand on electricity generation.",
        )
        mock_client = _mock_client_returning(parsed=fake_advice)

        advice = generate_savings_advice(items, sim, currency_symbol="₹", client=mock_client)

        assert "13.50" in advice.summary
        assert len(advice.suggestions) == 2

        # Verify Python-calculated values were passed into the prompt.
        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        assert "13.50 kWh" in call_kwargs["contents"]
        assert "108.00" in call_kwargs["contents"]

    def test_generate_savings_advice_handles_api_failure(self):
        items, sim = self._sample_simulation()
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = TimeoutError("connection timeout")

        with pytest.raises(AIServiceError, match="connect"):
            generate_savings_advice(items, sim, client=mock_client)

    def test_generate_savings_advice_rejects_empty_appliances(self):
        with pytest.raises(ValueError, match="at least one appliance"):
            generate_savings_advice([], {}, client=MagicMock())

    def test_demo_advice_is_clearly_labeled(self):
        _, sim = self._sample_simulation()
        demo = build_demo_advice(sim, highest_appliance="Ceiling Fan", currency_symbol="₹")
        assert demo.summary.startswith("Demo explanation:")
        assert "13.50 kWh" in demo.summary
        assert len(demo.suggestions) <= 3
        assert "CO₂" in demo.environmental_note
