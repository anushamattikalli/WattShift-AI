"""Pydantic data models for WattShift AI.

Why Pydantic?
- Validates user inputs and AI responses automatically.
- Guarantees Gemini returns structured JSON matching our exact schema.
- Keeps missing values explicit (None) so AI never invents numbers.
"""

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class Appliance(BaseModel):
    """A fully validated appliance ready for Python electricity calculations."""

    name: str = Field(..., min_length=1, description="Appliance name, e.g. Ceiling Fan.")
    wattage: float = Field(..., ge=0, description="Power rating in watts (must be >= 0).")
    quantity: int = Field(..., ge=1, description="Number of identical units (must be >= 1).")
    hours_per_day: float = Field(
        ...,
        ge=0,
        le=24,
        description="Daily usage duration in hours (0 to 24).",
    )

    @field_validator("name")
    @classmethod
    def strip_and_check_name(cls, value: str) -> str:
        """Ensure the appliance name is not just blank spaces."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Appliance name cannot be empty.")
        return cleaned


class ExtractedAppliance(BaseModel):
    """Appliance extracted from natural language by Gemini.

    Wattage, quantity, and hours_per_day are Optional so Gemini can leave them
    as null when the user did not mention them instead of guessing.
    """

    name: str = Field(..., description="Short name of the appliance, e.g. Ceiling Fan.")
    wattage: Optional[float] = Field(
        default=None,
        description="Power rating in watts ONLY if stated by the user; otherwise null.",
    )
    quantity: Optional[int] = Field(
        default=None,
        description="Number of units if clearly stated (e.g. 'a fan' -> 1, 'two fans' -> 2); otherwise null.",
    )
    hours_per_day: Optional[float] = Field(
        default=None,
        description="Daily usage hours ONLY if stated by the user; otherwise null.",
    )


class ApplianceExtractionResult(BaseModel):
    """Structured response returned by Gemini when parsing user descriptions."""

    appliances: List[ExtractedAppliance] = Field(
        default_factory=list,
        description="List of appliances explicitly mentioned by the user.",
    )
    follow_up_questions: List[str] = Field(
        default_factory=list,
        description="Clear, polite questions asking for any missing wattage, quantity, or hours.",
    )


class SavingsAdvice(BaseModel):
    """Structured response returned by Gemini for the Savings Advisor feature."""

    summary: str = Field(
        ...,
        min_length=1,
        description="Simple explanation using ONLY the Python-calculated numbers.",
    )
    suggestions: List[str] = Field(
        default_factory=list,
        description="Up to 3 practical, personalized, comfort-safe energy-saving suggestions.",
    )
    environmental_note: str = Field(
        ...,
        min_length=1,
        description=(
            "Short explanation of how saving kWh reduces electricity generation demand. "
            "Must NOT invent CO2 or carbon emission numbers."
        ),
    )

    @field_validator("summary", "environmental_note")
    @classmethod
    def check_non_empty_text(cls, value: str) -> str:
        """Ensure text fields are not blank whitespace."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Text field cannot be empty.")
        return cleaned

    @field_validator("suggestions")
    @classmethod
    def validate_suggestions(cls, value: List[str]) -> List[str]:
        """Keep only non-empty suggestions and allow at most 3."""
        cleaned = [item.strip() for item in value if item and item.strip()]
        if len(cleaned) > 3:
            raise ValueError("Savings advice must include at most 3 suggestions.")
        return cleaned
