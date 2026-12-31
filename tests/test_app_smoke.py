"""Streamlit AppTest smoke tests for welcome page, sample demo, fallback, and dashboard."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_welcome_page_validation_and_appliance_persistence(monkeypatch):
    """Verify welcome validation, dashboard transition, and data kept on profile edit."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Welcome screen displays exact headline, supporting text, and 01/02/03 cards
    landing_md = " ".join(m.value for m in at.markdown)
    assert "Understand Your Energy. Save Your Money." in landing_md
    assert "Explore your household electricity usage" in landing_md
    assert "Add Your Home" in landing_md
    assert "Add Appliances" in landing_md
    assert "Discover Savings" in landing_md

    # Pause background motion toggle works cleanly
    pause_toggle = next(t for t in at.toggle if t.label == "Pause background motion")
    pause_toggle.set_value(True).run()
    assert not at.exception
    assert any("ws-paused" in m.value for m in at.markdown)

    # Empty form submission shows validation error and stays on welcome screen
    next(b for b in at.button if b.label == "Continue to Dashboard").click().run()
    assert not at.exception
    assert any("enter both your name and home address" in e.value.lower() for e in at.error)

    # Valid profile opens dashboard
    next(i for i in at.text_input if i.label == "Your Name").input("Anita Sharma")
    next(i for i in at.text_input if i.label == "Home Address").input("24 Green Park Road")
    next(b for b in at.button if b.label == "Continue to Dashboard").click().run()
    assert not at.exception
    dash_md = " ".join(m.value for m in at.markdown)
    assert "Welcome, Anita Sharma" in dash_md
    assert "24 Green Park Road" in dash_md

    # Load sample data and verify 4 prominent KPI cards
    next(b for b in at.button if b.label == "Load Sample Data").click().run()
    assert not at.exception
    assert len(at.metric) >= 8

    # Change Home Profile preserves user appliance data when returning
    next(b for b in at.button if b.label == "Change Home Profile").click().run()
    assert not at.exception
    assert at.session_state["appliance_rows"]
    assert len(at.session_state["appliance_rows"]) == 4


def test_explore_with_sample_data_and_60_second_demo(monkeypatch):
    """Verify 1-click demo dashboard and two 75W fans 12->9 hrs/day = 13.5 kWh / Rs 108."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Click Explore with Sample Data (no personal details needed)
    next(b for b in at.button if b.label == "Explore with Sample Data").click().run()
    assert not at.exception
    dash_md = " ".join(m.value for m in at.markdown)
    assert "Demo Dashboard" in dash_md
    assert "Demo Household" in dash_md

    metric_labels = [m.label for m in at.metric]
    assert "Monthly Electricity Consumption" in metric_labels
    assert "Estimated Monthly Cost" in metric_labels
    assert "Potential Electricity Savings" in metric_labels
    assert "Potential Money Savings" in metric_labels

    # Drag two 75W Ceiling Fans from 12 -> 9 hrs/day
    at.slider[0].set_value(9.0).run()
    assert not at.exception
    success_text = " ".join(s.value for s in at.success)
    assert "13.50 kWh" in success_text
    assert "108.00" in success_text

    # AI Advisor live button gracefully explains missing key; demo button labels offline output
    next(b for b in at.button if b.label == "Explain My Results with Gemini").click().run()
    assert not at.exception
    assert any("GEMINI_API_KEY" in e.value for e in at.error)

    next(b for b in at.button if b.label == "Show Demo Explanation (Offline)").click().run()
    assert not at.exception
    assert any("Demo Content — Offline Sample Explanation" in m.value for m in at.markdown)


def test_hero_image_fallback_when_missing(monkeypatch):
    """Ensure missing local hero image gracefully falls back to CSS gradient."""
    real_is_file = Path.is_file

    def fake_is_file(self: Path) -> bool:
        if self.name == "bg_eco_home.jpg":
            return False
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", fake_is_file)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    # Hero card still renders with headline and gradient fallback (no base64 media div)
    landing_md = " ".join(m.value for m in at.markdown)
    assert "Understand Your Energy. Save Your Money." in landing_md
    assert "ws-cinema-hero" in landing_md
