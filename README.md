# ⚡ WattShift AI — Smart Electricity Savings Simulator

WattShift AI is a beginner-friendly Python Generative AI web application that helps
students, families, and small businesses understand their electricity consumption,
simulate **what-if** usage changes, and explore practical ways to reduce unnecessary
energy waste without sacrificing comfort.

---

## Problem Statement

Most people only see their electricity usage as a single monthly bill total. It is
hard to know which appliances consume the most electricity or how much energy and
money small daily schedule changes could save.

## Solution

WattShift AI combines **Google Gemini** for natural-language understanding and simple
explanations with **pure Python** for exact electricity calculations:

- **AI understands & explains** (extracts appliance details, asks follow-up questions
  when details are missing, and summarizes results in plain English).
- **Python calculates** (daily kWh, monthly kWh, costs, and before-and-after savings —
  never asking the LLM to do math).

---

## Key Features

1. **Natural Language Appliance Input** — Describe appliances in simple English
   (e.g., *"I use two 75-watt fans for 12 hours daily and one 150-watt television for 5 hours daily."*).
   Missing wattage, quantity, or hours are never invented.
2. **Editable Appliance Table & Manual Entry** — Review, fix, or add appliances
   directly inside Streamlit's interactive table.
3. **Electricity Consumption Calculator** — Shows daily kWh, monthly kWh (30-day
   assumption), estimated monthly cost (flat rate), and the highest-consuming appliance.
4. **What-If Savings Simulator** — Adjust proposed daily hours with sliders and
   instantly compare before-and-after consumption, savings/increases, percentage change,
   and a bar chart.
5. **GenAI Savings Advisor** — Generates a plain-English summary and up to 3 practical,
   comfort-safe suggestions using only the Python-calculated numbers.
6. **Environmental Impact** — Shows potential electricity savings in kWh and explains
   how lowering unnecessary usage reduces electricity generation demand (without
   inventing CO₂ numbers).
7. **Demo / Offline Mode** — Works without a Gemini API key using **Load Sample Data**,
   manual entry, and clearly labeled offline sample explanations.

---

## Technology Stack

| Tool | Purpose |
| --- | --- |
| **Python** | Core application logic and electricity math |
| **Streamlit** | Clean, single-page green-and-white web UI |
| **Google GenAI SDK (`google-genai`)** | Gemini API integration with structured output |
| **Pydantic** | Input and AI response schema validation |
| **Pandas** | Editable table handling and chart DataFrames |
| **Pytest + Streamlit AppTest** | Automated unit, mocked AI, and UI smoke tests |

---

## Architecture Diagram

```mermaid
flowchart LR
    U["User (English / Manual Table / Sliders)"] --> UI["app.py (Streamlit UI)"]
    UI --> AI["ai_service.py (Google GenAI SDK)"]
    AI --> G["Gemini API (Structured Output)"]
    G --> P["models.py (Pydantic Validation)"]
    P --> UI
    UI --> C["energy_calculator.py (Python + Pandas)"]
    C --> UI
    C --> AI
```

---

## Project Structure

```text
WattShift-AI/
├── app.py                        # Streamlit web interface
├── models.py                     # Pydantic models for validation & AI schemas
├── energy_calculator.py          # Pure Python formulas, simulator & sample data
├── ai_service.py                 # Gemini API wrapper + offline demo advice
├── tests/
│   ├── __init__.py
│   ├── test_energy_calculator.py # Calculator, simulator & validation tests
│   ├── test_ai_service.py        # Mocked Gemini API & Pydantic tests
│   └── test_app_smoke.py         # Streamlit AppTest smoke test
├── .streamlit/
│   └── config.toml               # Green and white visual theme
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Installation Instructions (Windows PowerShell)

> If a `.venv` folder already exists inside `WattShift-AI\`, skip step 2 and go straight to step 3.

1. Open PowerShell and go to the project folder:

   ```powershell
   cd C:\Users\DELL\Documents\Codex\WattShift-AI
   ```

2. Create a Python virtual environment (first-time setup):

   ```powershell
   python -m venv .venv
   ```

3. Activate the virtual environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   > If PowerShell blocks activation, run:
   > `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

4. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## Gemini API Key Configuration (Optional for Demo Mode)

You can run the app **without** an API key using **Load Sample Data** and manual entry.

To enable live Gemini extraction and AI advice:

1. Create a free API key in Google AI Studio (`https://aistudio.google.com/apikey`).
2. Copy `.env.example` to `.env` inside `WattShift-AI\`:

   ```powershell
   Copy-Item .env.example .env
   ```

3. Open `.env` in Notepad (`notepad .env`) and replace the placeholder with your real key:

   ```env
   GEMINI_API_KEY=your_real_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```

   *(Alternatively, set it for the current PowerShell session only: `$env:GEMINI_API_KEY="your_real_api_key_here"`.)*

4. Restart Streamlit so it reloads the key.
5. Never commit `.env` to Git or share your key on screen during an interview. `.env` is already listed in `.gitignore`.

---

## How to Run the Application

With the virtual environment activated:

```powershell
streamlit run app.py
```

Your browser will open at `http://localhost:8501`.

---

## How to Run Automated Tests

All Gemini API calls are mocked in `tests/test_ai_service.py`, so tests run offline
without needing an API key or incurring API costs.

```powershell
pytest -v
```

---

## Sample Inputs & Expected Results

**Example Input:**
> "I use two 75-watt fans for 12 hours daily and one 150-watt television for 5 hours daily."

**Assumed Electricity Rate:** `8.00` per kWh (flat rate, 30-day month)

| Appliance | Wattage | Quantity | Hours/Day | Daily kWh | Monthly kWh | Monthly Cost |
| --- | --- | --- | --- | --- | --- | --- |
| Ceiling Fan | 75 W | 2 | 12 | 1.80 | 54.00 | 432.00 |
| Television | 150 W | 1 | 5 | 0.75 | 22.50 | 180.00 |
| **Total** | — | — | — | **2.55** | **76.50** | **612.00** |

**What-If Scenario:** Reduce the two 75W fans from `12 hrs/day` to `9 hrs/day`:
- Original monthly consumption: `76.50 kWh`
- New monthly consumption: `63.00 kWh`
- Monthly electricity savings: `13.50 kWh`
- Estimated monthly money savings: `108.00`
- Percentage change: `-17.65%`

---

## Limitations & Assumptions

- Uses a fixed **30-day month** and a **flat electricity rate** per kWh (real utility
  bills may include tiered slabs, peak/off-peak pricing, taxes, or fixed charges).
- Assumes appliances run at their constant rated wattage (inverter ACs, fridges, and
  washing machines vary power draw during cycles).
- Intentionally omits **CO₂ emission estimates** unless a documented, region-specific
  grid emission factor is supplied.
- Designed as a reliable local educational/interview project (no user accounts, cloud
  database, or live smart-meter hardware).

---

## Future Improvements

- Support optional **tiered electricity slab tariffs** common in utility bills.
- Add an optional, user-supplied **grid emission factor** (with source citation) for
  accurate CO₂ estimates.
- Export simulation comparisons as a downloadable CSV or printable report.
- Add duty-cycle presets for variable-load appliances (e.g., refrigerators and inverter ACs).
