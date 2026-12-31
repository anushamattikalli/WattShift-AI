"""WattShift AI — Smart Electricity Savings Simulator.

A clean, modern, recruiter-ready Streamlit web application combining:
- Google Gemini API (structured extraction & plain-language savings advice)
- Pydantic (schema validation so AI never invents missing numbers)
- Pure Python + Pandas (accurate kWh, cost, and what-if calculations)
- Lightweight local realistic imagery & subtle CSS motion (with pause + reduced-motion)
"""

import base64
import html
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from ai_service import (
    AIServiceError,
    build_demo_advice,
    extract_appliances_from_text,
    generate_savings_advice,
    get_model_name,
    is_api_configured,
)
from energy_calculator import (
    DAYS_PER_MONTH,
    calculate_daily_kwh,
    calculate_monthly_kwh,
    get_sample_appliances,
    parse_dataframe_to_appliances,
    simulate_what_if,
    summarize_consumption,
    validate_rate,
)

# ---------------------------------------------------------------------------
# Brand assets (local, lightweight, no external downloads required)
# ---------------------------------------------------------------------------
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
HERO_IMAGE_PATH = ASSETS_DIR / "bg_eco_home.jpg"

LOGO_SVG = (
    '<svg width="48" height="48" viewBox="0 0 48 48" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-label="WattShift AI lightning and leaf logo">'
    '<defs><linearGradient id="wsBrand" x1="0" y1="0" x2="48" y2="48" gradientUnits="userSpaceOnUse">'
    '<stop stop-color="#166534"/><stop offset="1" stop-color="#0D9488"/></linearGradient></defs>'
    '<rect width="48" height="48" rx="14" fill="url(#wsBrand)"/>'
    '<path d="M35 12C23 12 13 20 13 33C13 34.4 13.2 35.6 13.5 36.7C14.7 36.9 16 37 17.5 37C30 37 37 26.5 35 12Z" '
    'fill="#FFFFFF" fill-opacity="0.25" stroke="#FFFFFF" stroke-width="1.8" stroke-linejoin="round"/>'
    '<path d="M27.2 13L18.5 25.5H24.2L22.2 35L31 22.3H25.2L27.2 13Z" '
    'fill="#FFFFFF" stroke="#0D9488" stroke-width="0.7" stroke-linejoin="round"/>'
    "</svg>"
)


@st.cache_data(show_spinner=False)
def load_hero_image_data_uri(image_path: str = str(HERO_IMAGE_PATH)) -> Optional[str]:
    """Load the local realistic eco-home JPEG once as a base64 data URI.

    Returns None when the file is missing so the CSS gradient fallback is used cleanly.
    """
    path = Path(image_path)
    if not path.is_file():
        return None
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


# ---------------------------------------------------------------------------
# Page configuration & design system CSS
# Palette: #166534 (forest), #22C55E (fresh), #0D9488 (teal),
#          #F0FDF4 (soft bg), #FFFFFF (white), #1E293B (dark text)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="WattShift AI — Smart Electricity Savings Simulator",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
    <style>
        /* Soft green base background with clean spacing below Streamlit's top toolbar */
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background-color: #F0FDF4 !important;
        }
        [data-testid="stHeader"] {
            background: rgba(240, 253, 244, 0.85) !important;
            backdrop-filter: blur(8px);
        }
        .block-container {
            padding-top: 3.85rem;
            padding-bottom: 3rem;
            max-width: 1140px;
        }
        /* Realistic solar-home hero banner with subtle cinematic motion */
        .ws-cinema-hero {
            position: relative;
            overflow: hidden;
            border-radius: 22px;
            min-height: 330px;
            display: flex;
            align-items: flex-end;
            background: linear-gradient(135deg, #166534 0%, #0D9488 65%, #22C55E 100%);
            box-shadow: 0 14px 36px rgba(22, 101, 52, 0.16);
            margin-bottom: 1.4rem;
        }
        .ws-hero-media {
            position: absolute;
            inset: -3%;
            background-size: cover;
            background-position: center 42%;
            background-repeat: no-repeat;
            z-index: 0;
            pointer-events: none;
            animation: ws-slow-zoom 28s ease-in-out infinite alternate;
        }
        .ws-hero-sun {
            position: absolute;
            inset: 0;
            z-index: 1;
            pointer-events: none;
            background: radial-gradient(
                circle at 82% 18%,
                rgba(255, 247, 205, 0.34) 0%,
                rgba(255, 247, 205, 0.08) 32%,
                rgba(255, 255, 255, 0) 60%
            );
            animation: ws-sun-drift 14s ease-in-out infinite alternate;
        }
        .ws-hero-scrim {
            position: absolute;
            inset: 0;
            z-index: 2;
            pointer-events: none;
            background: linear-gradient(
                90deg,
                rgba(15, 41, 28, 0.80) 0%,
                rgba(15, 41, 28, 0.56) 52%,
                rgba(15, 41, 28, 0.18) 100%
            );
        }
        .ws-cinema-hero.ws-paused .ws-hero-media,
        .ws-cinema-hero.ws-paused .ws-hero-sun {
            animation: none !important;
        }
        @keyframes ws-slow-zoom {
            0%   { transform: scale(1.01) translate3d(0%, 0%, 0); }
            100% { transform: scale(1.08) translate3d(-1.4%, -0.8%, 0); }
        }
        @keyframes ws-sun-drift {
            0%   { opacity: 0.55; }
            100% { opacity: 0.95; }
        }
        .ws-hero-content {
            position: relative;
            z-index: 3;
            max-width: 660px;
            padding: 2.25rem 2.35rem;
        }
        .ws-brand-row {
            display: flex;
            align-items: center;
            gap: 0.85rem;
            margin-bottom: 1rem;
        }
        .ws-brand-name {
            font-size: 1.32rem;
            font-weight: 800;
            color: #FFFFFF;
            line-height: 1.1;
        }
        .ws-brand-tag {
            font-size: 0.78rem;
            font-weight: 700;
            color: #A7F3D0;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }
        .ws-hero-content h1 {
            color: #FFFFFF !important;
            font-size: 2.35rem;
            font-weight: 800;
            line-height: 1.14;
            margin: 0 0 0.7rem 0;
            text-shadow: 0 2px 10px rgba(0, 0, 0, 0.25);
        }
        .ws-hero-content p {
            color: #ECFDF5;
            font-size: 1.08rem;
            line-height: 1.55;
            margin: 0;
            text-shadow: 0 1px 6px rgba(0, 0, 0, 0.22);
        }
        /* Clean white cards */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #CBE7D8;
            border-radius: 16px;
            box-shadow: 0 4px 18px rgba(22, 101, 52, 0.06);
        }
        /* Dashboard profile bar */
        .ws-profile-bar {
            background: #FFFFFF;
            border: 1px solid #CBE7D8;
            border-left: 5px solid #166534;
            border-radius: 14px;
            padding: 0.82rem 1.2rem;
            box-shadow: 0 3px 12px rgba(22, 101, 52, 0.05);
        }
        .ws-profile-name {
            color: #166534;
            font-size: 1.15rem;
            font-weight: 700;
            margin: 0 0 0.1rem 0;
        }
        .ws-profile-addr {
            color: #1E293B;
            font-size: 0.92rem;
            margin: 0;
        }
        .ws-dash-brand-name {
            font-size: 1.5rem;
            font-weight: 800;
            color: #166534;
            line-height: 1.12;
        }
        .ws-dash-brand-tag {
            font-size: 0.78rem;
            font-weight: 700;
            color: #0D9488;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }
        /* How It Works 01 / 02 / 03 cards */
        .ws-step-badge {
            display: inline-block;
            padding: 0.24rem 0.68rem;
            border-radius: 999px;
            background: #DCFCE7;
            color: #166534;
            font-size: 0.82rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            margin-bottom: 0.55rem;
        }
        .ws-card-title {
            color: #166534;
            font-size: 1.1rem;
            font-weight: 700;
            margin: 0.1rem 0 0.32rem 0;
        }
        .ws-card-body {
            color: #1E293B;
            font-size: 0.96rem;
            line-height: 1.5;
            margin: 0;
            min-height: 3.1rem;
        }
        /* Navigation step pills */
        .ws-nav-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin: 0.6rem 0 1.2rem 0;
        }
        .ws-pill {
            display: inline-block;
            padding: 0.4rem 0.88rem;
            border-radius: 999px;
            font-size: 0.88rem;
            font-weight: 600;
            text-decoration: none !important;
            background: #FFFFFF;
            border: 1px solid #B7E4D5;
            color: #166534 !important;
        }
        .ws-pill-active {
            background: linear-gradient(135deg, #166534 0%, #0D9488 100%);
            border-color: #0D9488;
            color: #FFFFFF !important;
        }
        .ws-pill-done {
            background: #DCFCE7;
            border-color: #86EFAC;
            color: #166534 !important;
        }
        /* Status badges & helper boxes */
        .ws-badge-demo {
            display: inline-block;
            background: #FFF7ED;
            color: #9A3412;
            border: 1px solid #FDBA74;
            border-radius: 999px;
            padding: 0.24rem 0.8rem;
            font-size: 0.85rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }
        .ws-badge-live {
            display: inline-block;
            background: #CCFBF1;
            color: #115E59;
            border: 1px solid #5EEAD4;
            border-radius: 999px;
            padding: 0.24rem 0.8rem;
            font-size: 0.85rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }
        .ws-example-box {
            background: #F0FDF4;
            border: 1px dashed #22C55E;
            border-radius: 10px;
            padding: 0.72rem 1rem;
            color: #1E293B;
            font-size: 0.95rem;
            margin: 0.35rem 0 0.85rem 0;
        }
        .ws-privacy-note {
            background: #F0FDF4;
            border: 1px solid #BBF7D0;
            border-radius: 10px;
            padding: 0.72rem 0.95rem;
            color: #1E293B;
            font-size: 0.92rem;
            margin-top: 0.65rem;
        }
        /* Prominent KPI summary cards */
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #CBE7D8;
            border-top: 4px solid #0D9488;
            border-radius: 14px;
            padding: 1rem 1.05rem;
            box-shadow: 0 4px 14px rgba(22, 101, 52, 0.06);
        }
        [data-testid="stMetricLabel"] p {
            font-size: 0.9rem;
            font-weight: 600;
            color: #1E293B;
            white-space: normal;
            overflow: visible;
            text-overflow: clip;
            line-height: 1.25;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.56rem;
            font-weight: 800;
            color: #166534;
            line-height: 1.22;
            white-space: normal;
            overflow: visible;
            text-overflow: clip;
        }
        /* Buttons */
        .stButton > button,
        .stFormSubmitButton > button {
            min-height: 2.85rem;
            font-size: 1rem;
            font-weight: 600;
            border-radius: 10px;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .stButton > button:hover,
        .stFormSubmitButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 14px rgba(13, 148, 136, 0.18);
        }
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {
            background: linear-gradient(135deg, #166534 0%, #0D9488 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
        }
        .stButton > button[kind="secondary"] {
            background: #FFFFFF !important;
            color: #166534 !important;
            border: 1.5px solid #0D9488 !important;
        }
        /* Respect reduced motion accessibility preference */
        @media (prefers-reduced-motion: reduce) {
            .ws-hero-media, .ws-hero-sun {
                animation: none !important;
                transform: none !important;
            }
            .stButton > button:hover,
            .stFormSubmitButton > button:hover {
                transform: none !important;
            }
        }
        p, li, label {
            color: #1E293B;
            font-size: 1rem;
        }
        @media (max-width: 768px) {
            .ws-cinema-hero { min-height: 270px; }
            .ws-hero-content { padding: 1.4rem 1.25rem; }
            .ws-hero-content h1 { font-size: 1.65rem; }
            .ws-hero-scrim {
                background: linear-gradient(
                    180deg,
                    rgba(15, 41, 28, 0.42) 0%,
                    rgba(15, 41, 28, 0.80) 100%
                );
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize Streamlit session state values once per user session."""
    defaults = {
        "home_profile": None,
        "appliance_rows": [],
        "editor_version": 0,
        "extraction_messages": [],
        "extraction_error": None,
        "advice": None,
        "advice_is_demo": False,
        "advice_error": None,
        "pause_motion": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def replace_appliance_rows(rows: list) -> None:
    """Replace table rows and bump editor_version so widgets refresh cleanly."""
    st.session_state["appliance_rows"] = rows
    st.session_state["editor_version"] += 1
    st.session_state["advice"] = None
    st.session_state["advice_error"] = None


def rows_to_dataframe(rows: list) -> pd.DataFrame:
    """Convert stored row dictionaries to a consistent DataFrame for editing."""
    columns = ["name", "wattage", "quantity", "hours_per_day"]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


def get_slider_key(editor_version: int, idx: int, name: str, base_hours: float) -> str:
    """Build a stable Streamlit key for each What-If slider."""
    return f"sim_{editor_version}_{idx}_{name}_{base_hours}"


def read_proposed_hours(appliances: list, editor_version: int) -> list:
    """Read live slider values from session state so top KPIs update immediately."""
    values = []
    for idx, item in enumerate(appliances):
        key = get_slider_key(editor_version, idx, item.name, item.hours_per_day)
        raw_val = st.session_state.get(key, float(item.hours_per_day))
        values.append(float(raw_val))
    return values


# ---------------------------------------------------------------------------
# Welcome / Landing Page
# ---------------------------------------------------------------------------
def render_welcome_page() -> None:
    """Render the realistic solar-home welcome page, form card, and 3-step guide."""
    pause_col, _ = st.columns([1.4, 3.6])
    with pause_col:
        pause_motion = st.toggle(
            "Pause background motion",
            value=bool(st.session_state["pause_motion"]),
            help="Stops gentle hero zoom and sunlight animation.",
        )
        st.session_state["pause_motion"] = pause_motion

    hero_uri = load_hero_image_data_uri()
    paused_class = " ws-paused" if pause_motion else ""
    if hero_uri:
        media_html = (
            f'<div class="ws-hero-media" '
            f'style="background-image:url(\'{hero_uri}\');" aria-hidden="true"></div>'
        )
    else:
        # Static green-teal CSS fallback if the local image is unavailable
        media_html = ""

    st.markdown(
        f"""
        <div class="ws-cinema-hero{paused_class}">
            {media_html}
            <div class="ws-hero-sun" aria-hidden="true"></div>
            <div class="ws-hero-scrim" aria-hidden="true"></div>
            <div class="ws-hero-content">
                <div class="ws-brand-row">
                    <div>{LOGO_SVG}</div>
                    <div>
                        <div class="ws-brand-name">WattShift AI</div>
                        <div class="ws-brand-tag">Smart Electricity Savings Simulator</div>
                    </div>
                </div>
                <h1>Understand Your Energy. Save Your Money.</h1>
                <p>
                    Explore your household electricity usage, estimate savings and make
                    informed energy decisions with AI-powered insights.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    form_col, demo_col = st.columns([1.45, 1], gap="large", vertical_alignment="top")

    with form_col:
        with st.container(border=True):
            st.subheader("Set Up Your Home Profile")
            st.write("Enter your details below to open your personal electricity dashboard.")
            with st.form("home_profile_form", border=False):
                home_name = st.text_input(
                    "Your Name",
                    max_chars=80,
                    placeholder="For example: Anita Sharma",
                    help="Displayed at the top of your dashboard.",
                )
                home_address = st.text_input(
                    "Home Address",
                    max_chars=250,
                    placeholder="For example: 24 Green Park Road, Bengaluru",
                    help="Used only to label your dashboard during this session.",
                )
                continue_clicked = st.form_submit_button(
                    "Continue to Dashboard",
                    type="primary",
                    width="stretch",
                )

            if continue_clicked:
                if not home_name.strip() or not home_address.strip():
                    st.error("Please enter both your name and home address before continuing.")
                else:
                    st.session_state["home_profile"] = {
                        "name": home_name.strip(),
                        "address": home_address.strip(),
                        "is_demo": False,
                    }
                    st.rerun()

            st.markdown(
                '<div class="ws-privacy-note">'
                "<strong>Privacy note:</strong> Your name and home address stay only in "
                "this browser session. They are <strong>never</strong> stored in a database "
                "or sent to the Gemini AI API."
                "</div>",
                unsafe_allow_html=True,
            )

    with demo_col:
        with st.container(border=True):
            st.subheader("Quick Demo")
            st.write(
                "Explore WattShift AI immediately with 4 common household appliances — "
                "no personal details or API key required."
            )
            st.caption(
                "Try lowering the two 75W Ceiling Fans from 12 to 9 hrs/day to see "
                "13.50 kWh (₹108.00) saved over 30 days at ₹8/kWh."
            )
            if st.button("Explore with Sample Data", type="secondary", width="stretch"):
                st.session_state["home_profile"] = {
                    "name": "Demo Household",
                    "address": "Sample Home Profile (Demo Mode)",
                    "is_demo": True,
                }
                replace_appliance_rows(get_sample_appliances())
                st.rerun()

    st.write("")
    st.subheader("How It Works")
    st.caption("Three simple steps to understand your electricity bill and discover safe savings.")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown(
                '<span class="ws-step-badge">01</span>'
                '<div class="ws-card-title">Add Your Home</div>'
                '<p class="ws-card-body">Enter your home profile or explore the sample dashboard.</p>',
                unsafe_allow_html=True,
            )
    with c2:
        with st.container(border=True):
            st.markdown(
                '<span class="ws-step-badge">02</span>'
                '<div class="ws-card-title">Add Appliances</div>'
                '<p class="ws-card-body">Enter appliance names, wattage, quantity and daily usage hours.</p>',
                unsafe_allow_html=True,
            )
    with c3:
        with st.container(border=True):
            st.markdown(
                '<span class="ws-step-badge">03</span>'
                '<div class="ws-card-title">Discover Savings</div>'
                '<p class="ws-card-body">Compare usage scenarios and explore personalized AI explanations.</p>',
                unsafe_allow_html=True,
            )


def render_step_nav(has_appliances: bool, has_advice: bool) -> None:
    """Display a clear clickable step navigation bar across the dashboard."""
    def cls(done: bool, active: bool) -> str:
        if active:
            return "ws-pill ws-pill-active"
        if done:
            return "ws-pill ws-pill-done"
        return "ws-pill"

    st.markdown(
        f"""
        <div class="ws-nav-pills" role="navigation" aria-label="Dashboard sections">
            <a class="{cls(has_appliances, not has_appliances)}" href="#kpi-overview">Overview</a>
            <a class="{cls(has_appliances, False)}" href="#step-appliances">1. Appliances &amp; Rate</a>
            <a class="{cls(has_appliances, has_appliances and not has_advice)}" href="#step-simulator">2. What-If Simulator</a>
            <a class="{cls(has_advice, False)}" href="#step-advisor">3. AI Advisor</a>
            <a class="{cls(has_appliances, False)}" href="#step-impact">4. Environmental Impact</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# App entry point
# ---------------------------------------------------------------------------
init_session_state()

if st.session_state["home_profile"] is None:
    render_welcome_page()
    st.stop()

profile = st.session_state["home_profile"]
safe_name = html.escape(profile["name"])
safe_address = html.escape(profile["address"])
is_demo_profile = bool(profile.get("is_demo", False))

api_ready = is_api_configured()
active_model = get_model_name()

# Personalized profile bar (preserves appliance data when returning to edit profile)
prof_col, switch_col = st.columns([3.8, 1.3], vertical_alignment="center")
with prof_col:
    demo_pill = (
        ' &nbsp;<span class="ws-badge-demo" style="margin:0;">Demo Dashboard</span>'
        if is_demo_profile
        else ""
    )
    st.markdown(
        f"""
        <div class="ws-profile-bar">
            <p class="ws-profile-name">Welcome, {safe_name}{demo_pill}</p>
            <p class="ws-profile-addr">Home address: {safe_address} · Local session only (never sent to Gemini)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with switch_col:
    if st.button("Change Home Profile", width="stretch"):
        # Only reset the profile so user-entered appliance rows are preserved!
        st.session_state["home_profile"] = None
        st.rerun()

st.write("")

# Dashboard header + sample data buttons
h_col, sample_col, clear_col = st.columns([3.1, 1.45, 0.85], vertical_alignment="center")
with h_col:
    st.markdown(
        f"""
        <div class="ws-brand-row" style="margin-bottom:0.15rem;">
            <div>{LOGO_SVG}</div>
            <div>
                <div class="ws-dash-brand-name">WattShift AI Dashboard</div>
                <div class="ws-dash-brand-tag">Smart Electricity Savings Simulator</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with sample_col:
    if st.button("Load Sample Data", type="primary", width="stretch"):
        replace_appliance_rows(get_sample_appliances())
        st.session_state["extraction_messages"] = []
        st.session_state["extraction_error"] = None
        st.rerun()
with clear_col:
    if st.button("Clear All", width="stretch"):
        replace_appliance_rows([])
        st.session_state["extraction_messages"] = []
        st.session_state["extraction_error"] = None
        st.rerun()

if api_ready:
    st.info(
        f"**Gemini API configured** (`{active_model}`). Live connection is verified "
        "when you run appliance extraction or AI advice."
    )
else:
    st.info(
        "**Offline / Demo Mode** — no `GEMINI_API_KEY` found. Manual entry, Python "
        "calculations, the What-If Simulator, and clearly labeled offline demo advice all work."
    )

has_rows = len(st.session_state["appliance_rows"]) > 0
render_step_nav(has_appliances=has_rows, has_advice=st.session_state["advice"] is not None)

# ---------------------------------------------------------------------------
# Section 1: Appliances, Natural Language Input & Rate
# ---------------------------------------------------------------------------
st.markdown('<div id="step-appliances"></div>', unsafe_allow_html=True)
with st.container(border=True):
    st.header("1. Add Appliances & Electricity Rate")
    st.write(
        "Describe your appliances in simple English, or enter and edit them manually in "
        "the table below."
    )

    sample_prompt = (
        "I use two 75-watt fans for 12 hours daily and one 150-watt television for 5 hours daily."
    )
    st.markdown(
        f'<div class="ws-example-box"><strong>Example description:</strong> "{sample_prompt}"</div>',
        unsafe_allow_html=True,
    )

    user_description = st.text_area(
        "Describe your appliances",
        placeholder=sample_prompt,
        height=88,
        help="Include each appliance's wattage (W), quantity, and daily usage hours.",
    )

    ex_col, ex_hint = st.columns([1.6, 3], vertical_alignment="center")
    with ex_col:
        extract_clicked = st.button("Extract Appliances with Gemini", width="stretch")
    with ex_hint:
        st.caption(
            "WattShift AI never invents missing wattage or hours. Only this description is "
            "sent to Gemini — never your name or home address."
        )

    if extract_clicked:
        st.session_state["extraction_error"] = None
        st.session_state["extraction_messages"] = []
        if not user_description.strip():
            st.session_state["extraction_error"] = (
                "Please enter a description first, or click **Load Sample Data**."
            )
        elif not api_ready:
            st.session_state["extraction_error"] = (
                "Live extraction requires a `GEMINI_API_KEY`. Add it to `.env`, or click "
                "**Load Sample Data** and edit the table below."
            )
        else:
            with st.spinner("Reading your appliance description with Gemini..."):
                try:
                    # User profile details are intentionally never sent to Gemini.
                    result = extract_appliances_from_text(
                        user_text=user_description,
                        model_name=active_model,
                    )
                    extraction = result["extraction"]
                    missing_msgs = result["missing_messages"]
                    extracted_rows = [
                        {
                            "name": item.name,
                            "wattage": item.wattage,
                            "quantity": item.quantity,
                            "hours_per_day": item.hours_per_day,
                        }
                        for item in extraction.appliances
                    ]
                    if extracted_rows:
                        replace_appliance_rows(extracted_rows)
                    st.session_state["extraction_messages"] = missing_msgs
                    if not extracted_rows and not missing_msgs:
                        st.session_state["extraction_error"] = (
                            f"No appliances found. Try an example like: '{sample_prompt}'"
                        )
                    else:
                        st.rerun()
                except (AIServiceError, ValueError) as exc:
                    st.session_state["extraction_error"] = str(exc)

    if st.session_state["extraction_error"]:
        st.error(st.session_state["extraction_error"])
    if st.session_state["extraction_messages"]:
        st.warning("Some details were missing. Please fill them in using the editable table below:")
        for msg in st.session_state["extraction_messages"]:
            st.markdown(f"- {msg}")

    st.subheader("Editable Appliance Table")
    st.caption(
        "Check your appliance label for **Wattage (W)** (for example: Ceiling Fan 75 W, "
        "LED TV 150 W) and enter daily usage between **0 and 24 hours**. Use **+** to add rows."
    )

    editor_key = f"appliance_editor_{st.session_state['editor_version']}"
    edited_df = st.data_editor(
        rows_to_dataframe(st.session_state["appliance_rows"]),
        key=editor_key,
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        column_config={
            "name": st.column_config.TextColumn(
                "Appliance Name",
                help="For example: Ceiling Fan, LED TV, LED Tube Light",
                required=False,
            ),
            "wattage": st.column_config.NumberColumn(
                "Wattage (W)",
                help="Power rating shown on the appliance label (0 or higher).",
                format="%.1f",
                required=False,
            ),
            "quantity": st.column_config.NumberColumn(
                "Quantity",
                help="How many identical units you use (whole number, 1 or higher).",
                format="%d",
                required=False,
            ),
            "hours_per_day": st.column_config.NumberColumn(
                "Hours / Day",
                help="Daily usage duration between 0 and 24 hours.",
                format="%.1f",
                required=False,
            ),
        },
    )

    appliances, table_errors = parse_dataframe_to_appliances(edited_df)
    if table_errors:
        st.error("Please fix the following table entries before calculating:")
        for err in table_errors:
            st.markdown(f"- {err}")

    rate_col, cur_col, note_col = st.columns([1.4, 0.85, 2.75], vertical_alignment="center")
    with rate_col:
        raw_rate = st.number_input(
            "Electricity rate (per kWh)",
            value=8.00,
            step=0.50,
            format="%.2f",
            help="Enter your electricity rate from your bill (cost per unit / kWh).",
        )
    with cur_col:
        currency = st.selectbox("Currency", options=["₹", "$", "€", "£"], index=0)
    with note_col:
        st.caption(
            f"**Assumptions:** Enter your electricity rate from your bill. All estimates are "
            f"calculated in Python using a fixed **{DAYS_PER_MONTH}-day month** and a "
            "**flat rate per kWh**."
        )

    rate_error = None
    validated_rate = None
    try:
        validated_rate = validate_rate(raw_rate)
    except ValueError as exc:
        rate_error = str(exc)
        st.error(rate_error)

if not appliances:
    st.info(
        "Next step: Add at least one valid appliance above — or click **Load Sample Data** "
        "— to view your summary cards, chart, and What-If Simulator."
    )
    st.stop()

if rate_error is not None or validated_rate is None:
    st.warning("Enter a valid non-negative electricity rate above to calculate costs.")
    st.stop()

# Pre-compute summary & live simulation so top KPI cards stay immediately in sync
summary = summarize_consumption(appliances, validated_rate)
current_proposed_hours = read_proposed_hours(appliances, st.session_state["editor_version"])
live_sim = simulate_what_if(appliances, current_proposed_hours, validated_rate)

orig_kwh = float(live_sim["original_monthly_kwh"])
orig_cost = float(live_sim["original_monthly_cost"])
saved_kwh = float(live_sim["monthly_kwh_savings"])
saved_cost = float(live_sim["monthly_cost_savings"])
new_kwh = float(live_sim["new_monthly_kwh"])
pct_change = live_sim["percentage_change"]
status = str(live_sim["status"])

# ---------------------------------------------------------------------------
# Prominent Dashboard Summary Cards
# ---------------------------------------------------------------------------
st.markdown('<div id="kpi-overview"></div>', unsafe_allow_html=True)
st.subheader("Monthly Overview (Estimated)")

k1, k2, k3, k4 = st.columns(4, gap="medium")
k1.metric("Monthly Electricity Consumption", f"{orig_kwh:.2f} kWh")
k2.metric("Estimated Monthly Cost", f"{currency}{orig_cost:.2f}")
k3.metric(
    "Potential Electricity Savings" if saved_kwh >= 0 else "Extra Electricity Used",
    f"{abs(saved_kwh):.2f} kWh",
)
k4.metric(
    "Potential Money Savings" if saved_cost >= 0 else "Extra Monthly Cost",
    f"{currency}{abs(saved_cost):.2f}",
)

sub_a, sub_b, sub_c = st.columns(3)
sub_a.caption(f"**Daily usage:** {summary['total_daily_kwh']:.2f} kWh/day")
sub_b.caption(
    f"**Highest consumer:** {summary['highest_consuming_appliance']} "
    f"({summary['highest_consuming_monthly_kwh']:.2f} kWh/mo)"
)
sub_c.caption("**Estimate basis:** 30-day month · flat rate")

# Appliance Consumption Chart
with st.container(border=True):
    st.subheader("Appliance Consumption Comparison (Monthly kWh)")
    st.caption("Compare estimated monthly electricity use for each appliance.")
    usage_rows = [
        {
            "Appliance": item.name,
            "Monthly kWh": round(
                calculate_monthly_kwh(
                    calculate_daily_kwh(item.wattage, item.quantity, item.hours_per_day)
                ),
                2,
            ),
        }
        for item in appliances
    ]
    usage_df = pd.DataFrame(usage_rows, columns=["Appliance", "Monthly kWh"])
    st.bar_chart(usage_df, x="Appliance", y="Monthly kWh", color="#0D9488")

    with st.expander("View detailed calculation table & Python formulas"):
        st.dataframe(summary["breakdown"], width="stretch", hide_index=True)
        st.caption(
            "Formulas: `Daily kWh = (Wattage × Quantity × Hours per day) ÷ 1000` | "
            f"`Monthly kWh = Daily kWh × {DAYS_PER_MONTH}` | "
            "`Estimated Monthly Cost = Monthly kWh × Flat Rate`"
        )

# ---------------------------------------------------------------------------
# Section 2: What-If Simulator (Main Interactive Feature)
# ---------------------------------------------------------------------------
st.markdown('<div id="step-simulator"></div>', unsafe_allow_html=True)
with st.container(border=True):
    st.header("2. What-If Savings Simulator")
    st.write(
        "Move any slider below to change daily usage hours and immediately see updated "
        "electricity, cost, and savings estimates."
    )

    proposed_hours = []
    for idx, item in enumerate(appliances):
        label_col, slider_col = st.columns([1.8, 3.2], vertical_alignment="center")
        with label_col:
            st.markdown(
                f"**{item.name}**  \n"
                f"{item.quantity} × {item.wattage:g}W · Currently **{item.hours_per_day:g} hrs/day**"
            )
        with slider_col:
            s_key = get_slider_key(
                st.session_state["editor_version"], idx, item.name, item.hours_per_day
            )
            new_hours = st.slider(
                label=f"Proposed daily hours for {item.name}",
                min_value=0.0,
                max_value=24.0,
                value=float(item.hours_per_day),
                step=0.5,
                format="%g hrs/day",
                key=s_key,
                label_visibility="collapsed",
            )
            proposed_hours.append(new_hours)

    simulation = simulate_what_if(appliances, proposed_hours, validated_rate)
    orig_kwh = float(simulation["original_monthly_kwh"])
    new_kwh = float(simulation["new_monthly_kwh"])
    saved_kwh = float(simulation["monthly_kwh_savings"])
    saved_cost = float(simulation["monthly_cost_savings"])
    pct_change = simulation["percentage_change"]
    status = str(simulation["status"])

    if status == "savings":
        st.success(
            f"Estimated savings: **{saved_kwh:.2f} kWh** and "
            f"**{currency}{saved_cost:.2f}** per 30-day month ({pct_change:+.2f}%)."
        )
    elif status == "increase":
        st.warning(
            f"Estimated increase: **+{abs(saved_kwh):.2f} kWh** and "
            f"**+{currency}{abs(saved_cost):.2f}** per 30-day month "
            f"({'N/A — original was 0 kWh' if pct_change is None else f'{pct_change:+.2f}%'})."
        )
    else:
        st.info(
            "No change yet — proposed usage matches your current estimate of "
            f"**{orig_kwh:.2f} kWh**. Try lowering Ceiling Fan from 12 to 9 hrs/day."
        )

    b1, b2, b3 = st.columns(3, gap="medium")
    b1.metric("Original Monthly", f"{orig_kwh:.2f} kWh")
    b2.metric("New Monthly", f"{new_kwh:.2f} kWh")
    b3.metric(
        "Percentage Change",
        "N/A (0 base)" if pct_change is None else f"{pct_change:+.2f}%",
    )

    st.subheader("Before vs. After Monthly Consumption (kWh)")
    st.bar_chart(
        simulation["comparison_df"],
        x="Appliance",
        y=["Current (kWh/month)", "Proposed (kWh/month)"],
        color=["#99F6E4", "#166534"],
        stack=False,
    )

# ---------------------------------------------------------------------------
# Section 3: WattShift AI Advisor
# ---------------------------------------------------------------------------
st.markdown('<div id="step-advisor"></div>', unsafe_allow_html=True)
with st.container(border=True):
    st.header("3. WattShift AI Advisor")
    if api_ready:
        st.markdown(
            f'<span class="ws-badge-live">Gemini Key Configured · Model: {html.escape(active_model)}</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="ws-badge-demo">Offline Mode — Live Gemini Key Not Configured</span>',
            unsafe_allow_html=True,
        )

    st.write(
        "Get a plain-English explanation of your Python-calculated estimates and up to "
        "three practical, comfort-safe suggestions. Your name and address are never sent to Gemini."
    )

    btn_live, btn_demo = st.columns(2, gap="medium")
    with btn_live:
        live_advice_clicked = st.button(
            "Explain My Results with Gemini",
            type="primary",
            width="stretch",
        )
    with btn_demo:
        demo_advice_clicked = st.button(
            "Show Demo Explanation (Offline)",
            width="stretch",
        )

    if live_advice_clicked:
        st.session_state["advice_error"] = None
        if not api_ready:
            st.session_state["advice_error"] = (
                "Live AI advice requires a `GEMINI_API_KEY`. Add it to your `.env` file, "
                "or click **Show Demo Explanation (Offline)** to view a labeled sample."
            )
        else:
            with st.spinner("Generating personalized advice with Gemini..."):
                try:
                    # User profile details are intentionally never sent to Gemini.
                    advice_obj = generate_savings_advice(
                        appliances=appliances,
                        simulation_result=simulation,
                        currency_symbol=currency,
                        model_name=active_model,
                    )
                    st.session_state["advice"] = advice_obj
                    st.session_state["advice_is_demo"] = False
                except (AIServiceError, ValueError) as exc:
                    st.session_state["advice_error"] = str(exc)

    if demo_advice_clicked:
        st.session_state["advice_error"] = None
        st.session_state["advice"] = build_demo_advice(
            simulation_result=simulation,
            highest_appliance=str(summary["highest_consuming_appliance"]),
            currency_symbol=currency,
        )
        st.session_state["advice_is_demo"] = True

    if st.session_state["advice_error"]:
        st.error(st.session_state["advice_error"])

    if st.session_state["advice"] is not None:
        advice_data = st.session_state["advice"]
        st.divider()
        if st.session_state["advice_is_demo"]:
            st.markdown(
                '<span class="ws-badge-demo">Demo Content — Offline Sample Explanation</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="ws-badge-live">Generated Live by Gemini API</span>',
                unsafe_allow_html=True,
            )
        st.write(advice_data.summary)
        st.subheader("Practical Suggestions (Up to 3)")
        for idx, tip in enumerate(advice_data.suggestions, start=1):
            st.markdown(f"**{idx}.** {tip}")
        st.caption(advice_data.environmental_note)

# ---------------------------------------------------------------------------
# Section 4: Environmental Impact Summary (No invented CO₂ figures)
# ---------------------------------------------------------------------------
st.markdown('<div id="step-impact"></div>', unsafe_allow_html=True)
with st.container(border=True):
    st.header("4. Environmental Impact Summary")
    e1, e2 = st.columns([1.1, 2.4], vertical_alignment="center")
    with e1:
        if status == "savings":
            st.metric("Monthly Energy Saved", f"{saved_kwh:.2f} kWh")
        elif status == "increase":
            st.metric("Extra Monthly Energy", f"{abs(saved_kwh):.2f} kWh")
        else:
            st.metric("Monthly Energy Change", "0.00 kWh")
    with e2:
        if status == "savings":
            st.write(
                f"Lowering unnecessary runtime reduces estimated electricity demand by "
                f"**{saved_kwh:.2f} kWh per month**, helping reduce demand for electricity generation."
            )
        elif status == "increase":
            st.write(
                f"This scenario raises estimated electricity demand by "
                f"**{abs(saved_kwh):.2f} kWh per month**, requiring additional electricity generation."
            )
        else:
            st.write(
                "Adjust appliance usage hours in the What-If Simulator above to see potential "
                "monthly electricity savings in kWh."
            )
        st.caption(
            "**Note on carbon emissions:** WattShift AI intentionally leaves out CO₂ estimates "
            "unless a documented, region-specific grid emission factor is supplied."
        )
