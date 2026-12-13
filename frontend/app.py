"""Streamlit frontend: a short step-by-step questionnaire, then the risk estimate.

    uv run streamlit run frontend/app.py

The input pages come from SECTIONS. On the results page the app sends ONE request
to POST /predict/batch with the profile plus one variant per "quick win".
"""

import os
from pathlib import Path

import requests
import streamlit as st

from smart_phone_addiction_app.config import CATEGORIES, FEATURE_COLS, NUMERIC_RANGES

API_URL = os.getenv("API_URL", "http://localhost:8000")
FRONTEND = Path(__file__).parent
CSS = (FRONTEND / "style.css").read_text()

SECTIONS = {  # one input page per entry: title -> columns
    "🙋 About you": ["age", "gender", "stress_level", "academic_work_impact"],
    "📱 Screen time": ["daily_screen_time_hours", "weekend_screen_time",
                      "social_media_hours", "gaming_hours", "work_study_hours"],
    "🔔 Habits & rest": ["notifications_per_day", "app_opens_per_day", "sleep_hours"],
}
STEPS = [*SECTIONS, "📊 Your results"]
LABELS = {
    "daily_screen_time_hours": "Weekday screen time (h)",
    "weekend_screen_time": "Weekend screen time (h)",
    "social_media_hours": "Social media (h)",
    "gaming_hours": "Gaming (h)",
    "work_study_hours": "Work / study on phone (h)",
    "sleep_hours": "Sleep (h)",
    "academic_work_impact": "Phone affects school or work?",
}
QUICK_WINS = {  # column -> (change to test, description)
    "daily_screen_time_hours": (-1, "📵 1 h less screen time"),
    "social_media_hours": (-1, "💬 1 h less social media"),
    "gaming_hours": (-1, "🎮 1 h less gaming"),
    "notifications_per_day": (-50, "🔕 50 fewer notifications"),
    "sleep_hours": (+1, "😴 1 h more sleep"),
}
RISK_BANDS = [  # (upper bound, name, CSS colour, message)
    (0.4, "Low risk", "var(--good)", "Your habits look balanced. Keep it up!"),
    (0.7, "Moderate risk", "var(--warn)", "Some habits are worth watching."),
    (1.01, "High risk", "var(--bad)", "Your profile looks like people who report phone addiction."),
]
DEFAULTS = ({c: float(d) for c, (_, _, d) in NUMERIC_RANGES.items()}
            | {c: levels[0] for c, levels in CATEGORIES.items()})
MIN_GAIN = 0.001  # hide quick wins smaller than 0.1 percentage points


def label(column: str) -> str:
    return LABELS.get(column, column.replace("_", " ").capitalize())


def input_widget(column: str) -> None:
    """Widgets store their value in st.session_state[column]."""
    if column in CATEGORIES:
        st.pills(label(column), CATEGORIES[column], key=column)
        return
    lo, hi, _ = NUMERIC_RANGES[column]
    whole = all(float(v).is_integer() for v in NUMERIC_RANGES[column])
    st.slider(label(column), float(lo), float(hi), key=column,
              step=1.0 if whole else 0.1, format="%.0f" if whole else "%.1f")


def with_change(values: dict, column: str, change: float) -> dict:
    """Copy of `values` with one column changed, kept inside its allowed range."""
    lo, hi, _ = NUMERIC_RANGES[column]
    return {**values, column: min(max(values[column] + change, lo), hi)}


@st.cache_data(show_spinner=False)
def predict(points: list[dict]) -> list[float]:
    response = requests.post(f"{API_URL}/predict/batch", json=points, timeout=10)
    response.raise_for_status()
    return [r["probability"] for r in response.json()]


def go(delta: int) -> None:
    st.session_state.step += delta


def start_over() -> None:
    st.session_state.update(DEFAULTS, step=0)


def nav_buttons(back: tuple, forward: tuple) -> None:
    """Back on the left, forward (primary) on the right. Each is (label, callback, args)."""
    with st.container(horizontal=True, horizontal_alignment="distribute"):
        st.button(back[0], on_click=back[1], args=back[2], disabled=back[1] is None)
        st.button(forward[0], on_click=forward[1], args=forward[2], type="primary")


def risk_card(probability: float) -> None:
    _, name, colour, message = next(band for band in RISK_BANDS if probability < band[0])
    st.html(f"""<div class="card">
      <div class="label">Your addiction risk</div>
      <div class="pct" style="color:{colour}">{probability:.0%}</div>
      <div class="band" style="color:{colour}">{name}</div>
      <div class="meter"><div class="marker" style="left:{probability * 100:.1f}%"></div></div>
      <div class="scale"><span>Low</span><span>Moderate</span><span>High</span></div>
      <p>{message}</p>
    </div>""")


def quick_wins(base: float, results: dict[str, float]) -> None:
    st.markdown("##### ⚡ Quick wins")
    helpful = sorted((p, text) for text, p in results.items() if p < base - MIN_GAIN)
    if not helpful:
        st.caption("No single small change moves your risk much here.")
        return
    st.html("".join(f'<div class="win"><span>{text}</span><b>{(p - base) * 100:+.1f} pts</b></div>'
                    for p, text in helpful))


def input_page(step: int) -> None:
    title, columns = list(SECTIONS.items())[step]
    with st.container(key="inputs"):
        st.subheader(title)
        left, right = st.columns(2, gap="large")
        for i, column in enumerate(columns):
            with left if i % 2 == 0 else right:
                input_widget(column)
    last = step == len(SECTIONS) - 1
    nav_buttons(("← Back", go if step else None, (-1,)),
                ("See my results →" if last else "Continue →", go, (1,)))


def results_page() -> None:
    values = {c: st.session_state[c] for c in FEATURE_COLS}
    variants = {text: with_change(values, c, change) for c, (change, text) in QUICK_WINS.items()}
    try:
        base, *variant_probs = predict([values, *variants.values()])
    except requests.RequestException as error:
        st.error(f"Could not reach the prediction API at {API_URL}. Is it running? ({error})")
    else:
        left, right = st.columns(2, gap="medium")
        with left:
            risk_card(base)
        with right:
            quick_wins(base, dict(zip(variants, variant_probs)))
    nav_buttons(("← Edit answers", go, (-1,)), ("↺ Start over", start_over, ()))


# ---------------------------------------------------------------- page
st.set_page_config(page_title="Smartphone Addiction Predictor", page_icon="📱", layout="wide")
st.session_state.setdefault("step", 0)
for column, default in DEFAULTS.items():
    # Re-assigning keeps answers while their page is hidden (Streamlit drops unrendered widget state).
    st.session_state[column] = st.session_state.get(column, default)

st.html(f"<style>{CSS}</style>")
intro, main = st.columns([1, 1.35], gap="large")
with intro:
    st.html("""<div class="hero">
      <div class="eyebrow">Smartphone addiction check</div>
      <h1>Is your phone using <span>you</span>?</h1>
      <p>Three quick steps to find your smartphone-addiction risk, and the habits that would lower it.</p>
    </div>""")
with main:
    step = st.session_state.step
    st.progress((step + 1) / len(STEPS), text=f"Step {step + 1} of {len(STEPS)} · {STEPS[step]}")
    if step < len(SECTIONS):
        input_page(step)
    else:
        results_page()

st.divider()
st.subheader("Questions")
FAQ = {
    "Is this a medical diagnosis?": "No. It is a statistical estimate from a machine-learning model, "
                                    "for reflection and education only.",
    "How are quick wins calculated?": "The model scores your profile again with one habit changed and "
                                      "shows how much your risk would drop.",
    "Is my data stored?": "No. Your answers are sent to the prediction API and are not saved.",
}
for col, (question, answer) in zip(st.columns(len(FAQ)), FAQ.items()):
    with col.expander(question):
        st.write(answer)
st.caption("Built with scikit-learn, FastAPI and Streamlit · For educational purposes only.")
