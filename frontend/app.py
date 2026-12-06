"""Streamlit frontend: live, interactive risk estimates served by the API.

    uv run streamlit run frontend/app.py

Every change triggers ONE call to POST /predict/batch, which scores the current
profile plus the "quick wins" and "what-if" variants together.
Colours and fonts live in .streamlit/config.toml; CSS below only styles custom HTML.
"""

import json
import os

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

from smart_phone_addiction_app.config import (
    CATEGORIES, FEATURE_COLS, METRICS_PATH, NUMERIC_COLS, NUMERIC_RANGES,
)

API_URL = os.getenv("API_URL", "http://localhost:8000")
PRIMARY = "#8B7BFF"  # keep in sync with primaryColor in .streamlit/config.toml

# ---------------------------------------------------------------- presentation config
SECTIONS = {  # input tab -> columns
    "🙋 About you": ["age", "gender", "stress_level", "academic_work_impact"],
    "📱 Screen time": ["daily_screen_time_hours", "weekend_screen_time",
                      "social_media_hours", "gaming_hours", "work_study_hours"],
    "🔔 Habits & rest": ["notifications_per_day", "app_opens_per_day", "sleep_hours"],
}
LABELS = {
    "daily_screen_time_hours": "Weekday screen time (h)",
    "weekend_screen_time": "Weekend screen time (h)",
    "social_media_hours": "Social media (h)",
    "gaming_hours": "Gaming (h)",
    "work_study_hours": "Work / study on phone (h)",
    "sleep_hours": "Sleep (h)",
    "academic_work_impact": "Phone affects school or work?",
}
PRESETS = {  # one-click starting profiles; unspecified columns use the defaults
    "🙂 Typical user": {},
    "🌙 Night scroller": {"daily_screen_time_hours": 11, "weekend_screen_time": 14,
                         "social_media_hours": 5.5, "notifications_per_day": 230,
                         "app_opens_per_day": 160, "sleep_hours": 5, "stress_level": "High",
                         "academic_work_impact": "Yes"},
    "🎮 Gamer": {"daily_screen_time_hours": 9, "weekend_screen_time": 13, "gaming_hours": 3.8,
                "social_media_hours": 1.5, "sleep_hours": 6, "stress_level": "Medium"},
    "🧘 Digital minimalist": {"daily_screen_time_hours": 2.5, "weekend_screen_time": 3.5,
                             "social_media_hours": 0.5, "gaming_hours": 0.2,
                             "notifications_per_day": 40, "app_opens_per_day": 30,
                             "sleep_hours": 8.5},
}
LEVERS = {  # "quick wins": column -> (change, description)
    "daily_screen_time_hours": (-1, "📵 1 h less screen time"),
    "social_media_hours": (-1, "💬 1 h less social media"),
    "gaming_hours": (-1, "🎮 1 h less gaming"),
    "notifications_per_day": (-50, "🔕 50 fewer notifications"),
    "sleep_hours": (+1, "😴 1 h more sleep"),
}
COMPARE = {  # "you vs typical" tiles: column -> higher is worse?
    "daily_screen_time_hours": True,
    "social_media_hours": True,
    "notifications_per_day": True,
    "sleep_hours": False,
}
RISK_BANDS = [  # (upper bound, name, colour, message)
    (0.4, "Low risk", "var(--good)", "Your habits look balanced. Keep it up!"),
    (0.7, "Moderate risk", "var(--warn)", "Some habits are worth watching. Small changes go a long way."),
    (1.01, "High risk", "var(--bad)", "Your profile looks like people who report phone addiction."),
]
DEFAULTS = ({c: float(d) for c, (_, _, d) in NUMERIC_RANGES.items()}
            | {c: levels[0] for c, levels in CATEGORIES.items()})
SWEEP_POINTS = 25
MIN_GAIN = 0.001  # hide quick wins smaller than 0.1 percentage points

CSS = """
<style>
:root {
  --accent: #8B7BFF; --accent-2: #FF5FA2; --teal: #2DD4BF;
  --text: #ECEBFF; --muted: #A6A1C9; --bg: #0B0A1A;
  --surface: rgba(24, 21, 54, .55); --border: rgba(255, 255, 255, .10);
  --good: #32D583; --warn: #FDB022; --bad: #FF5B5B;
}

/* ---------- animated aurora background ---------- */
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(rgba(255,255,255,.05) 1px, transparent 1px) 0 0 / 28px 28px,
    var(--bg);
}
[data-testid="stAppViewContainer"]::before {
  content: ""; position: fixed; inset: -20%; z-index: 0; pointer-events: none;
  background:
    radial-gradient(40% 35% at 20% 15%, rgba(139,123,255,.35), transparent 70%),
    radial-gradient(35% 30% at 85% 10%, rgba(255,95,162,.25), transparent 70%),
    radial-gradient(45% 40% at 70% 85%, rgba(45,212,191,.18), transparent 70%);
  filter: blur(40px);
  animation: aurora 22s ease-in-out infinite alternate;
}
@keyframes aurora {
  0%   {transform: translate(0, 0) rotate(0deg) scale(1);}
  50%  {transform: translate(4%, -3%) rotate(8deg) scale(1.08);}
  100% {transform: translate(-4%, 3%) rotate(-6deg) scale(1);}
}
[data-testid="stMain"] {position: relative; z-index: 1;}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1180px; padding-top: 2rem;}

/* ---------- glass surfaces ---------- */
.card, .win, .step, .st-key-inputs, [data-testid="stMetric"], [data-testid="stExpander"] details {
  background: var(--surface); border: 1px solid var(--border);
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
}

/* ---------- hero ---------- */
.hero {text-align: center; padding: 1.5rem 1rem 1rem;}
.hero .eyebrow {display: inline-block; padding: .3rem .9rem; border-radius: 999px;
  background: rgba(139,123,255,.15); border: 1px solid rgba(139,123,255,.35);
  color: #C9C1FF; font-weight: 600; font-size: .85rem;}
.hero h1 {font-size: 3.4rem; line-height: 1.05; margin: 1rem 0 .6rem; font-weight: 700; color: var(--text);}
.hero h1 span {background: linear-gradient(90deg, var(--accent), var(--accent-2), var(--teal));
  background-size: 200% auto; animation: shine 6s linear infinite;
  -webkit-background-clip: text; background-clip: text; color: transparent;}
@keyframes shine {to {background-position: 200% center;}}
.hero p {color: var(--muted); font-size: 1.15rem; max-width: 600px; margin: 0 auto;}
.stats {display: flex; justify-content: center; gap: 2.5rem; margin-top: 1.4rem;}
.stats b {display: block; font-size: 1.5rem; font-family: 'Space Grotesk', sans-serif; color: var(--text);}
.stats small {color: var(--muted);}

/* ---------- result card ---------- */
.card {border-radius: 1.25rem; padding: 1.6rem; text-align: center;
  box-shadow: 0 20px 50px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.06);}
.card .label {color: var(--muted); font-weight: 600; font-size: .85rem; letter-spacing: .08em;
  text-transform: uppercase;}
.card .pct {font-size: 4.4rem; font-weight: 700; font-family: 'Space Grotesk', sans-serif;
  line-height: 1.05; transition: color .3s; text-shadow: 0 0 32px currentColor;}
.card .band {font-size: 1.25rem; font-weight: 600;}
.card p {color: var(--muted); margin: .8rem 0 0;}
.meter {position: relative; height: 10px; border-radius: 999px; margin: 1.2rem 0 .4rem;
  background: linear-gradient(90deg, var(--good) 0%, var(--good) 30%, var(--warn) 50%,
                                     var(--warn) 62%, var(--bad) 78%);
  box-shadow: 0 0 18px rgba(139,123,255,.25);}
.marker {position: absolute; top: -6px; width: 22px; height: 22px; margin-left: -11px;
  border-radius: 50%; background: var(--text); border: 4px solid var(--bg);
  box-shadow: 0 0 0 2px var(--text), 0 0 16px rgba(255,255,255,.6); transition: left .4s ease;}
.scale {display: flex; font-size: .78rem; color: var(--muted);}
.scale span:nth-child(1) {width: 40%;} .scale span:nth-child(2) {width: 30%;}
.change {display: inline-block; margin-top: .9rem; padding: .25rem .75rem; border-radius: 999px;
  font-size: .85rem; font-weight: 600;}
.change.up {background: rgba(255,91,91,.15); color: var(--bad);}
.change.down {background: rgba(50,213,131,.15); color: var(--good);}

/* ---------- quick wins & inputs ---------- */
.wins {margin-top: .3rem;}
.win {display: flex; justify-content: space-between; align-items: center; padding: .65rem .9rem;
  border-radius: .8rem; margin-bottom: .45rem; color: var(--text); transition: transform .15s, border-color .15s;}
.win:hover {transform: translateX(4px); border-color: rgba(139,123,255,.5);}
.win b {font-family: 'Space Grotesk', sans-serif; color: var(--good);}
.st-key-inputs {border-radius: 1.25rem; padding: .5rem 1.4rem 1rem;}
@media (max-width: 640px) {.hero h1 {font-size: 2.4rem;}}
</style>
"""


# ---------------------------------------------------------------- helpers
def label(column: str) -> str:
    return LABELS.get(column, column.replace("_", " ").capitalize())


def clip(column: str, value: float) -> float:
    lo, hi, _ = NUMERIC_RANGES[column]
    return float(min(max(value, lo), hi))


def risk_band(probability: float) -> tuple:
    return next(band for band in RISK_BANDS if probability < band[0])


def model_report() -> dict:
    return json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}


@st.cache_data(show_spinner=False, ttl=600)
def predict_many(points: list[dict]) -> list[float]:
    response = requests.post(f"{API_URL}/predict/batch", json=points, timeout=10)
    response.raise_for_status()
    return [r["probability"] for r in response.json()]


# ---------------------------------------------------------------- state callbacks
def apply_preset() -> None:
    if name := st.session_state.preset:
        preset = {c: v if c in CATEGORIES else float(v) for c, v in PRESETS[name].items()}
        st.session_state.update(DEFAULTS | preset)


def clear_preset() -> None:
    st.session_state.preset = None


# ---------------------------------------------------------------- UI pieces
def hero(report: dict) -> None:
    scores = report.get("test_metrics", {})
    stats = "".join(
        f"<div><b>{value}</b><small>{name}</small></div>"
        for value, name in [
            ("690k+", "profiles learned from"),
            (f"{scores['roc_auc']:.2f}" if scores else "–", "ROC AUC"),
            (f"{scores['accuracy']:.0%}" if scores else "–", "accuracy"),
        ]
    )
    st.html(f"""{CSS}
    <div class="hero">
      <span class="eyebrow">📱 Smartphone Addiction Predictor</span>
      <h1>Your screen time.<br><span>Predicted.</span></h1>
      <p>Move the sliders and watch your risk update instantly. Then find the habits
         that would make the biggest difference.</p>
      <div class="stats">{stats}</div>
    </div>""")


def input_widget(column: str) -> None:
    """Widgets are bound to st.session_state[column]; presets write to the same keys."""
    if column in CATEGORIES:
        st.pills(label(column), CATEGORIES[column], key=column, on_change=clear_preset)
        return
    lo, hi, _ = NUMERIC_RANGES[column]
    whole = all(float(v).is_integer() for v in NUMERIC_RANGES[column])
    st.slider(label(column), float(lo), float(hi), step=1.0 if whole else 0.1,
              format="%.0f" if whole else "%.1f", key=column, on_change=clear_preset)


def result_card(probability: float, previous: float | None) -> None:
    _, name, colour, message = risk_band(probability)
    change = ""
    if previous is not None:
        up = probability > previous
        change = (f'<div class="change {"up" if up else "down"}">{"▲" if up else "▼"} '
                  f'{abs(probability - previous) * 100:.1f} pts since your last change</div>')
    st.html(f"""<div class="card">
      <div class="label">Your addiction risk</div>
      <div class="pct" style="color:{colour}">{probability:.0%}</div>
      <div class="band" style="color:{colour}">{name}</div>
      <div class="meter"><div class="marker" style="left:{probability * 100:.1f}%"></div></div>
      <div class="scale"><span>Low</span><span>Moderate</span><span>High</span></div>
      <p>{message}</p>{change}
    </div>""")


def quick_wins(base: float, wins: dict[str, float]) -> None:
    """List the one-step habit changes that would lower the risk, biggest drop first."""
    st.markdown("##### ⚡ Quick wins")
    helpful = sorted((item for item in wins.items() if item[1] < base - MIN_GAIN), key=lambda item: item[1])
    if not helpful:
        st.caption("No single small change moves your risk much here. Try the what-if explorer below.")
        return
    rows = "".join(
        f'<div class="win"><span>{text}</span><b>{(p - base) * 100:+.1f} pts</b></div>'
        for text, p in helpful
    )
    st.html(f'<div class="wins">{rows}</div>')


def whatif_chart(column: str, grid: np.ndarray, probs: list[float], current: float, base: float):
    x = alt.X("value:Q", title=label(column), scale=alt.Scale(domain=[grid[0], grid[-1]], nice=False))
    y = alt.Y("risk:Q", title="Addiction risk", scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format="%"))
    tooltip = [alt.Tooltip("value:Q", title=label(column), format=".1f"),
               alt.Tooltip("risk:Q", title="Risk", format=".1%")]
    curve = pd.DataFrame({"value": grid, "risk": probs})
    you = pd.DataFrame({"value": [current], "risk": [base]})
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["value"], empty=False)

    area = alt.Chart(curve).mark_area(
        line={"color": PRIMARY, "strokeWidth": 3},
        color=alt.Gradient(gradient="linear", x1=1, x2=1, y1=1, y2=0,
                           stops=[alt.GradientStop(color="rgba(139,123,255,0)", offset=0),
                                  alt.GradientStop(color="rgba(139,123,255,.45)", offset=1)]),
        interpolate="monotone",
    ).encode(x, y)
    points = alt.Chart(curve).mark_circle(size=90, color=PRIMARY).encode(
        x, y, tooltip=tooltip, opacity=alt.condition(hover, alt.value(1), alt.value(0)),
    ).add_params(hover)
    threshold = alt.Chart(pd.DataFrame({"risk": [0.5]})).mark_rule(
        strokeDash=[5, 5], color="#6E6A90").encode(y="risk:Q")
    marker = alt.Chart(you).mark_point(size=260, filled=True, color="#FF5FA2",
                                       stroke="#0B0A1A", strokeWidth=3).encode(x, y, tooltip=tooltip)
    label_you = alt.Chart(you).mark_text(dy=-20, fontWeight="bold", color="#FF5FA2").encode(
        x, y, text=alt.value("You"))
    st.altair_chart((area + threshold + points + marker + label_you).properties(height=340, background="transparent"),
                    use_container_width=True)


def compare_tiles(values: dict) -> None:
    for col, column in zip(st.columns(len(COMPARE)), COMPARE):
        typical = NUMERIC_RANGES[column][2]
        col.metric(label(column), f"{values[column]:g}", f"{values[column] - typical:+.1f} vs typical",
                   delta_color="inverse" if COMPARE[column] else "normal", border=True)


def faq(report: dict) -> None:
    st.subheader("Questions")
    scores = report.get("test_metrics")
    for question, answer in {
        "Is this a medical diagnosis?":
            "No. It is a statistical estimate from a machine-learning model, meant for reflection "
            "and education. Talk to a professional if your phone use worries you.",
        "What is the prediction based on?":
            "A gradient-boosting model trained on the Kaggle Playground S6E8 dataset of 690k+ "
            "profiles, using your screen time, habits, sleep, stress and engineered features.",
        "How accurate is it?":
            f"On held-out data it scores ROC AUC {scores['roc_auc']:.3f} and accuracy "
            f"{scores['accuracy']:.1%}." if scores else "Train the model first to see its scores.",
        "Is my data stored?":
            "No. Your answers are sent to the prediction API and are not saved.",
    }.items():
        with st.expander(question):
            st.write(answer)


# ---------------------------------------------------------------- page
st.set_page_config(page_title="Smartphone Addiction Predictor", page_icon="📱", layout="wide")
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)
st.session_state.setdefault("history", [])

report = model_report()
hero(report)
st.pills("✨ Start from a profile", list(PRESETS), key="preset", on_change=apply_preset)

left, right = st.columns([1.1, 1], gap="large")
with left, st.container(key="inputs"):
    for tab, columns in zip(st.tabs(list(SECTIONS)), SECTIONS.values()):
        with tab:
            for column in columns:
                input_widget(column)

# Build every variant we want scored and send them in one request.
values = {c: st.session_state[c] for c in FEATURE_COLS}
sweep = st.session_state.get("sweep") or "daily_screen_time_hours"
grid = np.linspace(*NUMERIC_RANGES[sweep][:2], SWEEP_POINTS)
levers = {text: {**values, c: clip(c, values[c] + step)}
          for c, (step, text) in LEVERS.items() if clip(c, values[c] + step) != values[c]}
points = [values, *levers.values(), *({**values, sweep: float(x)} for x in grid)]
try:
    probs = predict_many(points)
except requests.RequestException as error:
    st.error(f"Could not reach the prediction API at {API_URL}. Is it running? ({error})")
    st.stop()
base = probs[0]
lever_probs = dict(zip(levers, probs[1:1 + len(levers)]))
sweep_probs = probs[1 + len(levers):]

history = st.session_state.history
if not history or history[-1] != base:
    history.append(base)
previous = history[-2] if len(history) > 1 else None

with right:
    result_card(base, previous)
    quick_wins(base, lever_probs)

st.write("")
explore, compare, session = st.tabs(["📈 What-if explorer", "🧭 You vs typical", "🕑 Your session"])
with explore:
    st.pills("See how your risk changes as one habit changes, keeping everything else as it is:",
             NUMERIC_COLS, format_func=label, key="sweep", default="daily_screen_time_hours")
    whatif_chart(sweep, grid, sweep_probs, values[sweep], base)
    st.caption("Hover the curve to read exact values · dashed line = 50% decision threshold")
with compare:
    compare_tiles(values)
with session:
    if len(history) < 2:
        st.info("Move a slider or pick a profile to see how your risk evolves.")
    else:
        st.area_chart(pd.DataFrame({"Risk": history}), color=PRIMARY, height=240)
        st.caption(f"{len(history)} estimates this session · started at {history[0]:.0%}, "
                   f"now {base:.0%}")
        if st.button("Reset history"):
            st.session_state.history = [base]
            st.rerun()

st.divider()
faq(report)
st.caption("Built with scikit-learn, FastAPI and Streamlit · For educational purposes only.")
