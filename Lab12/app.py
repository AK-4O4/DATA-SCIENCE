"""Lab 12 - Streamlit website for hourly bicycle demand."""
import math
from pathlib import Path
import sys

import joblib
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model" / "models.joblib"
DATA_PATH = APP_DIR / "hour.csv"

DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
WEATHER = {
    1: "Clear or partly cloudy",
    2: "Mist or cloudy",
    3: "Light rain or light snow",
    4: "Heavy rain, ice or fog with snow",
}


@st.cache_resource(show_spinner="Preparing saved models...")
def load_models():
    """Load saved pipelines, generating model/models.joblib once if missing on a fresh host."""
    if not MODEL_PATH.exists():
        if not DATA_PATH.exists():
            raise FileNotFoundError(MODEL_PATH)
        if str(APP_DIR) not in sys.path:
            sys.path.insert(0, str(APP_DIR))
        import train_model

        train_model.main()
    return joblib.load(MODEL_PATH)


def read_number(text, field, low, high, whole, errors):
    """Return the number typed by the user, or record what is wrong with it."""
    text = text.strip()
    if not text:
        errors.append(f"{field}: this field is empty.")
        return None
    try:
        value = float(text)
    except ValueError:
        errors.append(f"{field}: '{text}' is not a number.")
        return None
    if not math.isfinite(value) or not low <= value <= high:
        errors.append(f"{field}: must be between {low} and {high}.")
        return None
    if whole and value != int(value):
        errors.append(f"{field}: must be a whole number.")
        return None
    return int(value) if whole else value


def build_feature_row(
    hour: int,
    weekday: int,
    month_num: int,
    weather: int,
    temp: float,
    humidity: float,
    holiday: bool,
    features: list[str],
) -> pd.DataFrame:
    """Build a single-row DataFrame matching the training feature order."""
    workingday = int(not holiday and weekday not in (0, 6))
    return pd.DataFrame([{
        "hr": hour,
        "weekday": weekday,
        "mnth": month_num,
        "weathersit": weather,
        "temp_c": temp,
        "humidity": humidity,
        "holiday": int(holiday),
        "workingday": workingday,
    }])[features]


def build_day_profile(
    saved: dict,
    weekday: int,
    month_num: int,
    weather: int,
    temp: float,
    humidity: float,
    holiday: bool,
    selected_hour: int,
) -> tuple[pd.DataFrame, int, float]:
    """Compute a 24-hour regression estimate profile for the selected conditions."""
    workingday = int(not holiday and weekday not in (0, 6))
    day_rows = pd.DataFrame([
        {
            "hr": hr,
            "weekday": weekday,
            "mnth": month_num,
            "weathersit": weather,
            "temp_c": temp,
            "humidity": humidity,
            "holiday": int(holiday),
            "workingday": workingday,
        }
        for hr in range(24)
    ])[saved["features"]]

    estimates = [max(float(val), 0.0) for val in saved["regression"].predict(day_rows)]
    peak_hour = max(range(24), key=lambda idx: estimates[idx])
    peak_demand = estimates[peak_hour]

    profile_df = pd.DataFrame({
        "Hour": [f"{hr:02d}:00" for hr in range(24)],
        "Other hours": [
            round(estimates[hr]) if hr != selected_hour else None for hr in range(24)
        ],
        "Selected hour": [
            round(estimates[hr]) if hr == selected_hour else None for hr in range(24)
        ],
    })
    return profile_df, peak_hour, peak_demand


st.set_page_config(
    page_title="Hourly bicycle demand planner",
    page_icon=":material/pedal_bike:",
    layout="wide",
)

try:
    saved = load_models()
except FileNotFoundError:
    st.error(
        "model/models.joblib not found. Run: python train_model.py",
        icon=":material/error:",
    )
    st.stop()

cutoff = saved["cutoff"]
temp_low, temp_high = saved["temp_range"]

head_left, head_right = st.columns([2.8, 1.2], vertical_alignment="bottom")
with head_left:
    st.title("Hourly bicycle demand planner")
    st.markdown(
        f"For bicycle rental operators planning one hour ahead. **{cutoff} rentals/hr** "
        "is the available fleet capacity; an alert flags hours where demand may reach "
        "that cutoff so staff can arrange extra bicycles."
    )
with head_right:
    with st.container(horizontal_alignment="right"):
        st.badge(
            f"Capacity cutoff: {cutoff} rentals/hr",
            icon=":material/pedal_bike:",
            color="gray",
        )

input_col, output_col = st.columns([1.0, 1.35], gap="large")

with input_col:
    with st.form("inputs", border=True):
        st.subheader("Forecast inputs")
        st.caption("Enter expected conditions for the target hour.")

        r1_left, r1_right = st.columns(2)
        with r1_left:
            hour_text = st.text_input(
                "Hour of day (24-hour clock, 0 to 23)",
                key="hour_text",
                placeholder="e.g. 17",
            )
        with r1_right:
            day = st.selectbox("Day of week", DAYS, index=1, key="day")

        r2_left, r2_right = st.columns(2, vertical_alignment="bottom")
        with r2_left:
            month = st.selectbox("Month", MONTHS, index=5, key="month")
        with r2_right:
            holiday = st.checkbox("Public holiday", key="holiday")

        weather = st.selectbox(
            "Forecast weather",
            list(WEATHER),
            format_func=WEATHER.get,
            key="weather",
        )

        r4_left, r4_right = st.columns(2)
        with r4_left:
            temp_text = st.text_input(
                f"Forecast temperature (°C, {temp_low} to {temp_high})",
                key="temp_text",
                placeholder="e.g. 25",
            )
        with r4_right:
            humidity_text = st.text_input(
                "Forecast humidity (%, 1 to 100)",
                key="humidity_text",
                placeholder="e.g. 50",
            )

        submitted = st.form_submit_button(
            "Predict",
            type="primary",
            icon=":material/query_stats:",
            width="stretch",
        )

# Results render only after a valid submission so stale outputs never remain on screen
with output_col:
    if not submitted:
        with st.card(
            "Prediction output",
            caption="Enter forecast inputs and click Predict",
            icon=":material/schedule:",
            border=True,
        ):
            st.write(
                f"Submit the forecast form to view the **{saved['regression_name']}** "
                f"hourly rental estimate, the **{saved['classifier_name']}** capacity "
                f"alert against the {cutoff} rentals/hr cutoff, and a 24-hour demand "
                "profile for the same day and weather."
            )
            st.caption(
                "Model scope: trained on Capital Bikeshare data (Washington D.C., 2011–2012)."
            )
    else:
        errors: list[str] = []
        hour = read_number(hour_text, "Hour of day", 0, 23, True, errors)
        temp = read_number(temp_text, "Temperature", temp_low, temp_high, False, errors)
        humidity = read_number(humidity_text, "Humidity", 1, 100, False, errors)

        if errors:
            st.subheader("Input validation")
            for message in errors:
                st.error(message, icon=":material/error:")
            st.stop()

        assert hour is not None and temp is not None and humidity is not None
        weekday = DAYS.index(day)  # 0 = Sunday, same as the dataset
        month_num = MONTHS.index(month) + 1
        row = build_feature_row(
            hour, weekday, month_num, weather, temp, humidity, holiday, saved["features"]
        )

        estimate = float(saved["regression"].predict(row)[0])
        alert = int(saved["classifier"].predict(row)[0])
        clamped_estimate = max(estimate, 0.0)
        delta_vs_cutoff = round(clamped_estimate) - cutoff

        if alert:
            st.warning(
                f"{saved['class_labels'][1]} — consider arranging extra bicycles before {hour:02d}:00.",
                title="Capacity alert",
                icon=":material/warning:",
            )
        else:
            st.success(
                f"{saved['class_labels'][0]} for {hour:02d}:00.",
                title="Within capacity",
                icon=":material/check_circle:",
            )

        if (estimate >= cutoff) != bool(alert):
            st.info(
                "The estimate and the alert disagree. The models learned different objectives: "
                "one predicts the number of rentals, and the other predicts whether the cutoff "
                "is reached. Check the latest forecast, local events and bicycles already "
                "in stock before acting.",
                title="Estimate and alert disagree",
                icon=":material/info:",
            )

        m1, m2 = st.columns(2)
        m1.metric(
            "Estimated demand",
            f"{clamped_estimate:.0f} rentals/hr",
            delta=f"{delta_vs_cutoff:+.0f}",
            delta_description=f"vs. {cutoff} cutoff",
            delta_color="off",
            delta_arrow="off",
            icon=":material/pedal_bike:",
            border=True,
            height="stretch",
        )
        m2.metric(
            "Classifier decision",
            "Alert" if alert else "No alert",
            delta=f"{cutoff} rentals/hr",
            delta_description="capacity cutoff",
            delta_color="off",
            delta_arrow="off",
            icon=":material/warning:" if alert else ":material/check_circle:",
            border=True,
            height="stretch",
        )

        if estimate < 0:
            st.caption(
                f"The linear model gave a value below zero ({estimate:.1f}), shown here as 0."
            )

        profile_df, peak_hour, peak_demand = build_day_profile(
            saved, weekday, month_num, weather, temp, humidity, holiday, hour
        )
        with st.card(
            "24-hour estimate profile",
            caption=f"{day}, {month} · {temp:g} °C · {humidity:g}% humidity · {WEATHER[weather]}",
            border=True,
        ):
            st.echarts_chart(
                {
                    "legend": {"top": 0, "right": 0},
                    "tooltip": {"trigger": "axis", "valueFormatter": "%,d rentals"},
                    "grid": {"left": 44, "right": 72, "top": 34, "bottom": 26},
                    "dataset": {"source": profile_df},
                    "xAxis": {"type": "category", "axisLabel": {"interval": 2}},
                    "yAxis": {"type": "value", "min": 0},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Other hours",
                            "encode": {"x": "Hour", "y": "Other hours"},
                            "barMaxWidth": 22,
                            "markLine": {
                                "silent": True,
                                "symbol": ["none", "none"],
                                "data": [
                                    {
                                        "yAxis": cutoff,
                                        "name": f"{cutoff}-bike cutoff",
                                    }
                                ],
                                "label": {
                                    "formatter": f"{cutoff} cutoff",
                                    "position": "end",
                                    "distance": 6,
                                },
                            },
                        },
                        {
                            "type": "bar",
                            "name": "Selected hour",
                            "encode": {"x": "Hour", "y": "Selected hour"},
                            "barMaxWidth": 22,
                            "barGap": "-100%",
                        },
                    ],
                },
                height=250,
                theme="streamlit",
                key="hourly_profile_chart",
                alt=(
                    f"Estimated hourly rentals across 24 hours for {day} in {month}, "
                    f"peaking at {peak_hour:02d}:00 with {peak_demand:.0f} rentals "
                    f"against the {cutoff}-rental cutoff"
                ),
            )

        st.caption(
            f"Estimate model: **{saved['regression_name']}** · "
            f"Alert model: **{saved['classifier_name']}**."
        )
        st.caption(
            "Limitation: trained on Washington D.C. data from 2011 to 2012. "
            "It does not know about special events or growth in demand since then."
        )
