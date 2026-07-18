import json
import re
import time
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# --- Load saved model and vectorizer ---
PROJECT_DIR = Path(__file__).resolve().parent
SAMPLE_DATA_PATH = PROJECT_DIR / "data" / "instagram_sample.csv"
model = joblib.load(PROJECT_DIR / "sentiment_model.pkl")
vectorizer = joblib.load(PROJECT_DIR / "tfidf_vectorizer.pkl")

# --- Same clean_text function as before (must match training) ---
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z0-9\s!?.]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

TEXT_COLUMNS = (
    "text",
    "full_text",
    "tweet",
    "content",
    "review_description",
    "caption",
)
RECORD_KEYS = ("data", "results", "tweets", "posts")


def extract_records(payload):
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        return []
    if any(column in payload for column in TEXT_COLUMNS):
        return [payload]

    for key in RECORD_KEYS:
        nested = payload.get(key)
        if isinstance(nested, (dict, list)):
            records = extract_records(nested)
            if records:
                return records

    return []


def load_xquik_export(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        rows = pd.read_csv(uploaded_file)
    else:
        raw = uploaded_file.getvalue().decode("utf-8-sig").strip()
        if name.endswith((".jsonl", ".ndjson")):
            payload = [json.loads(line) for line in raw.splitlines() if line.strip()]
        else:
            payload = extract_records(json.loads(raw))
        rows = pd.DataFrame(payload)

    for column in TEXT_COLUMNS:
        if column in rows.columns:
            texts = rows[column].map(
                lambda value: value.strip() if isinstance(value, str) else ""
            )
            return pd.DataFrame(
                {"review_description": texts[texts != ""]}
            ).reset_index(drop=True)

    return pd.DataFrame(columns=["review_description"])

st.title("📊 Real-Time Instagram Sentiment Monitor")
st.caption("Simulated live feed - reviews or imported public posts are streamed in one at a time")

uploaded_export = st.sidebar.file_uploader(
    "Reviewed Xquik export",
    type=["csv", "json", "jsonl", "ndjson"],
)
stream_size = st.sidebar.slider("Rows to stream", min_value=10, max_value=100, value=50, step=10)
stream_delay = st.sidebar.slider("Delay per row", min_value=0.0, max_value=2.0, value=1.0, step=0.25)
alert_threshold = st.sidebar.slider("Negative alert threshold", min_value=10, max_value=90, value=60, step=5)

if uploaded_export:
    try:
        df = load_xquik_export(uploaded_export)
        st.sidebar.success(f"Loaded {len(df)} export rows")
    except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        st.sidebar.error(f"Could not read export: {exc}")
        df = pd.read_csv(SAMPLE_DATA_PATH)
else:
    df = pd.read_csv(SAMPLE_DATA_PATH)

if df.empty:
    st.warning("No text rows found in the selected source.")
    st.stop()

stream_data = df.sample(min(stream_size, len(df)), random_state=7).reset_index(drop=True)

# --- NEW BLOCK GOES HERE ---
st.divider()
st.subheader("🔍 Try it yourself")
user_input = st.text_input("Type a review to check its sentiment:")
if user_input:
    clean_input = clean_text(user_input)
    vec_input = vectorizer.transform([clean_input])
    pred_input = model.predict(vec_input)[0]
    st.write(f"**Predicted sentiment:** {pred_input}")
# --- END NEW BLOCK ---


placeholder = st.empty()
results = []

for i, row in stream_data.iterrows():
    text = row["review_description"]
    clean = clean_text(text)
    vec = vectorizer.transform([clean])
    pred = model.predict(vec)[0]

    results.append({"review": text[:100], "sentiment": pred})
    results_df = pd.DataFrame(results)

    with placeholder.container():
        st.subheader(f"Post #{i+1}")
        st.write(text[:200])
        st.write(f"**Predicted sentiment:** {pred}")

        st.bar_chart(results_df["sentiment"].value_counts())

        negative_pct = (results_df["sentiment"] == "Negative").mean() * 100
        if negative_pct > alert_threshold and len(results_df) >= 10:
            st.error(f"🚨 ALERT: {negative_pct:.0f}% negative sentiment in last {len(results_df)} posts!")

    time.sleep(stream_delay)  # simulate delay between incoming posts
