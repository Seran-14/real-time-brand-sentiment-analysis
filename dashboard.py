import streamlit as st
import pandas as pd
import joblib
import time
import re

# --- Load saved model and vectorizer ---
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# --- Same clean_text function as before (must match training) ---
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z0-9\s!?.]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# --- Load data to simulate a live feed ---
df = pd.read_csv("data/instagram_sample.csv")
stream_data = df.sample(50, random_state=7).reset_index(drop=True)  # 50 "incoming" reviews

st.title("📊 Real-Time Instagram Sentiment Monitor")
st.caption("Simulated live feed — reviews are streamed in one at a time")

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
        if negative_pct > 60 and len(results_df) >= 10:
            st.error(f"🚨 ALERT: {negative_pct:.0f}% negative sentiment in last {len(results_df)} posts!")

    time.sleep(1)  # simulate delay between incoming posts