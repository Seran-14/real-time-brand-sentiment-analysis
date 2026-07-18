# Real-Time Brand Sentiment Analysis 📊

A real-time sentiment monitoring dashboard that classifies social media/app review text as **Positive, Neutral, or Negative**, benchmarks a classic ML baseline against a pretrained BERT transformer, and triggers alerts when negative sentiment spikes - built to simulate how brands monitor public sentiment for early crisis detection.

🔗 **Live demo:** [real-time-brand-sentiment-analysis-jazpls6ddekligk5ymdne3.streamlit.app](https://real-time-brand-sentiment-analysis-jazpls6ddekligk5ymdne3.streamlit.app/)

![Dashboard screenshot](assets/screenshot.png)

---

## Problem Statement
Brands are constantly scrutinized on social platforms. Manual monitoring can't keep pace with volume, and traditional keyword-based tools miss sarcasm, mixed sentiment, and emoji-driven context. This project builds an automated pipeline to classify sentiment at scale and flag sudden negative spikes before they escalate into a PR issue.

## Dataset
- **Source:** [Instagram Play Store Reviews search](https://www.kaggle.com/datasets?search=Instagram%20Play%20Store%20Reviews) (Kaggle)
- **~210,000** user reviews of the Instagram app, each with a 1-5 star rating and timestamp
- Sentiment labels were derived from ratings: 4-5 ★ → Positive, 3 ★ → Neutral, 1-2 ★ → Negative

## Approach
1. **EDA** - review length, class balance, rating distribution
2. **Preprocessing** - lowercasing, URL removal, controlled character filtering (kept digits and `! ? .` since they carry sentiment signal)
3. **Baseline model** - TF-IDF (unigrams + bigrams) + Logistic Regression (`class_weight="balanced"` to handle class imbalance)
4. **Transformer benchmark** - pretrained `cardiffnlp/twitter-roberta-base-sentiment-latest` (Hugging Face) evaluated on the same data for comparison
5. **Real-time simulation** - Streamlit dashboard streams sampled reviews with a delay, classifies each on arrival, and tracks a live sentiment distribution
6. **Alerting** - flags when negative sentiment exceeds a configurable threshold over a rolling window

## Results

| Class | Logistic Regression F1 | BERT F1 |
|---|---|---|
| Negative | 0.76 | 0.81 |
| Neutral | 0.30 | 0.10 |
| Positive | 0.74 | 0.73 |
| **Accuracy** | **0.67** | **0.72** |



## Tools & Stack
Python, Pandas, scikit-learn, Hugging Face Transformers, Streamlit, joblib

## Limitations & Honest Notes
- Uses **Play Store app reviews**, not live Instagram post/comment data - true real-time Instagram post monitoring would require Business API approval, which is out of scope for this project.
- The "real-time" dashboard **simulates** streaming by replaying historical rows with a delay; it is not connected to a live data feed.
- Sentiment labels are rating-derived, introducing some label noise (a review can complain about bugs yet still carry a high star rating).

## Running Locally
```bash
pip install -r requirements.txt
python app.py              # trains and saves the model + vectorizer
streamlit run dashboard.py # launches the live dashboard
```

### Optional Xquik Export Source

The dashboard can replay reviewed public X data exported from Xquik or
TweetClaw. Use the sidebar uploader with a CSV, JSON, JSONL, or NDJSON export.
The importer reads common text fields such as `text`, `full_text`, `tweet`,
`content`, `review_description`, or `caption`, then streams those rows through
the same classifier and alert logic used by the sample data.

The sidebar also lets reviewers set the row count, stream delay, and negative
alert threshold without editing code.

References:

- Xquik repository: <https://github.com/Xquik-dev/x-twitter-scraper>
- Xquik docs: <https://docs.xquik.com>
- TweetClaw repository: <https://github.com/Xquik-dev/tweetclaw>

Xquik is an independent third-party service. Not affiliated with X Corp. "Twitter" and "X" are trademarks of X Corp.

## Future Improvements
- Fine-tune BERT directly on this dataset's Neutral-class definition rather than relying on a pretrained label scheme
- Add true emoji-sentiment scoring layer
- Swap the static CSV replay for a live data connector (e.g. Instagram Graph API, Reddit API, or a Kafka stream) once available
