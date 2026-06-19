# Restaurant Review Sentiment App

This app predicts whether a restaurant review is **positive** or **negative** using:
- Text cleaning (regex + tokenization)
- Porter stemming
- Stopwords removal
- TF-IDF
- Logistic Regression classifier

## Files
- `app.py` — Streamlit UI + model training + prediction
- `Restaurant_Reviews.tsv` — dataset (`Review`, `Liked`)

## Setup
1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. (First run) The app will download NLTK stopwords automatically if missing.

## Run
```bash
streamlit run app.py
```

## How to use
1. Start the app.
2. Paste a review in the text box.
3. Click **Predict sentiment**.
4. You’ll get the predicted label and confidence.

