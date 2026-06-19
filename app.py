import os
import re
import streamlit as st
import numpy as np
import pandas as pd

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


DATA_PATH_DEFAULT = os.path.join(
    os.path.dirname(__file__),
    "Restaurant_Reviews.tsv",
)


@st.cache_resource(show_spinner=False)
def load_and_train(data_path: str):
    # Load data
    dataset = pd.read_csv(data_path, delimiter="\t", quoting=3)

    # Prepare NLP pieces
    ps = PorterStemmer()
    stop_words = set(stopwords.words("english"))

    def clean_text(text: str) -> str:
        text = re.sub("[^a-zA-Z]", " ", str(text))
        text = text.lower()
        tokens = text.split()
        tokens = [ps.stem(w) for w in tokens if w and w not in stop_words]
        return " ".join(tokens)

    # Build corpus + labels
    reviews = dataset["Review"].astype(str).tolist()
    corpus = [clean_text(r) for r in reviews]
    y = dataset.iloc[:, 1].values  # Liked column

    # Vectorize + train
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(corpus)

    clf = LogisticRegression(max_iter=200)
    clf.fit(X, y)

    return clean_text, vectorizer, clf


def ensure_nltk_downloaded():
    # Streamlit reruns; ensure stopwords are available.
    # We attempt a silent download if missing.
    try:
        _ = stopwords.words("english")
    except LookupError:
        import nltk

        nltk.download("stopwords", quiet=True)


def main():
    st.set_page_config(page_title="Restaurant Review Sentiment", layout="centered")
    st.title("Restaurant Review Sentiment Analyzer")

    ensure_nltk_downloaded()

    data_path = st.text_input("Path to Restaurant_Reviews.tsv", value=DATA_PATH_DEFAULT)

    with st.spinner("Training model (one-time)..."):
        clean_text, vectorizer, clf = load_and_train(data_path)

    st.subheader("Enter a review")
    user_text = st.text_area(
        "Review text",
        height=160,
        placeholder="Type a customer review...",
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        predict_btn = st.button("Predict sentiment", type="primary")
    with col2:
        if st.button("Clear"):
            st.rerun()

    if predict_btn:
        if not user_text.strip():
            st.warning("Please enter a review.")
            return

        cleaned = clean_text(user_text)
        X = vectorizer.transform([cleaned])
        proba = clf.predict_proba(X)[0]

        # classes are [0,1]
        p_negative = float(proba[0])
        p_positive = float(proba[1])
        pred = int(clf.predict(X)[0])

        if pred == 1:
            label = "Positive"
            confidence = p_positive
        else:
            label = "Negative"
            confidence = p_negative

        st.success(f"Prediction: {label}")
        st.info(f"Confidence: {confidence:.3f}")

        st.write(
            {
                "P(Positive)": round(p_positive, 3),
                "P(Negative)": round(p_negative, 3),
            }
        )


if __name__ == "__main__":
    main()

