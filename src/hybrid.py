import re
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Initialize VADER globally for performance
analyzer = SentimentIntensityAnalyzer()

# ---------------------------------------------------
# TEXT CLEANING (FOR ML ONLY)
# ---------------------------------------------------

def clean_text(text):
    """
    Cleans text for ML model.
    IMPORTANT:
    - We keep punctuation for VADER
    - Only ML receives cleaned text
    """
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#','', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()


# ---------------------------------------------------
# HYBRID SENTIMENT ENGINE
# ---------------------------------------------------

def get_hybrid_sentiment(text, model, tfidf, source_type="general"):
    """
    Hybrid Sentiment Engine
    Combines:
        - VADER (lexicon)
        - Logistic Regression (ML)

    Includes:
        - Confidence gating
        - Conflict resolution (fixes 'not bad' issue)
    """

    raw_text = str(text)
    cleaned = clean_text(raw_text)

    # ---------------------------
    # 1. VADER SCORE (RAW TEXT)
    # ---------------------------
    v_score = analyzer.polarity_scores(raw_text)['compound']

    # ---------------------------
    # 2. ML SCORE (CONTINUOUS)
    # ---------------------------
    ml_score = 0.0
    confidence = 0.0

    if model is not None:
        try:
            if hasattr(model, 'predict_proba'):
                try:
                    # If model is pipeline
                    ml_prob = model.predict_proba([cleaned])[0]
                except Exception:
                    # Standalone model
                    vec = tfidf.transform([cleaned])
                    ml_prob = model.predict_proba(vec)[0]

                # Continuous ML score
                ml_score = float(ml_prob[1] - ml_prob[0])

                # TRUE confidence = probability gap
                confidence = float(abs(ml_prob[1] - ml_prob[0]))

        except Exception:
            ml_score = 0.0
            confidence = 0.0

    # ---------------------------
    # 3. DYNAMIC WEIGHTING
    # ---------------------------

    if confidence < 0.3:
        weight_v = 0.8
        weight_ml = 0.2
    elif source_type in ["news", "social"]:
        weight_v = 0.6
        weight_ml = 0.4
    else:  # reviews
        weight_v = 0.3
        weight_ml = 0.7

    # ---------------------------
    # 4. CONFLICT RESOLUTION
    # (Fixes negation errors like "not bad")
    # ---------------------------

    conflict = (ml_score * v_score) < 0  # opposite polarity
    short_text = len(raw_text.split()) <= 3

    if conflict and short_text and abs(v_score) > 0.2:
        # Trust VADER more for short negations
        final_score = (v_score * 0.85) + (ml_score * 0.15)
    else:
        final_score = (v_score * weight_v) + (ml_score * weight_ml)

    # ---------------------------
    # 5. FINAL CLASSIFICATION
    # ---------------------------

    if final_score >= 0.15:
        label = "Positive"
    elif final_score <= -0.15:
        label = "Negative"
    else:
        label = "Neutral"

    confidence_pct = round(confidence * 100, 2)

    return label, confidence_pct