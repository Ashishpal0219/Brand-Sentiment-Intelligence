import pandas as pd
import numpy as np
import joblib
import time
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# Import your Research Preprocessor
from src.preprocess import clean_text

# --- CONFIGURATION ---
# This path matches your exact folder: Data
DATA_PATH = 'Data/sentiment140.csv' 
MODEL_DIR = 'models/'
SAMPLE_SIZE = 100000 

def train_models():
    start_time = time.time()
    
    if not os.path.exists(DATA_PATH):
        print(f"❌ ERROR: '{DATA_PATH}' not found!")
        print("Please check if the file inside 'Data' is named exactly 'sentiment140.csv'")
        return

    print(f"📂 Loading dataset from {DATA_PATH}...")
    # Sentiment140 standard column structure
    cols = ['target', 'ids', 'date', 'flag', 'user', 'text']
    try:
        df = pd.read_csv(DATA_PATH, encoding='ISO-8859-1', names=cols)
    except Exception as e:
        print(f"❌ ERROR reading file: {e}")
        return

    # Map targets: 0 = Negative, 4 = Positive
    df = df[['text', 'target']]
    df['label'] = df['target'].map({0: 'Negative', 4: 'Positive'})
    
    print(f"   - Sampling {SAMPLE_SIZE} random rows for training...")
    df = df.sample(SAMPLE_SIZE, random_state=42)
    
    print("🧹 Cleaning text (Spacy Lemmatization)... This will take a few minutes.")
    # Fixed indentation here
    df['clean_text'] = df['text'].astype(str).apply(clean_text)
    
    X = df['clean_text']
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("\n🧠 Training Research-Grade Logistic Regression Model...")
    
    log_reg = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=10000)),
        ('clf', LogisticRegression(max_iter=1000))
    ])
    log_reg.fit(X_train, y_train)
    
    acc = accuracy_score(y_test, log_reg.predict(X_test))
    print(f"   ✅ Final Accuracy: {acc*100:.2f}%")
    
    if not os.path.exists(MODEL_DIR): 
        os.makedirs(MODEL_DIR)
    joblib.dump(log_reg, f'{MODEL_DIR}log_reg.pkl')
    
    print(f"🎉 SUCCESS: Training finished in {time.time() - start_time:.1f} seconds.")

if __name__ == "__main__":
    train_models()