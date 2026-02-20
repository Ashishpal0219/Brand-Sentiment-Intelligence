AI-Driven Sentiment Analysis for Brand & Product Intelligence
🚀 Project Overview
This project is a Hybrid Sentiment Intelligence System developed as a BCA Capstone. It leverages a dual-engine approach, combining Lexicon-based analysis (VADER) with Statistical Machine Learning (Logistic Regression) to provide deep insights into brand reputation and product quality.

📊 Key Features
Hybrid Sentiment Engine: Implements a confidence-gated weighting system to resolve conflicts between lexicon rules and statistical patterns.

Live Market Monitor: Integrates with Google News API to track real-time brand sentiment across global headlines.

Product Intelligence: Processes structured datasets (Amazon Reviews) to extract bulk consumer insights.

Conflict Resolution: Specialized logic to handle complex linguistic nuances such as negations (e.g., "not bad").

📈 Technical Performance
Accuracy: Verified 74.94% on the Sentiment140 dataset.

Dataset: Trained on 100,000 balanced samples.

Framework: Built using Python and Streamlit for high-performance dashboarding.

📁 Repository Structure
Plaintext
CAPSTONE_PROJECT/
├── app.py                # Main Dashboard UI
├── requirements.txt      # Dependency List for Deployment
├── models/               # Pre-trained ML Assets
│   ├── log_reg.pkl       # Logistic Regression Model
│   └── tfidf.pkl         # TF-IDF Vectorizer
├── src/                  # Core Intelligence Modules
│   └── hybrid.py         # Hybrid Engine & Preprocessing
└── Data/                 # Validation Datasets
🛠️ Installation & Setup
Clone the repository:
git clone https://github.com/Ashishpal0219/Brand-Sentiment-Intelligence.git

Install required libraries:
pip install -r requirements.txt

Launch the dashboard:
streamlit run app.py