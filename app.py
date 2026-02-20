import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
from GoogleNews import GoogleNews
from src.hybrid import get_hybrid_sentiment

# -----------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------
st.set_page_config(
    page_title="Brand & Product Intelligence",
    page_icon="🧠",
    layout="wide"
)

# -----------------------------------------------------
# DARK MODE SAFE STYLE
# -----------------------------------------------------
st.markdown("""
<style>
[data-testid="stMetric"] {
    padding:15px;
    border-radius:12px;
    box-shadow:0px 2px 6px rgba(0,0,0,0.08);
}
.big-title {
    font-size:26px;
    font-weight:700;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------
# LOAD MODEL
# -----------------------------------------------------
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('models/log_reg.pkl')
        tfidf = joblib.load('models/tfidf.pkl')
        return model, tfidf
    except Exception as e:
        st.error(f"⚠️ Model loading failed: {e}")
        return None, None

model, tfidf = load_assets()

# -----------------------------------------------------
# SIDEBAR
# -----------------------------------------------------
st.sidebar.title("🧠 Intelligence Engine")
st.sidebar.divider()

option = st.sidebar.selectbox(
    "Select Module",
    ["Home", "Live Market Monitor", "Product Intelligence", "Performance Metrics"]
)

# =====================================================
# HOME MODULE
# =====================================================
if option == "Home":

    # Optional banner image (safe if missing)
    try:
        st.image("assets/banner.png", use_container_width=True)
    except:
        pass

    st.markdown('<p class="big-title">AI-Driven Brand & Product Intelligence Dashboard</p>', unsafe_allow_html=True)

    # ---- ABOUT SECTION (SHORT & PROFESSIONAL) ----
    st.caption(
        "This dashboard is a hybrid sentiment intelligence system combining "
        "Logistic Regression (trained on Sentiment140) and VADER lexicon analysis. "
        "It enables real-time brand monitoring, product review intelligence, "
        "and news sentiment tracking through an adaptive hybrid model."
    )

    st.divider()

    user_input = st.text_area(
        "Analyze text:",
        height=140,
        placeholder="Enter a review, social post, or news headline..."
    )

    text_type = st.selectbox(
        "Text Type",
        ["general", "social", "news", "review"]
    )

    st.caption("Choose text type based on source context.")

    if st.button("Predict Sentiment"):

        if not user_input.strip():
            st.warning("Enter text first.")
        elif model and tfidf:

            with st.spinner("Analyzing..."):

                label, conf = get_hybrid_sentiment(
                    user_input,
                    model,
                    tfidf,
                    source_type=text_type
                )

                color = "green" if label=="Positive" else "red" if label=="Negative" else "gray"

                c1, c2 = st.columns([1,2])

                with c1:
                    st.metric("ML Confidence", f"{conf}%")

                with c2:
                    st.markdown(f"### :{color}[{label}]")

                st.progress(int(conf))

# =====================================================
# LIVE MARKET MONITOR
# =====================================================
elif option == "Live Market Monitor":

    st.title("🌐 Live Brand Market Monitor")
    st.caption("Real-time news sentiment tracking using hybrid AI logic.")

    query = st.text_input("Brand / Product", "DIT University")

    if st.button("Generate Report"):

        if model is None:
            st.error("Model not loaded.")
        else:
            with st.spinner("Fetching news..."):

                gn = GoogleNews(lang='en', region='IN', period='7d')
                gn.clear()
                gn.search(query)
                results = gn.result()

                data = []

                for art in results:

                    link = art['link'].split("&ved=")[0] if "&ved=" in art['link'] else art['link']
                    if link.startswith("./"):
                        link = link.replace("./", "https://news.google.com/")

                    label,_ = get_hybrid_sentiment(
                        art['title'],
                        model,
                        tfidf,
                        source_type="news"
                    )

                    data.append({
                        "Headline": art['title'],
                        "Sentiment": label,
                        "Source": link
                    })

                if data:
                    df = pd.DataFrame(data)

                    c1,c2 = st.columns([1,2])

                    with c1:
                        fig = px.pie(df, names='Sentiment')
                        st.plotly_chart(fig, use_container_width=True)

                    with c2:
                        st.dataframe(
                            df,
                            column_config={
                                "Source": st.column_config.LinkColumn("Open")
                            },
                            hide_index=True,
                            use_container_width=True
                        )

# =====================================================
# PRODUCT INTELLIGENCE
# =====================================================
elif option == "Product Intelligence":

    st.title("📦 Product Intelligence")
    st.caption("Cross-domain analysis of product reviews using ML-priority hybrid logic.")

    file = st.file_uploader("Upload CSV", type=["csv"])

    if file:
        df_rev = pd.read_csv(file).head(100)
        text_col = st.selectbox("Review Column", df_rev.columns)

        if st.button("Run Analysis"):

            with st.spinner("Processing reviews..."):

                df_rev['AI_Sentiment'] = df_rev[text_col].apply(
                    lambda x: get_hybrid_sentiment(
                        str(x),
                        model,
                        tfidf,
                        source_type="review"
                    )[0]
                )

                counts = df_rev['AI_Sentiment'].value_counts()

                m1,m2,m3 = st.columns(3)
                m1.metric("Positive", counts.get("Positive",0))
                m2.metric("Negative", counts.get("Negative",0))
                m3.metric("Neutral", counts.get("Neutral",0))

                c1,c2 = st.columns(2)

                with c1:
                    st.bar_chart(counts)

                with c2:
                    fig = px.pie(df_rev, names='AI_Sentiment')
                    st.plotly_chart(fig, use_container_width=True)

                st.dataframe(df_rev[[text_col,'AI_Sentiment']], use_container_width=True)

# =====================================================
# PERFORMANCE METRICS
# =====================================================
elif option == "Performance Metrics":

    st.title("📊 Performance Metrics")

    m1,m2,m3 = st.columns(3)
    m1.metric("Training Accuracy","74.94%")
    m2.metric("Hybrid Gain","+6.74%")
    m3.metric("Latency","Real-time")

    perf_df = pd.DataFrame({
        "Model":["VADER","Logistic Regression","Hybrid"],
        "Accuracy (%)":[68.2,74.12,74.94]
    })

    fig = px.bar(perf_df, x="Model", y="Accuracy (%)", color="Model")
    st.plotly_chart(fig, use_container_width=True)