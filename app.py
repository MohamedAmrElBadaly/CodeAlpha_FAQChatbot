import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="AI FAQ Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_PATH = Path(__file__).parent / "faq_data.csv"
SEMANTIC_THRESHOLD = 0.56
TFIDF_THRESHOLD = 0.28

GREETINGS = {
    "hi", "hello", "hey", "good morning", "good afternoon",
    "good evening", "how are you", "hi bot", "hello bot"
}

THANKS = {
    "thanks", "thank you", "thank u", "thx", "great", "perfect"
}

st.markdown("""
<style>
.block-container {
    max-width: 1050px;
    padding-top: 1.8rem;
}
.hero {
    padding: 1.6rem 1.8rem;
    border-radius: 22px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: linear-gradient(135deg, rgba(86, 92, 255, 0.12), rgba(0, 200, 180, 0.08));
    margin-bottom: 1.4rem;
}
.hero-title {
    font-size: 3rem;
    font-weight: 850;
    margin-bottom: .35rem;
}
.hero-subtitle {
    color: #a9b1bd;
    font-size: 1.05rem;
}
.engine-badge {
    display: inline-block;
    padding: .28rem .65rem;
    border-radius: 999px;
    background: rgba(46, 204, 113, .13);
    border: 1px solid rgba(46, 204, 113, .35);
    font-size: .84rem;
    margin-top: .8rem;
}
.footer {
    text-align: center;
    color: #8f98a6;
    font-size: .86rem;
    padding: 1.5rem 0 .5rem;
}
div[data-testid="stMetric"] {
    border: 1px solid rgba(128, 128, 128, 0.2);
    padding: 14px;
    border-radius: 14px;
}
</style>
""", unsafe_allow_html=True)


def clean_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text)


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["question", "answer"]).drop_duplicates("question")
    df["clean_question"] = df["question"].map(clean_text)
    return df


@st.cache_resource
def load_semantic_resources(questions: tuple[str, ...]):
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")
        faq_embeddings = model.encode(
            list(questions),
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return model, faq_embeddings
    except Exception:
        return None, None


@st.cache_resource
def build_tfidf_index(questions: tuple[str, ...]):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True
    )
    matrix = vectorizer.fit_transform(questions)
    return vectorizer, matrix


def detect_special_message(query: str):
    cleaned = clean_text(query)

    if cleaned in GREETINGS:
        return (
            "Hello! 👋 I’m your AI FAQ Assistant. Ask me about artificial "
            "intelligence, machine learning, Python, NLP, computer vision, "
            "deep learning, or model evaluation."
        )

    if cleaned in THANKS:
        return "You’re welcome! 😊 Ask another AI or machine learning question whenever you’re ready."

    return None


def find_answer(query: str, df: pd.DataFrame, model, faq_embeddings):
    if model is not None and faq_embeddings is not None:
        try:
            query_embedding = model.encode(
                [query],
                normalize_embeddings=True,
                show_progress_bar=False
            )[0]
            scores = np.dot(faq_embeddings, query_embedding)
            best_index = int(np.argmax(scores))
            return best_index, float(scores[best_index]), "Sentence Transformers", SEMANTIC_THRESHOLD
        except Exception:
            pass

    vectorizer, matrix = build_tfidf_index(tuple(df["clean_question"].tolist()))
    query_vector = vectorizer.transform([clean_text(query)])
    scores = cosine_similarity(query_vector, matrix).flatten()
    best_index = int(np.argmax(scores))
    return best_index, float(scores[best_index]), "TF-IDF + Cosine Similarity", TFIDF_THRESHOLD


df = load_data()
model, faq_embeddings = load_semantic_resources(tuple(df["question"].tolist()))

if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant",
        "content": (
            "Hello! 👋 I’m your AI FAQ Assistant. Ask me anything about AI, "
            "machine learning, Python, NLP, or data science."
        )
    }]

with st.sidebar:
    st.title("🤖 AI FAQ Assistant")
    st.caption("CodeAlpha AI Internship Project")

    st.markdown("### About")
    st.write(
        "This application uses semantic search to retrieve the best answer "
        "from a curated AI and machine learning FAQ knowledge base."
    )

    st.markdown("### Search Technology")
    if model is not None:
        st.success("Sentence Transformers active")
    else:
        st.warning("TF-IDF fallback active")

    st.markdown("### Knowledge Areas")
    st.write("• Artificial Intelligence")
    st.write("• Machine Learning")
    st.write("• Python & Libraries")
    st.write("• NLP & Computer Vision")
    st.write("• Model Evaluation")
    st.write("• Deep Learning")

    st.markdown("---")
    st.caption("Developed by Mohamed Amr Elbadaly")

engine_name = "Sentence Transformers" if model is not None else "TF-IDF + Cosine Similarity"

st.markdown(
    f"""
    <div class="hero">
        <div class="hero-title">🤖 AI FAQ Assistant</div>
        <div class="hero-subtitle">
            Ask questions naturally and retrieve relevant answers using NLP and semantic similarity.
        </div>
        <div class="engine-badge">● {engine_name} active</div>
    </div>
    """,
    unsafe_allow_html=True
)

m1, m2, m3 = st.columns(3)
m1.metric("FAQ Entries", len(df))
m2.metric("Conversation Messages", max(len(st.session_state.messages) - 1, 0))
m3.metric("Search Mode", "Semantic" if model is not None else "Lexical")

with st.expander("ℹ️ How the chatbot works"):
    st.write(
        "The application preprocesses the user's question and compares it with "
        "stored FAQ questions. Sentence embeddings are calculated once and cached "
        "for faster responses. The most similar answer is returned only when its "
        "confidence passes the required threshold."
    )

st.markdown("### Quick questions")
q1, q2, q3 = st.columns(3)

quick_question = None
with q1:
    if st.button("Precision vs Recall", use_container_width=True):
        quick_question = "What is the difference between precision and recall?"
with q2:
    if st.button("Reduce Overfitting", use_container_width=True):
        quick_question = "How can overfitting be reduced?"
with q3:
    if st.button("Explain RAG", use_container_width=True):
        quick_question = "What is RAG?"

st.markdown("### Conversation")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if "confidence" in message:
            st.caption(
                f"Confidence: {message['confidence']:.1%} · "
                f"Engine: {message['engine']} · "
                f"Matched FAQ: {message['matched_question']}"
            )

typed_query = st.chat_input("Ask an AI or machine learning question...")
query = quick_question or typed_query

if query:
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user"):
        st.markdown(query)

    special_response = detect_special_message(query)

    if special_response:
        response = special_response

        with st.chat_message("assistant"):
            st.markdown(response)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response
        })

    else:
        with st.chat_message("assistant"):
            with st.spinner("Searching the FAQ knowledge base..."):
                best_index, score, engine, threshold = find_answer(
                    query, df, model, faq_embeddings
                )
                matched = df.iloc[best_index]

                if score >= threshold:
                    response = matched["answer"]
                else:
                    response = (
                        "I couldn’t find a confident answer for that question. "
                        "Please rephrase it or ask about AI, machine learning, Python, "
                        "NLP, deep learning, computer vision, data preprocessing, or "
                        "model evaluation."
                    )

            st.markdown(response)
            st.caption(
                f"Confidence: {score:.1%} · "
                f"Engine: {engine} · "
                f"Matched FAQ: {matched['question']}"
            )

        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "confidence": score,
            "engine": engine,
            "matched_question": matched["question"]
        })

    st.rerun()

st.markdown("---")

c1, c2 = st.columns(2)

with c1:
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = [{
            "role": "assistant",
            "content": "Conversation cleared. What would you like to ask?"
        }]
        st.rerun()

with c2:
    st.download_button(
        "⬇️ Download FAQ Dataset",
        data=df[["question", "answer"]].to_csv(index=False),
        file_name="faq_data.csv",
        mime="text/csv",
        use_container_width=True
    )

st.markdown(
    '<div class="footer">CodeAlpha Artificial Intelligence Internship Project | Mohamed Amr Elbadaly</div>',
    unsafe_allow_html=True
)