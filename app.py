import streamlit as st
from sentence_transformers import SentenceTransformer, util
import os
import torch

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Enterprise Knowledge Intelligence System",
    layout="wide"
)

st.title("🏢 Enterprise Knowledge Intelligence System")
st.caption("AI-powered question answering over existing institutional knowledge base")

st.sidebar.success("📚 Connected to existing Knowledge Base")

# ---------------- KNOWLEDGE BASE ----------------
KB_FOLDER = "knowledge_base"

documents = []
doc_names = []

for root, _, files in os.walk(KB_FOLDER):
    for file in files:
        if file.endswith(".txt"):
            path = os.path.join(root, file)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:  # avoid empty files
                    documents.append(content)
                    doc_names.append(file)

# Safety check
if len(documents) == 0:
    st.error("❌ Knowledge base is empty. Add policy documents.")
    st.stop()

st.sidebar.info(f"📄 Documents loaded: {len(documents)}")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

doc_embeddings = model.encode(documents, convert_to_tensor=True)

# ---------------- USER QUERY ----------------
question = st.text_input("Ask a question about college / institutional rules:")

if question:
    question_embedding = model.encode(question, convert_to_tensor=True)

    similarity_scores = util.cos_sim(question_embedding, doc_embeddings)[0]

    # Top match
    best_index = torch.argmax(similarity_scores).item()
    confidence = similarity_scores[best_index].item()

    # ---------- Voice Input ----------
    st.subheader("🎤 Or Ask by Voice")
    if st.button("Record Question"):
        r = sr.Recognizer()
        with sr.Microphone() as source:
            st.info("Listening... Please speak clearly.")
            audio = r.listen(source, phrase_time_limit=5)
            try:
                text_question = r.recognize_google(audio)
                st.success(f"You said: {text_question}")
            except Exception as e:
                st.error(f"Could not understand audio: {e}")

    # ---------------- ANSWER ----------------
    st.subheader("📌 Relevant Policy Response")
    st.write(documents[best_index])

    # ---------------- SOURCE ----------------
    st.subheader("📄 Source Document")
    st.info(doc_names[best_index])

    # ---------------- CONFIDENCE ----------------
    st.subheader("📊 Relevance Confidence")
    st.progress(min(confidence, 1.0))
    st.caption("Higher confidence means stronger semantic relevance")

    # ---------------- TOP 3 RESULTS ----------------
    st.subheader("🔍 Top Related Policies")
    top_k = torch.topk(similarity_scores, k=min(3, len(similarity_scores)))

    for score, idx in zip(top_k.values, top_k.indices):
        st.markdown(
            f"• **{doc_names[idx]}** — relevance score: `{round(score.item(), 3)}`"
        )

    st.divider()
    st.caption(
        "This system answers strictly from verified documents to ensure trust, "
        "compliance, and zero hallucination."
    )


