import os
import sys
from pathlib import Path
import streamlit as st

# Ensure src/ is importable even if Streamlit Cloud didn't editable-install the package
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Bridge Streamlit Cloud Secrets into os.environ before importing mega modules
for secret_key in ("OPENAI_API_KEY", "OPENAI_MODEL", "CREWAI_TRACING_ENABLED"):
    if secret_key in st.secrets and not os.getenv(secret_key):
        os.environ[secret_key] = str(st.secrets[secret_key])

from mega.crew import DEFAULT_MODEL, run_query_with_evidence
from mega.ingest import get_chroma_dir, main as run_ingestion

st.set_page_config(
    page_title="Mega — Dementia & Alzheimer's Multi-Agent RAG",
    page_icon="🧠",
    layout="wide",
)


@st.cache_resource(show_spinner="Indexing 13 Alzheimer's & dementia research PDFs (first-time setup)...")
def ensure_knowledge_base_ready() -> str:
    chroma_dir = get_chroma_dir()
    if not any(chroma_dir.iterdir()):
        run_ingestion()
    return str(chroma_dir)


ensure_knowledge_base_ready()

st.title("🧠 Alzheimer's & Dementia Research & Education Assistant")
st.caption(
    f"Grounded Multi-Agent RAG (ChromaDB + `text-embedding-3-small` + CrewAI on `{DEFAULT_MODEL}`) • "
    "Educational information only — not medical advice or a diagnosis."
)

SAMPLE_QUESTIONS = [
    "How does Alzheimer's differ from normal aging, and what do recent pipeline papers note about disease-modifying therapies?",
    "What are the main types of dementia mentioned in the NIA guides, and how can caregivers support daily routines?",
    "What key clinical trial pipeline figures and biomarker/disease-target categories appear in the research papers?",
]

with st.sidebar:
    st.header("Query Controls")
    category = st.selectbox(
        "Knowledge Base Category",
        options=["all", "patient_education", "clinical_research", "epidemiology_stats"],
        format_func=lambda x: {
            "all": "All Documents (13 PDFs)",
            "patient_education": "Patient Education (NIA Guides)",
            "clinical_research": "Clinical Research (Trial & Biomarker Papers)",
            "epidemiology_stats": "Epidemiology & Stats",
        }[x],
    )

    st.markdown("**Sample Questions**")
    for idx, sample in enumerate(SAMPLE_QUESTIONS):
        if st.button(sample, key=f"sample_{idx}", use_container_width=True):
            st.session_state["question_input"] = sample

if "question_input" not in st.session_state:
    st.session_state["question_input"] = SAMPLE_QUESTIONS[0]

question = st.text_area(
    "Ask a question about Alzheimer's disease, dementia, caregiving, or clinical research:",
    key="question_input",
    height=100,
)

if st.button("Run Multi-Agent Analysis", type="primary"):
    cleaned_q = question.strip()
    if not cleaned_q:
        st.warning("Please enter a question first.")
    else:
        with st.spinner("Running Evidence Retriever, Educator, and Safety Reviewer..."):
            try:
                output = run_query_with_evidence(question=cleaned_q, category=category)
                st.markdown("### Grounded Response")
                st.markdown(output["answer"])

                with st.expander("View Retrieved Source Passages"):
                    st.text(output["evidence"])
            except Exception as exc:
                st.error(f"Error running pipeline: {exc}")
