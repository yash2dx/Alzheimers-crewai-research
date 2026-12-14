import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from crewai.tools import tool

load_dotenv()

PROJECT_ROOT = Path("/Users/yashjajoria/Desktop/yash/Mega")
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
COLLECTION_NAME = "dementia_alzheimers_kb"


def get_vectorstore() -> Chroma:
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY missing. Check your .env file.")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


def retrieve_evidence(query: str, category: Optional[str] = None, k: int = 5) -> str:
    """Query ChromaDB and return formatted passages with source citations."""
    vs = get_vectorstore()
    search_kwargs = {"k": k}
    if category and category in {"clinical_research", "patient_education", "epidemiology_stats"}:
        search_kwargs["filter"] = {"category": category}

    docs = vs.similarity_search(query, **search_kwargs)
    if not docs:
        return "No relevant passages found in the knowledge base."

    formatted = []
    for i, doc in enumerate(docs, start=1):
        src = doc.metadata.get("source_file", "unknown")
        page = doc.metadata.get("page", "?")
        cat = doc.metadata.get("category", "general")
        formatted.append(
            f"[Passage {i} | Source: {src} | Page: {page} | Category: {cat}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted)


@tool("search_dementia_knowledge_base")
def search_dementia_knowledge_base(query: str, category: str = "all") -> str:
    """
    Search the verified Alzheimer's and dementia knowledge base.
    Args:
        query: Specific question or clinical/educational concept to look up.
        category: Optional filter - 'clinical_research' (UNLV Fonseca trial/biomarker papers),
                  'patient_education' (NIA dementia guides), 'epidemiology_stats', or 'all'.
    """
    cat_filter = None if category == "all" else category
    return retrieve_evidence(query=query, category=cat_filter, k=5)


if __name__ == "__main__":
    print("=== Test 1: Patient Education Query ===")
    print(retrieve_evidence("What is the difference between dementia and Alzheimer's disease?", category="patient_education", k=3))
    print("\n=== Test 2: Clinical Research Query (Fonseca UNLV Papers) ===")
    print(retrieve_evidence("How many drugs and clinical trials are in the 2026 Alzheimer's pipeline?", category="clinical_research", k=3))