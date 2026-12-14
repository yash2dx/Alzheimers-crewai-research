# Alzheimer's & Dementia Multi-Agent RAG Assistant

An end-to-end, source-grounded Retrieval-Augmented Generation (RAG) and multi-agent orchestration system built on authoritative National Institute on Aging (NIA) guides, Alzheimer's Association epidemiology reports, and clinical trial pipeline research papers.

## Architecture

1. **Document Ingestion & Metadata Tagging (`src/mega/ingest.py`)**
   - Parses 13 PDF documents (485 pages) via `pypdf` and splits text into 1,759 overlapping chunks (`chunk_size=1000`, `chunk_overlap=150`) with `RecursiveCharacterTextSplitter`.
   - Tags every chunk with `source_file`, `page`, and `category` (`patient_education`, `clinical_research`, `epidemiology_stats`) in a persistent ChromaDB vector store (`text-embedding-3-small`).
2. **Metadata-Filtered Retrieval Tool (`src/mega/tools.py`)**
   - Exposes a CrewAI `@tool` (`search_dementia_knowledge_base`) supporting category-scoped semantic search with inline `[source_file | page]` citations.
3. **Sequential 3-Agent CrewAI Pipeline (`src/mega/crew.py`)**
   - **Dementia Evidence Retriever:** Queries ChromaDB and extracts grounded facts with page-level citations.
   - **Alzheimer's & Dementia Information Specialist:** Synthesizes retrieved passages into structured educational or clinical research summaries.
   - **Grounding & Non-Diagnostic Safety Reviewer:** Audits claims against retrieved context, preserves citations, and appends a non-diagnostic informational disclaimer.
4. **Interactive UI & Automated Evaluation (`app.py`, `src/mega/eval.py`)**
   - Streamlit interface featuring category filters, one-click sample prompts, and an expandable **Retrieved Source Passages** inspector.
   - Automated benchmark script verifying retrieval coverage, citation presence, and safety disclaimer compliance.

## Setup & Usage

```bash
# 1. Install dependencies with uv
uv sync

# 2. Configure environment variables
cp .env.example .env
# Add OPENAI_API_KEY=your_key_here (defaults to gpt-4o-mini)

# 3. Ingest PDFs into ChromaDB (run once)
uv run python -m mega.ingest

# 4. Launch the Streamlit app
uv run streamlit run app.py

# 5. Run automated grounding & disclaimer checks
uv run python -m mega.eval