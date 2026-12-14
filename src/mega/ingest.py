import os
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

PROJECT_ROOT = Path("/Users/yashjajoria/Desktop/yash/Mega")
DOCS_DIR = PROJECT_ROOT / "data" / "docs"
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
COLLECTION_NAME = "dementia_alzheimers_kb"

CLINICAL_PAPERS = {
    "13195_2022_article_1015.pdf",
    "alz-22-e71142.pdf",
    "trc2-12-e70217.pdf",
    "trc2-12-e70251.pdf",
    "trc2-8-e12295.pdf",
}


def infer_category(filename: str) -> str:
    lower = filename.lower()
    if lower.startswith("fonseca_") or lower in CLINICAL_PAPERS:
        return "clinical_research"
    if lower.startswith("alz_assoc"):
        return "epidemiology_stats"
    return "patient_education"


def load_pdfs(docs_dir: Path) -> list[Document]:
    pdf_files = sorted(docs_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {docs_dir}")

    all_pages: list[Document] = []
    for pdf_path in pdf_files:
        reader = PdfReader(str(pdf_path))
        category = infer_category(pdf_path.name)
        extracted_pages = 0
        for page_idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            all_pages.append(
                Document(
                    page_content=text,
                    metadata={
                        "source_file": pdf_path.name,
                        "category": category,
                        "page": page_idx,
                    },
                )
            )
            extracted_pages += 1
        print(
            f"[LOADED] {pdf_path.name} "
            f"({extracted_pages}/{len(reader.pages)} text pages | category={category})"
        )

    return all_pages


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY missing. Check your .env file.")

    pages = load_pdfs(DOCS_DIR)
    if not pages:
        raise ValueError(f"No extractable text found in PDFs under {DOCS_DIR}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    print(f"[CHUNKED] Created {len(chunks)} chunks from {len(pages)} pages.")

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
    )
    print(
        f"[INDEXED] Stored {len(chunks)} chunks in {CHROMA_DIR} "
        f"(collection='{COLLECTION_NAME}')."
    )


if __name__ == "__main__":
    main()