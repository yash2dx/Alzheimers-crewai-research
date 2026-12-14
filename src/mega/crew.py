import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Ensure CrewAI writes internal storage/logs to a writable directory on cloud hosts
_storage_dir = Path(tempfile.gettempdir()) / "crewai_storage"
_storage_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("CREWAI_STORAGE_DIR", str(_storage_dir))
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

from crewai import Agent, Crew, LLM, Process, Task
from mega.tools import retrieve_evidence, search_dementia_knowledge_base

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def build_crew() -> Crew:
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY missing. Check your .env file or Streamlit Secrets.")

    llm = LLM(model=f"openai/{DEFAULT_MODEL}", temperature=0.2)

    retriever = Agent(
        role="Dementia Evidence Retriever",
        goal="Retrieve accurate, source-grounded passages from the Alzheimer's and dementia knowledge base.",
        backstory=(
            "You search verified NIA, Alzheimer's Association, and clinical trial research documents "
            "using `search_dementia_knowledge_base`. Never guess or fabricate facts not present in retrieved text."
        ),
        tools=[search_dementia_knowledge_base],
        llm=llm,
        verbose=False,
    )

    educator = Agent(
        role="Alzheimer's & Dementia Information Specialist",
        goal="Present clear, accurate, well-structured educational and research summaries grounded in retrieved evidence.",
        backstory=(
            "You explain memory loss, dementia types, caregiving considerations, and clinical trial findings "
            "clearly and empathetically while keeping every statement faithful to the retrieved passages."
        ),
        llm=llm,
        verbose=False,
    )

    reviewer = Agent(
        role="Grounding & Non-Diagnostic Safety Reviewer",
        goal="Ensure accuracy to retrieved sources, include citations, and append a clear non-diagnostic disclaimer.",
        backstory=(
            "You review drafts against retrieved evidence to remove unsupported claims, keep source filenames "
            "and page numbers clear, and ensure the response is strictly informational rather than medical diagnosis."
        ),
        llm=llm,
        verbose=False,
    )

    retrieve_task = Task(
        description=(
            "Use `search_dementia_knowledge_base` to gather evidence for the user's question: '{question}'. "
            "Run targeted searches across relevant categories if helpful, and list key findings with exact "
            "source filenames and page numbers."
        ),
        expected_output="Structured bulleted notes with exact quotes/facts and [source_file, page] citations.",
        agent=retriever,
    )

    educate_task = Task(
        description=(
            "Using only the retrieved evidence for '{question}', write a clear, helpful response covering "
            "key takeaways, practical context, or research details as relevant. Preserve exact source citations."
        ),
        expected_output="A clear, well-organized draft answer with inline source citations.",
        agent=educator,
        context=[retrieve_task],
    )

    review_task = Task(
        description=(
            "Review the draft answer for '{question}' against the retrieved evidence. Remove or soften any "
            "claim not supported by the retrieved text, preserve source citations, and end with a concise "
            "disclaimer stating this information is educational and not medical advice or a diagnosis."
        ),
        expected_output="Final grounded response with citations and a non-diagnostic medical disclaimer.",
        agent=reviewer,
        context=[retrieve_task, educate_task],
    )

    return Crew(
        agents=[retriever, educator, reviewer],
        tasks=[retrieve_task, educate_task, review_task],
        process=Process.sequential,
        verbose=False,
    )


def run_query_with_evidence(question: str, category: str = "all") -> dict[str, str]:
    cat_filter = None if category == "all" else category
    evidence = retrieve_evidence(query=question, category=cat_filter, k=5)
    scoped_question = (
        question
        if category == "all"
        else f"{question} (Focus primarily on category='{category}' when calling `search_dementia_knowledge_base`.)"
    )
    crew = build_crew()
    result = crew.kickoff(inputs={"question": scoped_question})
    return {"answer": str(result), "evidence": evidence}


def run_query(question: str) -> str:
    return run_query_with_evidence(question=question, category="all")["answer"]


if __name__ == "__main__":
    sample_q = (
        "How does Alzheimer's differ from normal aging, and what do recent "
        "pipeline papers note about disease-modifying therapies?"
    )
    print(run_query(sample_q))
