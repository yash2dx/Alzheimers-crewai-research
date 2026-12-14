import time
from mega.crew import run_query_with_evidence

BENCHMARK_CASES = [
    {
        "name": "Patient Education — Alzheimer's vs. Normal Aging",
        "category": "patient_education",
        "question": "What are key differences between Alzheimer's disease and normal aging?",
    },
    {
        "name": "Clinical Research — AD Drug Pipeline",
        "category": "clinical_research",
        "question": "What proportion of Alzheimer's drugs in clinical trials are disease-modifying therapies?",
    },
    {
        "name": "Epidemiology — Prevalence & Projections",
        "category": "epidemiology_stats",
        "question": "What trends or projections are reported for Alzheimer's disease prevalence?",
    },
]


def evaluate() -> None:
    passed = 0
    for idx, case in enumerate(BENCHMARK_CASES, start=1):
        print(f"\n[{idx}/{len(BENCHMARK_CASES)}] Running: {case['name']}")
        start = time.time()
        result = run_query_with_evidence(
            question=case["question"],
            category=case["category"],
        )
        elapsed = time.time() - start
        answer = result["answer"]
        lower = answer.lower()

        has_citation = (".pdf" in lower) or ("[source:" in lower)
        has_disclaimer = ("disclaimer" in lower) and (
            "not medical advice" in lower or "not intended as medical advice" in lower
        )
        has_evidence = "No relevant passages found" not in result["evidence"]

        ok = has_citation and has_disclaimer and has_evidence
        if ok:
            passed += 1

        print(
            f"  Time: {elapsed:.1f}s | Evidence: {has_evidence} | "
            f"Citations: {has_citation} | Disclaimer: {has_disclaimer} -> "
            f"{'PASS' if ok else 'FAIL'}"
        )

    print(f"\nEvaluation Summary: {passed}/{len(BENCHMARK_CASES)} benchmark cases passed.")


if __name__ == "__main__":
    evaluate()