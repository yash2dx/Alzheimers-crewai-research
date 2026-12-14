import os
import ssl
import urllib.request

DOCS_DIR = os.path.join("data", "docs")
os.makedirs(DOCS_DIR, exist_ok=True)

DIRECT_PDFS = {
    "nia_alzheimers_fact_sheet.pdf": "https://order.nia.nih.gov/sites/default/files/2024-07/nia-alzheimers-fact-sheet.pdf",
    "nia_understanding_alzheimers_booklet.pdf": "https://order.nia.nih.gov/sites/default/files/2024-06/understanding-alzheimers-disease-nia_0.pdf",
    "nia_the_dementias_hope_through_research.pdf": "https://order.nia.nih.gov/sites/default/files/2021-11/dementia-hope-through-research.pdf",
    "nia_understanding_memory_loss.pdf": "https://order.nia.nih.gov/sites/default/files/2024-08/understanding-memory-loss.pdf",
    "nia_frontotemporal_disorders.pdf": "https://order.nia.nih.gov/sites/default/files/2024-05/frontotemporal-disorders.pdf",
    "nia_lewy_body_dementia.pdf": "https://order.nia.nih.gov/sites/default/files/2024-04/lewy-body-dementia-nia.pdf",
    "nia_caring_for_person_with_alzheimers.pdf": "https://order.nia.nih.gov/sites/default/files/2024-03/caring-for-a-Person-with-alzheimers-disease.pdf",
    "alz_assoc_2026_facts_and_figures.pdf": "https://www.alz.org/getmedia/ef8f48f9-ad36-48ea-87f9-b74034635c1e/alzheimers-facts-and-figures.pdf",
}

FONSECA_PMC_PAPERS = {
    "fonseca_2026_ad_drug_pipeline.pdf": "https://pmc.ncbi.nlm.nih.gov/articles/PMC13140253/pdf/",
    "fonseca_2026_biomarkers_ad_trials.pdf": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12914139/pdf/",
    "fonseca_2025_ad_drug_pipeline.pdf": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12902793/pdf/",
    "fonseca_2022_basket_trials_ndd.pdf": "https://pmc.ncbi.nlm.nih.gov/articles/PMC9131689/pdf/",
    "fonseca_2022_ad_drug_pipeline.pdf": "https://pmc.ncbi.nlm.nih.gov/articles/PMC9066743/pdf/",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/pdf,*/*",
}
SSL_CTX = ssl._create_unverified_context()


def download_file(filename: str, url: str) -> bool:
    dest = os.path.join(DOCS_DIR, filename)
    if os.path.exists(dest) and os.path.getsize(dest) > 10_000:
        print(f"[SKIP] Already exists: {filename}")
        return True
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=30, context=SSL_CTX) as resp:
            data = resp.read()
        if not data.startswith(b"%PDF"):
            print(f"[MANUAL] {filename} did not return raw PDF -> open in browser: {url}")
            return False
        with open(dest, "wb") as f:
            f.write(data)
        print(f"[OK]   {filename} ({len(data) // 1024} KB)")
        return True
    except Exception as e:
        print(f"[MANUAL] {filename} ({e}) -> open in browser: {url}")
        return False


if __name__ == "__main__":
    print("=== Downloading NIA & Alzheimer's Association PDFs ===")
    for name, link in DIRECT_PDFS.items():
        download_file(name, link)

    print("\n=== Downloading Dr. Fonseca (UNLV) Open-Access PMC PDFs ===")
    for name, link in FONSECA_PMC_PAPERS.items():
        download_file(name, link)