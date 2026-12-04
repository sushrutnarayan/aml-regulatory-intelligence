from pathlib import Path
import hashlib
import pymupdf
import pandas as pd

# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

PDF_FILE = (
    BASE_DIR
    / "data/raw/versions/amla_final_2026.pdf"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data/processed/scenarios/amla_final_2026"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Check that the publication exists
if not PDF_FILE.exists():
    raise FileNotFoundError(
        f"Publication not found: {PDF_FILE}"
    )

# 3. Calculate the document fingerprint
document_hash = hashlib.sha256(
    PDF_FILE.read_bytes()
).hexdigest()

# 4. Extract and clean PDF pages
records = []

with pymupdf.open(PDF_FILE) as document:

    page_count = len(document)

    for page_number, page in enumerate(
        document,
        start=1
    ):

        raw_text = page.get_text(
            "text",
            sort=True
        )

        cleaned_text = " ".join(
            raw_text.split()
        )

        records.append({
            "source_id": "AMLA2026F",
            "source_file": PDF_FILE.name,
            "pdf_page": page_number,
            "text": raw_text,
            "clean_text": cleaned_text
        })

pages = pd.DataFrame(records)

# 5. Register regulatory metadata
metadata = pd.DataFrame([{
    "source_id": "AMLA2026F",
    "previous_source_id": "AMLA2026D",
    "authority": "AMLA",
    "title": (
        "Guidelines on ongoing monitoring "
        "of a business relationship"
    ),
    "legal_reference": "Article 26(5) AMLR",
    "version_date": "2026-11-27",
    "publication_date": "2026-12-02",
    "application_date": "2028-01-01",
    "legal_status": "Final guidelines",
    "assessment_scope": "Final readiness",
    "source_file": PDF_FILE.name,
    "source_url": (
        "https://www.amla.europa.eu/document/download/"
        "566dc3b5-6b3c-433b-80c2-e55d1380fa80_en"
        "?filename=Final+Report+-+Guidelines+under+"
        "26%285%29+AMLR.pdf"
    ),
    "page_count": page_count,
    "sha256": document_hash
}])

# 6. Export new publication data
pages.to_csv(
    OUTPUT_DIR / "final_extracted_pages.csv",
    index=False,
    encoding="utf-8"
)

metadata.to_csv(
    OUTPUT_DIR / "final_source_metadata.csv",
    index=False,
    encoding="utf-8"
)

# 7. Display ingestion results
print("=== NEW REGULATORY PUBLICATION ===")

print("Source ID: AMLA2026F")
print("Previous source ID: AMLA2026D")
print("Publication date: 2026-12-02")
print("Application date: 2028-01-01")

print("\nPages extracted:", page_count)

print(
    "Cleaned characters:",
    pages["clean_text"].str.len().sum()
)

print(
    "Empty pages:",
    (pages["clean_text"] == "").sum()
)

print("\nSHA-256 fingerprint:")
print(document_hash)

print("\n=== FIRST PAGE PREVIEW ===")
print(pages.iloc[0]["clean_text"][:1000])

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nNew publication registered successfully.")
print("Original assessment remains unchanged.")