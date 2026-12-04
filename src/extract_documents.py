from pathlib import Path
import pymupdf
import pandas as pd

# Define the project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Define input and output directories
RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

# Create a list to store extracted pages
records = []

# Find all PDF documents
pdf_files = sorted(RAW_DIR.glob("*.pdf"))

# Process each PDF
for pdf_path in pdf_files:

    print(f"\nProcessing: {pdf_path.name}")

    with pymupdf.open(pdf_path) as document:

        print(f"Number of pages: {len(document)}")

        # Process each page
        for page_number, page in enumerate(document, start=1):

            text = page.get_text("text", sort=True)

            records.append({
                "source_file": pdf_path.name,
                "pdf_page": page_number,
                "text": text,
                "character_count": len(text)
            })

# Convert the extracted records into a DataFrame
df = pd.DataFrame(records)

# Save the extracted data
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_path = OUTPUT_DIR / "extracted_pages.csv"

df.to_csv(output_path, index=False, encoding="utf-8")

# Display summary
print("\n=== EXTRACTION SUMMARY ===")
print("Documents processed:", len(pdf_files))
print("Pages extracted:", len(df))
print("Total characters:", df["character_count"].sum())

print("\nPages per document:")
print(df["source_file"].value_counts())

print("\nOutput saved to:")
print(output_path)

# Preview the extracted text
print("\n=== SAMPLE EXTRACTED TEXT ===")
print(df.iloc[0]["text"][:1000])