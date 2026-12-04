from pathlib import Path
import pandas as pd

# Define file paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data/processed/extracted_pages.csv"
OUTPUT_FILE = BASE_DIR / "data/processed/cleaned_pages.csv"

# Load extracted PDF text
df = pd.read_csv(INPUT_FILE, keep_default_na=False)

# Define a text cleaning function
def clean_text(text):
    return " ".join(text.split())

# Apply cleaning to every page
df["clean_text"] = df["text"].apply(clean_text)

# Calculate character counts
df["clean_character_count"] = df["clean_text"].str.len()

original_count = df["character_count"].sum()
cleaned_count = df["clean_character_count"].sum()

reduction = (original_count - cleaned_count) / original_count * 100

# Save cleaned dataset
df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

# Display results
print("=== TEXT CLEANING SUMMARY ===")

print("Pages processed:", len(df))
print("Original characters:", original_count)
print("Cleaned characters:", cleaned_count)
print(f"Character reduction: {reduction:.2f}%")

print("\nEmpty pages:", (df["clean_text"] == "").sum())

print("\n=== CLEANED TEXT PREVIEW ===")
print(df.iloc[0]["clean_text"][:1000])

print("\nOutput saved to:")
print(OUTPUT_FILE)