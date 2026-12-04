from pathlib import Path
import pandas as pd

# 1. Define the project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# 2. Load input datasets
sources = pd.read_csv(
    BASE_DIR / "data/regulatory/sources.csv",
    keep_default_na=False
)

expectations = pd.read_csv(
    BASE_DIR / "data/regulatory/expectations.csv"
)

risks = pd.read_csv(
    BASE_DIR / "data/bank/risk_assessment.csv"
)

pages = pd.read_csv(
    BASE_DIR / "data/processed/cleaned_pages.csv",
    keep_default_na=False
)

# 3. Validate identifiers
assert sources["source_id"].is_unique
assert expectations["requirement_id"].is_unique
assert risks["risk_id"].is_unique

assert expectations["source_id"].isin(
    sources["source_id"]
).all()

assert expectations["risk_id"].isin(
    risks["risk_id"]
).all()

# 4. Join expectations with source metadata
df = expectations.merge(
    sources,
    on="source_id",
    how="left",
    validate="many_to_one"
)

# 5. Add risk information
df = df.merge(
    risks[["risk_id", "risk_category", "residual_risk"]],
    on="risk_id",
    how="left",
    validate="many_to_one"
)

# 6. Define a source validation function
def validate_excerpt(row):

    selected_pages = pages[
        (pages["source_file"] == row["source_file"])
        & (
            pages["pdf_page"].between(
                row["pdf_page_start"],
                row["pdf_page_end"]
            )
        )
    ].sort_values("pdf_page")

    expected_pages = (
        row["pdf_page_end"] - row["pdf_page_start"] + 1
    )

    if len(selected_pages) != expected_pages:
        return False

    source_text = " ".join(selected_pages["clean_text"])
    excerpt = " ".join(row["original_text"].split())

    return excerpt in source_text

# 7. Validate every original excerpt
df["excerpt_verified"] = df.apply(
    validate_excerpt,
    axis=1
)

# 8. Export the combined regulatory dataset
output_path = (
    BASE_DIR / "data/processed/regulatory_expectations.csv"
)

df.to_csv(
    output_path,
    index=False,
    encoding="utf-8"
)

# 9. Display summary
print("=== REGULATORY EXPECTATION REGISTER ===")

print("Total expectations:", len(df))
print("Regulatory sources:", df["source_id"].nunique())

print("\nExpectations by authority:")
print(df["authority"].value_counts())

print("\nExpectations by assessment scope:")
print(df["assessment_scope"].value_counts())

print("\nSource excerpt verification:")
print(df["excerpt_verified"].value_counts())

# 10. Identify excerpts requiring manual review
unverified = df[~df["excerpt_verified"]]

if not unverified.empty:
    print("\n=== EXCERPTS REQUIRING REVIEW ===")

    print(unverified[
        ["requirement_id", "source_file", "pdf_page_start"]
    ].to_string(index=False))

print("\nOutput saved to:")
print(output_path)