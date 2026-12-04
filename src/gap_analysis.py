from pathlib import Path
import pandas as pd

# 1. Define project directory
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "data/processed"

# 2. Load regulatory expectations
requirements = pd.read_csv(
    OUTPUT_DIR / "regulatory_expectations.csv"
)

# 3. Load human analyst reviews
reviews = pd.read_csv(
    BASE_DIR / "data/regulatory/analyst_reviews.csv",
    keep_default_na=False
)

# 4. Load internal controls
controls = pd.read_csv(
    BASE_DIR / "data/bank/internal_controls.csv"
)

# 5. Load hybrid model results
hybrid = pd.read_csv(
    OUTPUT_DIR / "hybrid_all_matches.csv"
)

# 6. Validate analyst reviews
assert reviews["requirement_id"].is_unique

assert set(reviews["requirement_id"]) == set(
    requirements["requirement_id"]
)

selected_ids = reviews.loc[
    reviews["selected_control_id"] != "",
    "selected_control_id"
]

assert selected_ids.isin(
    controls["control_id"]
).all()

assert reviews["documented_coverage"].isin([
    "Full",
    "Partial",
    "Not demonstrated",
    "Pending applicability"
]).all()

assert reviews["applicability"].isin([
    "In scope",
    "Conditional",
    "Out of scope"
]).all()

# 7. Combine expectations and analyst reviews
df = requirements.merge(
    reviews,
    on="requirement_id",
    how="left",
    validate="one_to_one"
)

# 8. Retrieve the AI's best candidate
ai_best = hybrid[
    hybrid["rank"] == 1
][[
    "requirement_id",
    "control_id",
    "control_name",
    "hybrid_score"
]].rename(columns={
    "control_id": "ai_control_id",
    "control_name": "ai_control_name",
    "hybrid_score": "ai_hybrid_score"
})

df = df.merge(
    ai_best,
    on="requirement_id",
    how="left",
    validate="one_to_one"
)

# 9. Retrieve the AI's top three candidates
top_three = hybrid[
    hybrid["rank"] <= 3
].sort_values(
    ["requirement_id", "rank"]
)

candidate_lists = (
    top_three.groupby("requirement_id")["control_id"]
    .agg(" | ".join)
    .rename("ai_top_three")
    .reset_index()
)

df = df.merge(
    candidate_lists,
    on="requirement_id",
    how="left",
    validate="one_to_one"
)

# 10. Add details of analyst-selected controls
control_details = controls[[
    "control_id",
    "control_name",
    "control_description",
    "evidence_status"
]].rename(columns={
    "control_id": "selected_control_id"
})

df = df.merge(
    control_details,
    on="selected_control_id",
    how="left",
    validate="many_to_one"
)

# 11. Retrieve scores for analyst-selected controls
selected_scores = hybrid[[
    "requirement_id",
    "control_id",
    "rank",
    "semantic_similarity",
    "tfidf_similarity",
    "hybrid_score"
]].rename(columns={
    "control_id": "selected_control_id",
    "rank": "selected_control_rank"
})

df = df.merge(
    selected_scores,
    on=["requirement_id", "selected_control_id"],
    how="left",
    validate="one_to_one"
)

# 12. Identify human overrides
def review_decision(row):

    if row["selected_control_id"] == "":
        return "No control selected"

    if row["selected_control_id"] == row["ai_control_id"]:
        return "AI Top 1 accepted"

    if row["selected_control_rank"] <= 3:
        return "Alternative Top 3 selected"

    return "Control outside Top 3 selected"


df["review_decision"] = df.apply(
    review_decision,
    axis=1
)

# 13. Assess preliminary remediation priority
def assign_priority(row):

    coverage = row["documented_coverage"]
    risk = row["residual_risk"]

    if row["applicability"] == "Out of scope":
        return "Not applicable"

    if row["applicability"] == "Conditional":
        return "Scope review"

    if coverage == "Pending applicability":
        return "Scope review"

    if coverage == "Full":
        return "Monitor"

    if coverage == "Not demonstrated":
        if risk == "High":
            return "High"
        return "Medium"

    if coverage == "Partial":
        if risk == "High":
            return "Medium"
        return "Low"

    return "Review required"


df["remediation_priority"] = df.apply(
    assign_priority,
    axis=1
)

# 14. Record assessment limitations
df["implementation_effectiveness"] = "Not tested"

df["review_status"] = (
    "Draft - human validation required"
)

df["evidence_status"] = df[
    "evidence_status"
].fillna("No control selected")

# 15. Export the complete gap register
df.to_csv(
    OUTPUT_DIR / "gap_analysis.csv",
    index=False,
    encoding="utf-8"
)

# 16. Display summary
print("=== REGULATORY GAP ANALYSIS ===")

print("Expectations assessed:", len(df))

print("\n=== DOCUMENTED COVERAGE ===")
print(df["documented_coverage"].value_counts())

print("\n=== REMEDIATION PRIORITIES ===")
print(df["remediation_priority"].value_counts())

print("\n=== AI REVIEW DECISIONS ===")
print(df["review_decision"].value_counts())

# 17. Separate baseline and draft assessments
print("\n=== COVERAGE BY REGULATORY SCOPE ===")

coverage_summary = pd.crosstab(
    df["assessment_scope"],
    df["documented_coverage"]
)

print(coverage_summary.to_string())

# 18. Display high-priority findings
high_priority = df[
    df["remediation_priority"] == "High"
]

print("\n=== HIGH-PRIORITY FINDINGS ===")

print(high_priority[[
    "requirement_id",
    "assessment_scope",
    "selected_control_id",
    "documented_coverage",
    "residual_risk"
]].to_string(index=False))

print("\nGap analysis saved successfully.")