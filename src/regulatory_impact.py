from pathlib import Path
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data/processed"

OUTPUT_DIR = (
    PROCESSED_DIR / "scenarios/amla_final_2026"
)

# 2. Load regulatory change register
changes = pd.read_csv(
    OUTPUT_DIR / "regulatory_change_register.csv",
    keep_default_na=False
)

reviews = pd.read_csv(
    BASE_DIR / "data/regulatory/final_impact_reviews.csv",
    keep_default_na=False
)

# Load original bank information
controls = pd.read_csv(
    BASE_DIR / "data/bank/internal_controls.csv"
)

risks = pd.read_csv(
    BASE_DIR / "data/bank/risk_assessment.csv"
)

# Load previous gap assessment
previous = pd.read_csv(
    PROCESSED_DIR / "gap_analysis.csv",
    keep_default_na=False
)

metadata = pd.read_csv(
    OUTPUT_DIR / "final_source_metadata.csv"
)

# 3. Validate input data
assert changes["final_requirement_id"].is_unique
assert reviews["final_requirement_id"].is_unique
assert controls["control_id"].is_unique

assert set(changes["final_requirement_id"]) == set(
    reviews["final_requirement_id"]
)

assert changes["excerpt_verified"].astype(
    str
).str.lower().eq("true").all()

selected_ids = reviews.loc[
    reviews["selected_control_id"] != "",
    "selected_control_id"
]

assert selected_ids.isin(
    controls["control_id"]
).all()

# 4. Load the pretrained semantic model
MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)

# 5. Encode final expectations and controls
requirement_embeddings = model.encode(
    changes["final_expectation"].tolist(),
    normalize_embeddings=True
)

control_embeddings = model.encode(
    controls["control_description"].tolist(),
    normalize_embeddings=True
)

# 6. Calculate all pairwise similarities
matrix = cosine_similarity(
    requirement_embeddings,
    control_embeddings
)

scores = pd.DataFrame(
    matrix,
    index=changes["final_requirement_id"],
    columns=controls["control_id"]
)

scores.index.name = "final_requirement_id"

matches = scores.reset_index().melt(
    id_vars="final_requirement_id",
    var_name="control_id",
    value_name="semantic_similarity"
)

# 7. Rank candidate controls
matches = matches.sort_values(
    [
        "final_requirement_id",
        "semantic_similarity",
        "control_id"
    ],
    ascending=[True, False, True]
)

matches["rank"] = (
    matches.groupby(
        "final_requirement_id"
    ).cumcount() + 1
)

# 8. Combine regulatory changes and analyst reviews
impact = changes.merge(
    reviews,
    on="final_requirement_id",
    validate="one_to_one"
)

# 9. Add the previous gap assessment
previous_details = previous[[
    "requirement_id",
    "selected_control_id",
    "documented_coverage",
    "remediation_priority",
    "recommended_action"
]].rename(columns={
    "requirement_id": "draft_requirement_id",
    "selected_control_id": "previous_control_id",
    "documented_coverage": "previous_coverage",
    "remediation_priority": "previous_priority",
    "recommended_action": "previous_action"
})

impact = impact.merge(
    previous_details,
    on="draft_requirement_id",
    how="left",
    validate="many_to_one"
)

# 10. Add the AI's best candidate
best = matches[
    matches["rank"] == 1
].rename(columns={
    "control_id": "ai_control_id",
    "semantic_similarity": "ai_control_similarity"
})

impact = impact.merge(
    best[[
        "final_requirement_id",
        "ai_control_id",
        "ai_control_similarity"
    ]],
    on="final_requirement_id",
    validate="one_to_one"
)

# 11. Add the AI's top three candidates
top_three = matches[
    matches["rank"] <= 3
]

candidate_lists = (
    top_three.groupby(
        "final_requirement_id"
    )["control_id"]
    .agg(" | ".join)
    .rename("ai_top_three")
    .reset_index()
)

impact = impact.merge(
    candidate_lists,
    on="final_requirement_id",
    validate="one_to_one"
)

# 12. Add scores for the human-selected control
selected_scores = matches.rename(columns={
    "control_id": "selected_control_id",
    "rank": "selected_control_rank"
})

impact = impact.merge(
    selected_scores,
    on=[
        "final_requirement_id",
        "selected_control_id"
    ],
    how="left",
    validate="one_to_one"
)

# 13. Add internal control details
control_details = controls[[
    "control_id",
    "control_name",
    "control_description",
    "evidence_status"
]].rename(columns={
    "control_id": "selected_control_id"
})

impact = impact.merge(
    control_details,
    on="selected_control_id",
    how="left",
    validate="many_to_one"
)

# 14. Add risk information
impact = impact.merge(
    risks[[
        "risk_id",
        "risk_category",
        "residual_risk"
    ]],
    on="risk_id",
    validate="many_to_one"
)

# 15. Add publication metadata
impact = impact.merge(
    metadata[[
        "source_id",
        "source_url",
        "publication_date",
        "application_date",
        "legal_status",
        "sha256"
    ]],
    on="source_id",
    validate="many_to_one"
)

# 16. Calculate remediation priority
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
        return "High" if risk == "High" else "Medium"

    if coverage == "Partial":
        return "Medium" if risk == "High" else "Low"

    return "Review required"


impact["remediation_priority"] = impact.apply(
    assign_priority,
    axis=1
)

# 17. Record implementation limitations
impact["implementation_effectiveness"] = "Not tested"

impact["review_status"] = (
    "Draft - human validation required"
)

impact["evidence_status"] = impact[
    "evidence_status"
].fillna("No control selected")

impact["assessment_scope"] = "Final readiness"

# 18. Create the updated remediation roadmap
roadmap = impact[[
    "final_requirement_id",
    "draft_requirement_id",
    "change_type",
    "impact_type",
    "selected_control_id",
    "previous_priority",
    "remediation_priority",
    "previous_action",
    "recommended_action",
    "proposed_owner",
    "application_date"
]].copy()

# 19. Export scenario results
matches.to_csv(
    OUTPUT_DIR / "final_control_matches.csv",
    index=False
)

impact.to_csv(
    OUTPUT_DIR / "regulatory_impact_assessment.csv",
    index=False
)

roadmap.to_csv(
    OUTPUT_DIR / "final_remediation_roadmap.csv",
    index=False
)

# 20. Display results
print("=== REGULATORY IMPACT ASSESSMENT ===")

print("Final expectations:", len(changes))
print("Internal controls:", len(controls))
print("Total control comparisons:", len(matches))

print("\n=== IMPACT ASSESSMENT DETAILS ===")

print(impact[[
    "final_requirement_id",
    "change_type",
    "ai_control_id",
    "selected_control_id",
    "selected_control_rank",
    "remediation_priority"
]].to_string(index=False))

print("\n=== REMEDIATION IMPACT ===")

print(impact["impact_type"].value_counts())

print("\n=== DOCUMENTED COVERAGE ===")

print(impact["documented_coverage"].value_counts())

print("\n=== REMEDIATION PRIORITIES ===")

print(impact["remediation_priority"].value_counts())

print("\n=== HIGH-PRIORITY FINAL READINESS FINDINGS ===")

high_priority = impact[
    impact["remediation_priority"] == "High"
]

print(high_priority[[
    "final_requirement_id",
    "impact_type",
    "proposed_owner"
]].to_string(index=False))

print("\nRegulatory impact assessment saved.")
print("Original baseline remains unchanged.")