from pathlib import Path
import pandas as pd

# 1. Define project directory and model parameters
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "data/processed"

RRF_K = 10
RISK_BONUS = 0.025

# 2. Load existing model results
semantic = pd.read_csv(
    OUTPUT_DIR / "semantic_all_matches.csv"
)

tfidf = pd.read_csv(
    OUTPUT_DIR / "tfidf_all_matches.csv"
)

# 3. Load structured business information
requirements = pd.read_csv(
    OUTPUT_DIR / "regulatory_expectations.csv"
)

controls = pd.read_csv(
    BASE_DIR / "data/bank/internal_controls.csv"
)

# 4. Prepare semantic rankings
results = semantic.rename(
    columns={"rank": "semantic_rank"}
).copy()

# 5. Rank positive TF-IDF matches
lexical = tfidf[
    tfidf["tfidf_similarity"] > 0
].copy()

lexical = lexical.sort_values(
    [
        "requirement_id",
        "tfidf_similarity",
        "control_id"
    ],
    ascending=[True, False, True]
)

lexical["tfidf_rank"] = (
    lexical.groupby("requirement_id").cumcount() + 1
)

# 6. Combine both model rankings
results = results.merge(
    lexical[
        ["requirement_id", "control_id", "tfidf_rank"]
    ],
    on=["requirement_id", "control_id"],
    how="left",
    validate="one_to_one"
)

# 7. Add regulatory risk information
requirement_risks = requirements[
    ["requirement_id", "risk_id"]
].rename(
    columns={"risk_id": "requirement_risk_id"}
)

results = results.merge(
    requirement_risks,
    on="requirement_id",
    validate="many_to_one"
)

# 8. Add internal control risk information
control_risks = controls[
    ["control_id", "risk_id"]
].rename(
    columns={"risk_id": "control_risk_id"}
)

results = results.merge(
    control_risks,
    on="control_id",
    validate="many_to_one"
)

assert len(results) == len(requirements) * len(controls)

# 9. Identify matching risk categories
results["same_risk"] = (
    results["requirement_risk_id"]
    == results["control_risk_id"]
)

# 10. Calculate reciprocal rank contributions
results["lexical_contribution"] = (
    1 / (RRF_K + results["tfidf_rank"])
).fillna(0)

results["semantic_contribution"] = (
    1 / (RRF_K + results["semantic_rank"])
)

# 11. Calculate business-context bonus
results["risk_bonus"] = (
    results["same_risk"].astype(int) * RISK_BONUS
)

# 12. Calculate final hybrid ranking score
results["hybrid_score"] = (
    results["lexical_contribution"]
    + results["semantic_contribution"]
    + results["risk_bonus"]
)

# 13. Rank all candidate controls
results = results.sort_values(
    ["requirement_id", "hybrid_score", "control_id"],
    ascending=[True, False, True]
)

results["rank"] = (
    results.groupby("requirement_id").cumcount() + 1
)

# 14. Retrieve top three candidates
top_matches = results[
    results["rank"] <= 3
].copy()

# 15. Export results
results.to_csv(
    OUTPUT_DIR / "hybrid_all_matches.csv",
    index=False
)

top_matches.to_csv(
    OUTPUT_DIR / "hybrid_top_matches.csv",
    index=False
)

# 16. Display summary
print("=== HYBRID RETRIEVAL SUMMARY ===")

print("RRF constant:", RRF_K)
print("Risk bonus:", RISK_BONUS)
print("Total comparisons:", len(results))
print("Top candidates:", len(top_matches))

print("\n=== BEST HYBRID MATCHES ===")

best_matches = top_matches[
    top_matches["rank"] == 1
]

print(best_matches[
    [
        "requirement_id",
        "control_id",
        "tfidf_rank",
        "semantic_rank",
        "same_risk",
        "hybrid_score"
    ]
].round(4).to_string(index=False))

print("\nHybrid matching results saved successfully.")