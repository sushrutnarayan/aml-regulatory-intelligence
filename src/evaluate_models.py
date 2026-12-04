from pathlib import Path
import pandas as pd

# 1. Define project directory
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "data/processed"

# 2. Load human reference labels
reference = pd.read_csv(
    BASE_DIR / "data/regulatory/evaluation_pairs.csv"
)

assert reference["requirement_id"].is_unique

# 3. Define all models and their output files
models = {
    "TF-IDF": "tfidf_top_matches.csv",
    "Semantic": "semantic_top_matches.csv",
    "Hybrid": "hybrid_top_matches.csv"
}

# 4. Define reusable evaluation function
def evaluate_model(matches, model_name):

    ranked_matches = matches[
        ["requirement_id", "control_id", "rank"]
    ]

    evaluation = reference.merge(
        ranked_matches,
        left_on=[
            "requirement_id",
            "expected_control_id"
        ],
        right_on=[
            "requirement_id",
            "control_id"
        ],
        how="left",
        validate="one_to_one"
    )

    evaluation["hit_at_1"] = (
        evaluation["rank"] == 1
    )

    evaluation["hit_at_3"] = (
        evaluation["rank"].between(1, 3)
    )

    evaluation["reciprocal_rank"] = (
        1 / evaluation["rank"]
    ).where(
        evaluation["hit_at_3"], 0
    ).fillna(0)

    evaluation["model"] = model_name

    metrics = {
        "model": model_name,
        "evaluated_requirements": len(evaluation),
        "recall_at_1": evaluation["hit_at_1"].mean(),
        "recall_at_3": evaluation["hit_at_3"].mean(),
        "mrr_at_3": evaluation["reciprocal_rank"].mean()
    }

    return evaluation, metrics


# 5. Create empty lists for evaluation results
all_evaluations = []
all_metrics = []

# 6. Evaluate every model automatically
for model_name, filename in models.items():

    matches = pd.read_csv(
        OUTPUT_DIR / filename
    )

    evaluation, metrics = evaluate_model(
        matches,
        model_name
    )

    all_evaluations.append(evaluation)
    all_metrics.append(metrics)

# 7. Combine results
details = pd.concat(
    all_evaluations,
    ignore_index=True
)

summary = pd.DataFrame(all_metrics)

# 8. Create side-by-side rank comparison
comparison = details.pivot(
    index=[
        "requirement_id",
        "expected_control_id"
    ],
    columns="model",
    values="rank"
).reset_index()

# 9. Display evaluation results
print("=== MODEL EVALUATION SUMMARY ===")

print(summary.round(4).to_string(index=False))

print("\n=== REFERENCE CONTROL RANKS ===")

print(comparison.to_string(index=False))

# 10. Save results
summary.to_csv(
    OUTPUT_DIR / "model_evaluation_summary.csv",
    index=False
)

details.to_csv(
    OUTPUT_DIR / "model_evaluation_details.csv",
    index=False
)

comparison.to_csv(
    OUTPUT_DIR / "model_rank_comparison.csv",
    index=False
)

print("\nEvaluation results saved successfully.")
