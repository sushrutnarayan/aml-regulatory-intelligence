from pathlib import Path
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Define project directory
BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "data/processed"

MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

# 2. Load input datasets
requirements = pd.read_csv(
    OUTPUT_DIR / "regulatory_expectations.csv"
)

controls = pd.read_csv(
    BASE_DIR / "data/bank/internal_controls.csv"
)

assert requirements["requirement_id"].is_unique
assert controls["control_id"].is_unique

assert requirements["excerpt_verified"].astype(
    str
).str.lower().eq("true").all()

# 3. Load pretrained multilingual model
print("Loading semantic embedding model...")

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)

# 4. Generate embeddings
print("Generating regulatory expectation embeddings...")

requirement_embeddings = model.encode(
    requirements["expectation"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)

print("Generating internal control embeddings...")

control_embeddings = model.encode(
    controls["control_description"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)

# 5. Save numerical embeddings
np.save(
    OUTPUT_DIR / "requirement_embeddings.npy",
    requirement_embeddings
)

np.save(
    OUTPUT_DIR / "control_embeddings.npy",
    control_embeddings
)

# 6. Calculate all pairwise similarities
similarity_matrix = cosine_similarity(
    requirement_embeddings,
    control_embeddings
)

# 7. Convert similarity matrix into a DataFrame
scores = pd.DataFrame(
    similarity_matrix,
    index=requirements["requirement_id"],
    columns=controls["control_id"]
)

scores.index.name = "requirement_id"

# 8. Reshape the matrix into individual records
results = scores.reset_index().melt(
    id_vars="requirement_id",
    var_name="control_id",
    value_name="semantic_similarity"
)

# 9. Add source and control information
results = results.merge(
    requirements[
        [
            "requirement_id",
            "authority",
            "expectation",
            "assessment_scope",
            "applicability_hint"
        ]
    ],
    on="requirement_id"
)

results = results.merge(
    controls[
        [
            "control_id",
            "control_name",
            "control_description",
            "evidence_status"
        ]
    ],
    on="control_id"
)

# Record model name for traceability
results["model_name"] = MODEL_NAME

# 10. Rank matches
results = results.sort_values(
    [
        "requirement_id",
        "semantic_similarity",
        "control_id"
    ],
    ascending=[True, False, True]
)

results["rank"] = (
    results.groupby("requirement_id").cumcount() + 1
)

# 11. Retrieve top three candidates
top_matches = results[
    results["rank"] <= 3
].copy()

# 12. Add corresponding TF-IDF scores
tfidf = pd.read_csv(
    OUTPUT_DIR / "tfidf_all_matches.csv"
)

results = results.merge(
    tfidf[
        [
            "requirement_id",
            "control_id",
            "tfidf_similarity"
        ]
    ],
    on=["requirement_id", "control_id"],
    how="left",
    validate="one_to_one"
)

assert results["tfidf_similarity"].notna().all()

top_matches = results[
    results["rank"] <= 3
].copy()

# 13. Export results
results.to_csv(
    OUTPUT_DIR / "semantic_all_matches.csv",
    index=False
)

top_matches.to_csv(
    OUTPUT_DIR / "semantic_top_matches.csv",
    index=False
)

scores.to_csv(
    OUTPUT_DIR / "semantic_similarity_matrix.csv"
)

# 14. Display summary
print("\n=== SEMANTIC MODEL SUMMARY ===")

print("Model:", MODEL_NAME)

print(
    "Requirement embedding shape:",
    requirement_embeddings.shape
)

print(
    "Control embedding shape:",
    control_embeddings.shape
)

print("Similarity matrix shape:", similarity_matrix.shape)
print("Total comparisons:", len(results))
print("Top candidates:", len(top_matches))

# 15. Display best semantic candidate
best_matches = top_matches[
    top_matches["rank"] == 1
]

print("\n=== BEST SEMANTIC MATCHES ===")

print(best_matches[
    [
        "requirement_id",
        "control_id",
        "semantic_similarity",
        "tfidf_similarity",
        "control_name"
    ]
].round(4).to_string(index=False))

# 16. Compare average best semantic similarity
print("\n=== AVERAGE BEST SEMANTIC SIMILARITY ===")

print(
    best_matches.groupby("authority")[
        "semantic_similarity"
    ].mean().round(4)
)

print("\nSemantic matching results saved successfully.")