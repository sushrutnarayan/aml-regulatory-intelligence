from pathlib import Path
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent

REGULATORY_DIR = BASE_DIR / "data/regulatory"
PROCESSED_DIR = BASE_DIR / "data/processed"

OUTPUT_DIR = (
    PROCESSED_DIR / "scenarios/amla_final_2026"
)

# 2. Load regulatory expectations
requirements = pd.read_csv(
    PROCESSED_DIR / "regulatory_expectations.csv"
)

draft = requirements[
    requirements["source_id"] == "AMLA2026D"
].reset_index(drop=True)

final = pd.read_csv(
    REGULATORY_DIR / "final_expectations.csv"
)

pages = pd.read_csv(
    OUTPUT_DIR / "final_extracted_pages.csv",
    keep_default_na=False
)

metadata = pd.read_csv(
    OUTPUT_DIR / "final_source_metadata.csv"
)

# 3. Validate input identifiers
assert draft["requirement_id"].is_unique
assert final["requirement_id"].is_unique

assert final["source_id"].eq(
    "AMLA2026F"
).all()

assert metadata["source_id"].eq(
    "AMLA2026F"
).all()

# 4. Verify original text excerpts
def verify_excerpt(row):

    selected_pages = pages[
        (pages["source_id"] == row["source_id"])
        & pages["pdf_page"].between(
            row["pdf_page_start"],
            row["pdf_page_end"]
        )
    ]

    expected_count = (
        row["pdf_page_end"]
        - row["pdf_page_start"] + 1
    )

    if len(selected_pages) != expected_count:
        return False

    text = " ".join(
        selected_pages["clean_text"]
    )

    return row["original_text"] in text


final["excerpt_verified"] = final.apply(
    verify_excerpt,
    axis=1
)

print("=== FINAL SOURCE VERIFICATION ===")

print(final[[
    "requirement_id",
    "section_reference",
    "excerpt_verified"
]].to_string(index=False))

assert final["excerpt_verified"].all(), (
    "One or more source excerpts require review."
)

# 5. Load the pretrained model
MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)

# 6. Generate regulatory embeddings
draft_embeddings = model.encode(
    draft["expectation"].tolist(),
    normalize_embeddings=True
)

final_embeddings = model.encode(
    final["expectation"].tolist(),
    normalize_embeddings=True
)

# 7. Compare final expectations against draft
similarity_matrix = cosine_similarity(
    final_embeddings,
    draft_embeddings
)

scores = pd.DataFrame(
    similarity_matrix,
    index=final["requirement_id"],
    columns=draft["requirement_id"]
)

scores.index.name = "final_requirement_id"

# 8. Reshape into matching records
matches = scores.reset_index().melt(
    id_vars="final_requirement_id",
    var_name="draft_requirement_id",
    value_name="semantic_similarity"
)

# 9. Rank potential previous expectations
matches = matches.sort_values(
    [
        "final_requirement_id",
        "semantic_similarity",
        "draft_requirement_id"
    ],
    ascending=[True, False, True]
)

matches["rank"] = (
    matches.groupby(
        "final_requirement_id"
    ).cumcount() + 1
)

top_matches = matches[
    matches["rank"] <= 3
].copy()

best = matches[
    matches["rank"] == 1
].rename(columns={
    "draft_requirement_id": "ai_draft_match",
    "semantic_similarity": "ai_best_similarity"
})

# 10. Load human regulatory reviews
reviews = pd.read_csv(
    REGULATORY_DIR / "regulatory_change_reviews.csv",
    keep_default_na=False
)

assert reviews["final_requirement_id"].is_unique

assert set(reviews["final_requirement_id"]) == set(
    final["requirement_id"]
)

assert reviews["change_type"].isin([
    "Unchanged",
    "Amended",
    "New"
]).all()

known_predecessors = reviews.loc[
    reviews["draft_requirement_id"] != "",
    "draft_requirement_id"
]

assert known_predecessors.isin(
    draft["requirement_id"]
).all()

# 11. Build regulatory change register
changes = final.rename(columns={
    "requirement_id": "final_requirement_id",
    "expectation": "final_expectation"
})

changes = changes.merge(
    reviews,
    on="final_requirement_id",
    validate="one_to_one"
)

changes = changes.merge(
    best[[
        "final_requirement_id",
        "ai_draft_match",
        "ai_best_similarity"
    ]],
    on="final_requirement_id",
    validate="one_to_one"
)

# 12. Add original draft expectation
draft_details = draft[[
    "requirement_id",
    "expectation",
    "section_reference"
]].rename(columns={
    "requirement_id": "draft_requirement_id",
    "expectation": "draft_expectation",
    "section_reference": "draft_section_reference"
})

changes = changes.merge(
    draft_details,
    on="draft_requirement_id",
    how="left",
    validate="many_to_one"
)

# 13. Retrieve the actual reference match rank
reference_scores = matches.rename(columns={
    "rank": "reference_match_rank",
    "semantic_similarity": "reference_similarity"
})

changes = changes.merge(
    reference_scores,
    on=[
        "final_requirement_id",
        "draft_requirement_id"
    ],
    how="left",
    validate="one_to_one"
)

# 14. Evaluate previous-version retrieval
linked = changes[
    changes["draft_requirement_id"] != ""
].copy()

recall_at_1 = (
    linked["reference_match_rank"] == 1
).mean()

recall_at_3 = (
    linked["reference_match_rank"].between(1, 3)
).mean()

changes["assessment_scope"] = "Final readiness"
changes["review_status"] = (
    "Preliminary human classification"
)

# 15. Export outputs
matches.to_csv(
    OUTPUT_DIR / "version_all_matches.csv",
    index=False
)

top_matches.to_csv(
    OUTPUT_DIR / "version_top_matches.csv",
    index=False
)

changes.to_csv(
    OUTPUT_DIR / "regulatory_change_register.csv",
    index=False
)

# 16. Display model results
print("\n=== REGULATORY VERSION MATCHING ===")

print("Draft expectations:", len(draft))
print("Final expectations:", len(final))
print("Similarity matrix shape:", similarity_matrix.shape)
print("Total comparisons:", len(matches))

print("\n=== REGULATORY CHANGE REGISTER ===")

print(changes[[
    "final_requirement_id",
    "draft_requirement_id",
    "ai_draft_match",
    "ai_best_similarity",
    "reference_match_rank",
    "change_type"
]].round(4).to_string(index=False))

print("\n=== CHANGE CLASSIFICATION ===")
print(changes["change_type"].value_counts())

print("\n=== VERSION RETRIEVAL EVALUATION ===")
print("Evaluated linked expectations:", len(linked))
print(f"Recall@1: {recall_at_1:.2%}")
print(f"Recall@3: {recall_at_3:.2%}")

# 17. Identify unreviewed draft expectations
unreviewed = draft[
    ~draft["requirement_id"].isin(
        known_predecessors
    )
]

print("\n=== DRAFT EXPECTATIONS NOT YET MAPPED ===")

print(unreviewed[
    ["requirement_id", "section_reference"]
].to_string(index=False))

print("\nVersion comparison completed successfully.")
print("Original baseline remains unchanged.")