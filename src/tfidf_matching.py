from pathlib import Path
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Define project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# 2. Load regulatory expectations and internal controls
requirements = pd.read_csv(
    BASE_DIR / "data/processed/regulatory_expectations.csv"
)

controls = pd.read_csv(
    BASE_DIR / "data/bank/internal_controls.csv"
)

# 3. Validate input data
assert requirements["requirement_id"].is_unique
assert controls["control_id"].is_unique

assert requirements["excerpt_verified"].astype(
    str
).str.lower().eq("true").all()

# 4. Create lists of texts
requirement_texts = requirements["expectation"].tolist()

control_texts = controls["control_description"].tolist()

# Combine all texts into one corpus
corpus = requirement_texts + control_texts

# 5. Initialize the TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 1)
)

# 6. Convert texts into numerical vectors
tfidf_matrix = vectorizer.fit_transform(corpus)

# 7. Separate requirement and control vectors
n_requirements = len(requirements)

requirement_vectors = tfidf_matrix[:n_requirements]

control_vectors = tfidf_matrix[n_requirements:]

# 8. Calculate cosine similarity
similarity_matrix = cosine_similarity(
    requirement_vectors,
    control_vectors
)

# 9. Convert similarity matrix into a DataFrame
scores = pd.DataFrame(
    similarity_matrix,
    index=requirements["requirement_id"],
    columns=controls["control_id"]
)

scores.index.name = "requirement_id"

# 10. Convert matrix into individual matching records
results = scores.reset_index().melt(
    id_vars="requirement_id",
    var_name="control_id",
    value_name="tfidf_similarity"
)

# Add regulatory and control information
results = results.merge(
    requirements[
        ["requirement_id", "authority", "expectation"]
    ],
    on="requirement_id"
)

results = results.merge(
    controls[
        ["control_id", "control_name", "control_description"]
    ],
    on="control_id"
)

# 11. Rank controls by similarity
results = results.sort_values(
    ["requirement_id", "tfidf_similarity", "control_id"],
    ascending=[True, False, True]
)

# Retain positive lexical matches
candidates = results[
    results["tfidf_similarity"] > 0
].copy()

candidates["rank"] = (
    candidates.groupby("requirement_id").cumcount() + 1
)

# Select up to three candidates per requirement
top_matches = candidates[candidates["rank"] <= 3]

# 12. Export results
output_dir = BASE_DIR / "data/processed"

results.to_csv(
    output_dir / "tfidf_all_matches.csv",
    index=False
)

top_matches.to_csv(
    output_dir / "tfidf_top_matches.csv",
    index=False
)

scores.to_csv(
    output_dir / "tfidf_similarity_matrix.csv"
)

# 13. Display model summary
print("=== TF-IDF MODEL SUMMARY ===")

print("Regulatory expectations:", len(requirements))
print("Internal controls:", len(controls))
print("Corpus size:", len(corpus))
print("Vocabulary size:", len(vectorizer.vocabulary_))
print("TF-IDF matrix shape:", tfidf_matrix.shape)
print("Similarity matrix shape:", similarity_matrix.shape)
print("Total comparisons:", len(results))

# 14. Display the best candidate per requirement
best_matches = top_matches[
    top_matches["rank"] == 1
]

print("\n=== BEST TF-IDF MATCHES ===")

print(best_matches[
    [
        "requirement_id",
        "control_id",
        "tfidf_similarity",
        "control_name"
    ]
].round(4).to_string(index=False))

# 15. Identify requirements without lexical matches
no_matches = requirements[
    ~requirements["requirement_id"].isin(
        best_matches["requirement_id"]
    )
]

print("\n=== NO POSITIVE LEXICAL MATCH ===")

print(no_matches[
    ["requirement_id", "authority"]
].to_string(index=False))

# 16. Compare results by regulatory authority
print("\n=== AVERAGE BEST SIMILARITY BY AUTHORITY ===")

best_scores = results.groupby(
    ["authority", "requirement_id"]
)["tfidf_similarity"].max()

print(best_scores.groupby("authority").mean().round(4))

print("\nTF-IDF results saved successfully.")