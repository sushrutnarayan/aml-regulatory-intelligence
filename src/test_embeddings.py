from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load the pretrained model
model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    device="cpu"
)

# 2. Define four example sentences
sentences = [
    "The AML risk assessment is reviewed annually.",
    "Die geldwäscherechtliche Risikoanalyse wird jährlich überprüft.",
    "Customer information is updated regularly.",
    "The weather in Frankfurt is sunny today."
]

# 3. Generate embeddings
embeddings = model.encode(
    sentences,
    normalize_embeddings=True
)

# 4. Inspect the numerical representation
print("\n=== EMBEDDING INFORMATION ===")

print("Number of sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)

print("\nFirst 10 values of the first embedding:")
print(embeddings[0][:10])

# 5. Calculate similarities
similarities = cosine_similarity(embeddings)

print("\n=== SIMILARITY MATRIX ===")
print(similarities.round(4))

# 6. Compare the first sentence with the others
print("\n=== INDIVIDUAL COMPARISONS ===")

for i in range(1, len(sentences)):

    print("\nSentence A:", sentences[0])
    print("Sentence B:", sentences[i])

    print(
        "Cosine similarity:",
        round(float(similarities[0, i]), 4)
    )