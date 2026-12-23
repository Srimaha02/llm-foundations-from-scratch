import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Load a free, local embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "My API request took too long and timed out.",
    "The server response was very slow.",
    "I ate masala dosa for breakfast today."
]

# 2. Convert sentences into vectors (lists of numbers)
embeddings = model.encode(sentences)

print("One vector shape (dimensions):", embeddings[0].shape)

# 3. Manual Cosine Similarity function
def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

sim_1_2 = cosine_similarity(embeddings[0], embeddings[1])
sim_1_3 = cosine_similarity(embeddings[0], embeddings[2])

print(f"\nSimilarity (API timeout vs Slow server): {sim_1_2:.4f}")
print(f"Similarity (API timeout vs Masala dosa): {sim_1_3:.4f}")