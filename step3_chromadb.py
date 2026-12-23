import chromadb
from sentence_transformers import SentenceTransformer

# 1. Load the same free local embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Create a local persistent Vector DB (saves to 'my_chroma_db' folder)
client = chromadb.PersistentClient(path="my_chroma_db")

# 3. Create (or get) a collection (like a table in SQL)
collection = client.get_or_create_collection(
    name="study_notes",
    metadata={"hnsw:space": "cosine"}
)

# 4. Sample notes + metadata (like extra columns in SQL)
notes = [
    "My API request took too long and timed out due to heavy server load.",
    "Tokenization splits text into subword pieces using rules like cl100k_base.",
    "Embeddings convert sentences into 384-dimensional vectors that capture meaning.",
    "To make crispy masala dosa, ferment the batter overnight."
]
ids = ["note_1", "note_2", "note_3", "note_4"]
metadatas = [
    {"topic": "backend"},
    {"topic": "llm_basics"},
    {"topic": "llm_basics"},
    {"topic": "food"}
]

# 5. Convert notes -> embeddings and save into ChromaDB
embeddings = model.encode(notes).tolist()
collection.upsert(
    ids=ids,
    documents=notes,
    embeddings=embeddings,
    metadatas=metadatas
)
print(f"Saved {collection.count()} notes into ChromaDB!\n")

# 6. Search with a synonym query (ZERO exact keyword overlap!)
query = "Why is my backend response super slow?"
query_vec = model.encode(query).tolist()

results = collection.query(
    query_embeddings=[query_vec],
    n_results=2  # Top 2 closest matches
)

print(f"Query: '{query}'\n")
for i in range(len(results["documents"][0])):
    doc = results["documents"][0][i]
    dist = results["distances"][0][i]
    meta = results["metadatas"][0][i]
    similarity = 1 - dist  # Convert cosine distance -> similarity
    print(f"#{i+1} | Similarity: {similarity:.4f} | Topic: {meta['topic']}")
    print(f"   Note: {doc}\n")