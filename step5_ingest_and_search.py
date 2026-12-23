import os
import tiktoken
import chromadb
from sentence_transformers import SentenceTransformer

NOTES_DIR = "notes"
DB_DIR = "notes_real_db"
CHUNK_SIZE = 500      # Later change to 50 or 500 for your blog experiment!
CHUNK_OVERLAP = 50
SIMILARITY_THRESHOLD = 0.35

encoder = tiktoken.get_encoding("cl100k_base")
model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path=DB_DIR)
collection = client.get_or_create_collection(
    name="real_notes",
    metadata={"hnsw:space": "cosine"}
)

def chunk_text(text: str, size: int, overlap: int):
    tokens = encoder.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = start + size
        chunk_tokens = tokens[start:end]
        chunks.append((encoder.decode(chunk_tokens), len(chunk_tokens)))
        start += size - overlap
    return chunks

# 1. Clear old data so re-running with new CHUNK_SIZE stays clean
existing = collection.get()
if existing["ids"]:
    collection.delete(ids=existing["ids"])

# 2. Load, chunk, embed, and store all 5 files
docs, embeddings, metadatas, ids = [], [], [], []
doc_id = 0

for filename in os.listdir(NOTES_DIR):
    if filename.endswith((".md", ".txt")):
        with open(os.path.join(NOTES_DIR, filename), "r", encoding="utf-8") as f:
            content = f.read().strip()

        for idx, (chunk_str, tok_count) in enumerate(chunk_text(content, CHUNK_SIZE, CHUNK_OVERLAP)):
            docs.append(chunk_str)
            embeddings.append(model.encode(chunk_str).tolist())
            metadatas.append({"filename": filename, "chunk_id": idx, "token_count": tok_count})
            ids.append(f"{filename}_{idx}_{doc_id}")
            doc_id += 1

collection.add(documents=docs, embeddings=embeddings, metadatas=metadatas, ids=ids)
print(f"\nIndexed {collection.count()} chunks from '{NOTES_DIR}/' (chunk_size={CHUNK_SIZE})!\n")

# 3. Interactive search loop
while True:
    query = input("Search your notes (or type 'exit'): ").strip()
    if query.lower() == "exit":
        break
    if not query:
        continue

    query_vec = model.encode(query).tolist()
    results = collection.query(query_embeddings=[query_vec], n_results=3)

    print(f"\nTop matches (threshold >= {SIMILARITY_THRESHOLD}):")
    found = False
    for i in range(len(results["documents"][0])):
        dist = results["distances"][0][i]
        similarity = 1 - dist
        meta = results["metadatas"][0][i]
        text = results["documents"][0][i]

        if similarity >= SIMILARITY_THRESHOLD:
            found = True
            print(f"\n#{i+1} | Score: {similarity:.4f} | {meta['filename']} (chunk {meta['chunk_id']})")
            print(f"   {text[:220].replace(chr(10), ' ')}...")
        else:
            print(f"\n[Filtered out] Score: {similarity:.4f} | {meta['filename']} (below threshold)")

    if not found:
        print("   No strong matches found above threshold.")
    print("\n" + "-" * 50)