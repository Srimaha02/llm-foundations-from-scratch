import os
import tiktoken

NOTES_DIR = "notes"
CHUNK_SIZE = 150       # Each chunk max 150 tokens
CHUNK_OVERLAP = 20     # 20 tokens repeated between chunks so meaning isn't cut in half

encoder = tiktoken.get_encoding("cl100k_base")

def chunk_text(text: str, size: int, overlap: int):
    tokens = encoder.encode(text)
    chunks = []
    start = 0

    while start < len(tokens):
        end = start + size
        chunk_tokens = tokens[start:end]
        chunks.append((encoder.decode(chunk_tokens), len(chunk_tokens)))
        start += size - overlap  # Move forward, keeping 'overlap' tokens from previous chunk

    return chunks

for filename in os.listdir(NOTES_DIR):
    if filename.endswith((".md", ".txt")):
        path = os.path.join(NOTES_DIR, filename)
        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()

        chunks = chunk_text(content, CHUNK_SIZE, CHUNK_OVERLAP)
        print(f"\nFile: {filename} | Total chunks: {len(chunks)}")
        print("-" * 50)
        for i, (text, tok_count) in enumerate(chunks[:2]):  # Preview first 2 chunks
            print(f"Chunk {i} ({tok_count} tokens): {text[:120]}...")
            