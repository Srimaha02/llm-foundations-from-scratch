# LLM Foundations From Scratch (Local & Zero-Cost)

A hands-on exploration of core LLM retrieval concepts—**tokenization, embeddings, cosine similarity, chunking, and persistent vector search**—built locally in Python without heavy frameworks like LangChain.

## Tech Stack
- **Python 3**
- **Tokenization:** `tiktoken` (`cl100k_base`)
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2` — 384-dimensional vectors)
- **Vector Database:** `ChromaDB` (local persistent storage with cosine distance)

## Project Structure
- `step1_tokens.py` — Inspecting subword tokenization and token IDs with `tiktoken`.
- `step2_embeddings.py` — Generating local embeddings and manually computing cosine similarity.
- `step3_chromadb.py` — Storing notes in persistent ChromaDB and querying with synonyms (zero keyword overlap).
- `step4_chunking.py` — Reading real `.txt`/`.md` files from `notes/` and applying token-based chunking with overlap.
- `step5_ingest_and_search.py` — End-to-end local semantic search CLI with metadata (`filename`, `chunk_id`, `token_count`) and similarity thresholding (`>= 0.35`).

## How to Run
1. Install dependencies:
   ```bash
   pip install tiktoken sentence-transformers chromadb

2.Add your .txt or .md notes inside the notes/ folder.

3.Run the end-to-end search engine:
->python step5_ingest_and_search.py



## Chunk Size Experiment (Benchmark)
Tested across 5 real documents in `notes/` for the query **`"feeling lonely"`** (similarity threshold `>= 0.35`):

| Chunk Size | Overlap | Total Chunks | Top #1 Score | Key Observation |
| :--- | :--- | :--- | :--- | :--- |
| **50 tokens** | 10 | 167 | **0.7200** | Sharpest match, but fragments context across multiple chunks and increases storage. |
| **150 tokens** | 20 | 53 | **0.6849** | **Best balance** of focused semantic accuracy and complete readable context. |
| **500 tokens** | 50 | 17 | **0.5307** | Score drops noticeably as multiple sub-topics dilute a single 384-d vector. |

## Screenshots & Walkthrough

### Folder Structure
![Folder Structure](screenshots/folder-structure.jpeg)

### Step 1: Tokenization (`tiktoken`)
![Step 1 Output](screenshots/step1.jpeg)

### Step 2: Embeddings & Cosine Similarity
![Step 2 Output](screenshots/step2.jpeg)

### Step 3: Persistent ChromaDB Search
![Step 3 Output](screenshots/step3.jpeg)

### Step 4: Reading Real Files & Chunking
![Step 4 Output](screenshots/step4.jpeg)

### Step 5: Chunk Size Experiments (`50` vs `150` vs `500`)
* **Run 1:**
  ![Step 5.1 Output](screenshots/step5.1.jpeg)
* **Run 2:**
  ![Step 5.2 Output](screenshots/step5.2.jpeg)
* **Run 3:**
  ![Step 5.3 Output](screenshots/step5.3.jpeg)

## What I Learned

1.Token IDs ≠ Meaning: tiktoken only maps subwords to dictionary indices; embeddings capture semantic meaning.

2.Cosine Distance vs Similarity: ChromaDB returns cosine distance (0 = exact match), so similarity is computed as 1 - distance.

3.Similarity Thresholding: Top-K retrieval always returns K results; adding a threshold (>= 0.35) filters out irrelevant noise.

4.Overlap Matters: Keeping a 10–20 token sliding window overlap prevents cutting meaning in half across chunk boundaries.
