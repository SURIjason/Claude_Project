#Install VoyageAI
from dotenv import load_dotenv
import voyageai

load_dotenv()
client = voyageai.Client()

def generate_embedding(text, model="voyage-3-large", input_type="query"):
    result = client.embed([text], model=model, input_type=input_type)
    return result.embeddings[0]

#Chunking by a set of number of characters

def chunk_by_char(text, chunk_size=150, chunk_overlap=20):

    chunks = []
    start_idx = 0

    while start_idx < len(text):
        end_idx = min(start_idx + chunk_size, len(text))

        chunk = text[start_idx:end_idx]
        chunks.append(chunk)

        start_idx = (
            end_idx - chunk_overlap if end_idx < len(text) else len(text)
        )

    return chunks

#chunk by sentence
import re

def chunk_by_sentence(text, max_sentences_per_chunk=5, overlap_sentences=1):
    sentences = re.split(r"(?<=[.!?])\s+", text)

    chunks = []
    start_idx = 0

    while start_idx < len(sentences):
        end_idx = min(start_idx + max_sentences_per_chunk, len(sentences))
        current_chunk = sentences[start_idx:end_idx]
        chunks.append(" ".join(current_chunk))

        start_idx += max_sentences_per_chunk - overlap_sentences

        if start_idx < 0:
            start_idx = 0

    return chunks


# Load the PDF and test the chunkers
from pathlib import Path
from pypdf import PdfReader

def load_pdf(path):
    reader = PdfReader(path)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return clean_text(text)

def clean_text(text):
    """Collapse repeated spaces/tabs, but keep line breaks so headings stay detectable"""
    text = re.sub(r"[ \t]+", " ", text)      # collapse spaces/tabs only
    text = re.sub(r"\n{3,}", "\n\n", text)   # collapse blank-line runs
    return text.strip()

#chunks by section

def chunk_by_section(text, pattern=r"(?im)^(?=item\s+\d+[a-c]?\.)", max_chars=3000):
    """Split text at each section heading; sub-split sections longer than max_chars."""
    sections = [s.strip() for s in re.split(pattern, text) if s.strip()]
    chunks = []
    for sec in sections:
        title = sec.split("\n", 1)[0]
        if len(sec) <= max_chars:
            chunks.append(sec)
        else:
            for sub in chunk_by_sentence(sec):
                chunks.append(f"{title}\n{sub}")  # keep heading as context
    return chunks

#vector store
import numpy as np

class VectorIndex:
    def __init__(self):
        self.vectors = []
        self.documents = []

    def add_vector(self, vector, document):
        self.vectors.append(np.array(vector))
        self.documents.append(document)

    def search(self, query_vector, top_k=2):
        q = np.array(query_vector)
        results = []
        for vec, doc in zip(self.vectors, self.documents):
            cos = np.dot(q, vec) / (np.linalg.norm(q) * np.linalg.norm(vec))
            results.append((doc, 1 - cos))  # cosine distance, lower = closer
        results.sort(key=lambda r: r[1])
        return results[:top_k]

import hashlib
from voyageai.error import RateLimitError
import json
import time

CACHE_PATH = Path(__file__).parent / "embeddings_cache.json"

# Free tier (no payment method): 3 requests/min and 10K tokens/min.
# After adding billing at dashboard.voyageai.com, set SECONDS_BETWEEN_CALLS = 0
# and raise MAX_TOKENS_PER_BATCH (e.g. 100_000).
SECONDS_BETWEEN_CALLS = 21
MAX_TOKENS_PER_BATCH = 2500   # rough estimate: 1 token ~ 4 characters

def embed_chunks(chunks, model="voyage-3-large"):
    """Embed chunks within Voyage's free-tier limits, caching results on disk
    so an interrupted or repeated run only embeds what is still missing."""
    cache = json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}
    key = lambda c: hashlib.sha256(f"{model}:{c}".encode()).hexdigest()

    todo = [c for c in dict.fromkeys(chunks) if key(c) not in cache]
    print(f"embed_chunks: {len(chunks) - len(todo)} cached, {len(todo)} to embed")

    # group the missing chunks into batches under the token budget
    batches, batch, tokens = [], [], 0
    for c in todo:
        est = len(c) // 4 + 1
        if batch and tokens + est > MAX_TOKENS_PER_BATCH:
            batches.append(batch)
            batch, tokens = [], 0
        batch.append(c)
        tokens += est
    if batch:
        batches.append(batch)

    for n, batch in enumerate(batches, 1):
        while True:
            try:
                result = client.embed(batch, model=model, input_type="document")
                break
            except RateLimitError:
                print("  rate limited, waiting 30s...")
                time.sleep(30)
        for c, emb in zip(batch, result.embeddings):
            cache[key(c)] = emb
        CACHE_PATH.write_text(json.dumps(cache))   # save progress after each batch
        print(f"  batch {n}/{len(batches)} done")
        if n < len(batches):
            time.sleep(SECONDS_BETWEEN_CALLS)

    return [cache[key(c)] for c in chunks]

if __name__ == "__main__":
    pdf_path = Path(__file__).parent / "Apple_annual_report_2026.pdf"
    text = load_pdf(pdf_path)
    print(f"Text length: {len(text)} characters")

    char_chunks = chunk_by_char(text)
    print(f"\nchunk_by_char: {len(char_chunks)} chunks")
    print("First chunk:", char_chunks[0])

    sentence_chunks = chunk_by_sentence(text)
    print(f"\nchunk_by_sentence: {len(sentence_chunks)} chunks")
    print("First chunk:", sentence_chunks[0][:500])

    section_chunks = chunk_by_section(text)
    print(f"\nchunk_by_section: {len(section_chunks)} chunks")
    print("First chunk:", section_chunks[0][:500])

    # creating a vector store
    embeddings = embed_chunks(section_chunks)
    store = VectorIndex()

    for embedding, chunk in zip(embeddings, section_chunks):
        store.add_vector(embedding, {"content": chunk})

    # sometime later a user will ask a question, so embed it
    user_embedding = generate_embedding("What did Apple do last year?")

    # search the store for the 2 most relevant chunks
    results = store.search(user_embedding, top_k=2)

    for doc, distance in results:
        print(distance, "\n", doc["content"][0:200], "\n")

