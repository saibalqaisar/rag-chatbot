"""Simple RAG chatbot: retrieves relevant chunks from ./docs and answers with Claude."""

import os
from pathlib import Path

import numpy as np
from anthropic import Anthropic
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

DOCS_DIR = Path("docs")
CHUNK_SIZE = 500      # characters per chunk
CHUNK_OVERLAP = 100   # characters shared between neighbouring chunks
TOP_K = 3             # chunks sent to the LLM
MODEL = "claude-sonnet-5-5"

embedder = SentenceTransformer("all-MiniLM-L6-v2")
client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])


def load_documents() -> list[str]:
    texts = []
    for path in DOCS_DIR.glob("*"):
        if path.suffix.lower() in {".txt", ".md"}:
            texts.append(path.read_text(encoding="utf-8"))
    if not texts:
        raise SystemExit("docs/ folder mein koi .txt ya .md file nahi mili.")
    return texts


def chunk_text(text: str) -> list[str]:
    step = CHUNK_SIZE - CHUNK_OVERLAP
    return [text[i:i + CHUNK_SIZE] for i in range(0, len(text), step) if text[i:i + CHUNK_SIZE].strip()]


def build_index() -> tuple[list[str], np.ndarray]:
    chunks = [c for doc in load_documents() for c in chunk_text(doc)]
    vectors = embedder.encode(chunks, normalize_embeddings=True)
    return chunks, vectors


def retrieve(question: str, chunks: list[str], vectors: np.ndarray) -> list[str]:
    q_vec = embedder.encode([question], normalize_embeddings=True)[0]
    scores = vectors @ q_vec  # cosine similarity (vectors are normalized)
    top = np.argsort(scores)[::-1][:TOP_K]
    return [chunks[i] for i in top]


def answer(question: str, context_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(context_chunks)
    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=(
            "Answer the question using only the provided context. "
            "If the context does not contain the answer, say you don't know."
        ),
        messages=[
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ],
    )
    return response.content[0].text


def main() -> None:
    print("Documents index ho rahe hain...")
    chunks, vectors = build_index()
    print(f"{len(chunks)} chunks ready. Sawal poochein (exit likh kar band karein).\n")

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        print("\nBot:", answer(question, retrieve(question, chunks, vectors)), "\n")


if __name__ == "__main__":
    main()
