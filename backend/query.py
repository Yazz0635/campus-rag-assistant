"""
query.py
--------
Quick sanity-check tool for the Campus Policies RAG retriever.

Loads the persisted ChromaDB collection built by ingest.py and runs a
similarity search against it, so you can eyeball whether retrieval is
pulling sensible chunks before wiring up the FastAPI layer.

Usage:
    python query.py "What is the policy on medical leave?"
    python query.py            # falls back to an interactive prompt loop
"""

import sys

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# --------------------------------------------------------------------------
# Configuration (must match ingest.py)
# --------------------------------------------------------------------------
PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "campus_policies"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

TOP_K = 4  # number of chunks to retrieve per query


def load_vectorstore():
    print(f"🧠 Loading embedding model '{EMBEDDING_MODEL_NAME}'...")
    embeddings = HuggingFaceEmbeddings(model_name=f"sentence-transformers/{EMBEDDING_MODEL_NAME}")

    print(f"📦 Connecting to ChromaDB collection '{COLLECTION_NAME}' at '{PERSIST_DIR}'...")
    vectordb = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )

    count = vectordb._collection.count()
    if count == 0:
        print("❌ Collection is empty. Run ingest.py first.")
        sys.exit(1)

    print(f"✅ Collection loaded — {count} chunk(s) available.\n")
    return vectordb


def run_query(vectordb, question: str):
    print(f"🔎 Query: {question}")
    print(f"   Retrieving top {TOP_K} matching chunk(s)...\n")

    results = vectordb.similarity_search_with_score(question, k=TOP_K)

    if not results:
        print("⚠️  No results found.")
        return

    for rank, (doc, score) in enumerate(results, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", None)
        location = f"{source}" + (f" (page {page})" if page is not None else "")

        print("-" * 60)
        print(f"#{rank} | score: {score:.4f} | source: {location}")
        print("-" * 60)
        snippet = doc.page_content.strip().replace("\n", " ")
        if len(snippet) > 400:
            snippet = snippet[:400] + "..."
        print(snippet)
        print()


def main():
    vectordb = load_vectorstore()

    # If a question was passed as a command-line argument, run it once.
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        run_query(vectordb, question)
        return

    # Otherwise, drop into an interactive loop.
    print("Type a question to test retrieval (or 'exit' to quit).\n")
    while True:
        question = input("❓ Question: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        run_query(vectordb, question)
        print()


if __name__ == "__main__":
    main()
