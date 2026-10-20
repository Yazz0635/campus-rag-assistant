"""
ingest.py
---------
Ingestion pipeline for the Campus Policies RAG system (Team 18).

Two-tier design (matches main.py's retrieve_tiered()):
    - "official"  — PDFs/txt loaded from ./data (regulations, codes of conduct)
    - "informal"  — student-reported rows from ./data/informal/informal.csv

Both tiers must be tagged with a `tier` metadata field, because main.py
filters retrieval with `filter={"tier": "official"}` / `{"tier": "informal"}`.
Chroma's metadata filters only match documents that HAVE that key — a chunk
with no `tier` field at all matches neither filter and effectively becomes
invisible to the whole system. This version tags every chunk from both
sources so that doesn't happen.

What it does:
1. Loads PDF and .txt files from ./data           -> tier: official
2. Loads ready rows from ./data/informal/informal.csv -> tier: informal
   (one un-split Document per row, so a fact is never cut across chunks)
3. Splits the OFFICIAL documents into overlapping chunks
   (RecursiveCharacterTextSplitter) — informal rows are NOT split, since
   each is already a short, self-contained fact.
4. Embeds everything with HuggingFace's all-MiniLM-L6-v2 model
5. Rebuilds the ChromaDB collection ("campus_policies") from scratch, so
   re-running never leaves duplicate or stale chunks behind.

Usage:
    python ingest.py

IMPORTANT: stop uvicorn before running this (it holds the DB open), and
restart it afterwards to pick up the new collection.
"""

import csv
import os
import shutil
import sys
import time

from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
DATA_DIR = "./data"
INFORMAL_CSV_PATH = "./data/informal/informal.csv"
PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "campus_policies"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


# --------------------------------------------------------------------------
# Official tier: PDFs / txt files
# --------------------------------------------------------------------------
def load_official_documents(data_dir: str):
    """Load all PDF and TXT documents from data_dir, tagged tier=official."""
    if not os.path.isdir(data_dir):
        print(f"❌ Data directory not found: {data_dir}")
        sys.exit(1)

    documents = []

    print(f"📂 Scanning '{data_dir}' for PDF files...")
    pdf_loader = DirectoryLoader(
        data_dir,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )
    pdf_docs = pdf_loader.load()
    print(f"   → Loaded {len(pdf_docs)} PDF page(s).")
    documents.extend(pdf_docs)

    print(f"📂 Scanning '{data_dir}' for TXT files...")
    txt_loader = DirectoryLoader(
        data_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    txt_docs = txt_loader.load()
    print(f"   → Loaded {len(txt_docs)} text file(s).")
    documents.extend(txt_docs)

    # Tag every official document with its tier BEFORE splitting, so the
    # tag survives onto every chunk produced from it.
    for doc in documents:
        doc.metadata["tier"] = "official"

    if not documents:
        print(f"⚠️  No PDF or TXT documents found in '{data_dir}'.")

    print(f"✅ Official documents loaded: {len(documents)}\n")
    return documents


def split_official_documents(documents):
    """Split official documents into overlapping chunks. Metadata (including
    `tier`) is copied onto every resulting chunk automatically by the
    splitter."""
    if not documents:
        return []

    print(f"✂️  Splitting official documents into chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} official chunk(s) from {len(documents)} document(s).\n")
    return chunks


# --------------------------------------------------------------------------
# Informal tier: student-reported CSV rows
# --------------------------------------------------------------------------
def load_informal_documents(csv_path: str):
    """Load ready rows from informal.csv as one un-split Document each,
    tagged tier=informal. Missing file or zero ready rows is not an error —
    the informal tier is optional and can be empty."""
    if not os.path.isfile(csv_path):
        print(f"ℹ️  No informal CSV found at '{csv_path}' — skipping informal tier.\n")
        return []

    print(f"📂 Reading informal entries from '{csv_path}'...")
    documents = []
    skipped = 0

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if (row.get("ready") or "").strip().lower() != "yes":
                skipped += 1
                continue

            topic = (row.get("topic") or "").strip()
            student_question = (row.get("student_question") or "").strip()
            official_rule = (row.get("official_rule") or "").strip()
            reality = (row.get("reality") or "").strip()
            applies_to = (row.get("applies_to") or "").strip()

            # Build one coherent block of text per row — this is what gets
            # embedded and shown to the LLM, so it needs to read naturally,
            # not just dump raw CSV fields.
            parts = [f"Topic: {topic}"] if topic else []
            if student_question:
                parts.append(f"Student question: {student_question}")
            if official_rule:
                parts.append(f"Official rule (if any): {official_rule}")
            if reality:
                parts.append(f"What students report actually happens: {reality}")
            if applies_to:
                parts.append(f"Applies to: {applies_to}")
            page_content = "\n".join(parts)

            if not page_content.strip():
                skipped += 1
                continue

            documents.append(
                Document(
                    page_content=page_content,
                    metadata={
                        "tier": "informal",
                        "source": os.path.basename(csv_path),
                        "topic": topic,
                        "confirmed_by": (row.get("confirmed_by") or "").strip(),
                        "last_verified": (row.get("last_verified") or "").strip(),
                    },
                )
            )

    print(f"   → {len(documents)} ready row(s) loaded, {skipped} skipped (not ready / empty).")
    print(f"✅ Informal documents loaded: {len(documents)}\n")
    return documents


# --------------------------------------------------------------------------
# Vector store
# --------------------------------------------------------------------------
def reset_persist_dir(persist_dir: str):
    """Remove any existing collection data so re-ingestion never mixes old
    and new chunks. Chroma.from_documents() alone does not guarantee this."""
    if os.path.isdir(persist_dir):
        print(f"🗑️  Clearing existing vector store at '{persist_dir}'...")
        shutil.rmtree(persist_dir)


def build_vectorstore(chunks):
    """Embed chunks and persist them into a fresh local ChromaDB collection."""
    print(f"🧠 Loading embedding model '{EMBEDDING_MODEL_NAME}' (sentence-transformers)...")
    embeddings = HuggingFaceEmbeddings(model_name=f"sentence-transformers/{EMBEDDING_MODEL_NAME}")
    print("✅ Embedding model ready.\n")

    print(f"💾 Embedding {len(chunks)} chunk(s) and persisting to ChromaDB...")
    print(f"   Collection: '{COLLECTION_NAME}'")
    print(f"   Persist directory: '{PERSIST_DIR}'")

    start = time.time()
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR,
    )
    elapsed = time.time() - start

    print(f"✅ Persisted {len(chunks)} embedded chunks in {elapsed:.2f}s.\n")
    return vectordb


def main():
    print("=" * 60)
    print(" Campus Policies RAG — Document Ingestion Pipeline")
    print("=" * 60 + "\n")

    reset_persist_dir(PERSIST_DIR)

    official_docs = load_official_documents(DATA_DIR)
    official_chunks = split_official_documents(official_docs)

    informal_chunks = load_informal_documents(INFORMAL_CSV_PATH)

    all_chunks = official_chunks + informal_chunks
    if not all_chunks:
        print("❌ No chunks to ingest from either tier. Add files and re-run.")
        sys.exit(1)

    build_vectorstore(all_chunks)

    print("=" * 60)
    print(" 🎉 Ingestion complete!")
    print(f"    • Official chunks   : {len(official_chunks)}")
    print(f"    • Informal chunks   : {len(informal_chunks)}")
    print(f"    • Total chunks      : {len(all_chunks)}")
    print(f"    • Collection name   : {COLLECTION_NAME}")
    print(f"    • Stored at         : {os.path.abspath(PERSIST_DIR)}")
    print("=" * 60)


if __name__ == "__main__":
    main()