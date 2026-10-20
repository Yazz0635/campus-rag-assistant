"""
main.py
-------
FastAPI NLP microservice for the Campus Policies RAG system (Team 18).

Wraps the ChromaDB retriever (built by ingest.py) with an LLM generation
step (openai/gpt-oss-20b via Groq's free API), so questions get a clean,
synthesized answer grounded in the retrieved policy chunks — with support
for conversational follow-up questions.

Two-tier retrieval:
    The corpus has two tiers, tagged by ingest.py: "official" (the academic
    regulations and codes of conduct) and "informal" (student-reported notes
    from informal.csv, e.g. what actually happens with hostel outings vs.
    what's written down). Retrieval pulls a few chunks from EACH tier
    separately (instead of one shared top-k), so a handful of informal
    entries never get buried under hundreds of official chunks. The prompt
    then keeps the two tiers labeled and never lets an informal note pass as
    official policy — see SYSTEM_PROMPT.

    IMPORTANT: a per-tier top-k on its own always returns exactly k chunks,
    even when none of them are actually relevant (Chroma just returns the
    closest available, however far that is). With only ~9 informal rows,
    this meant an unrelated question (e.g. about exam policy) would still
    drag in 2 informal notes just to fill the quota. INFORMAL_SCORE_THRESHOLD
    below fixes this by dropping informal hits that aren't close enough to
    be a real match, rather than always forcing exactly k_informal results.

Follow-ups are handled in two places:
    1. Query rewriting: the latest question is rewritten into a standalone
       question (pronouns resolved from the chat history) BEFORE it is
       embedded, so retrieval works on messages like "what about that form?".
    2. Generation: the chat history is also passed to the LLM so the final
       answer stays consistent with earlier turns.

Setup:
    pip install fastapi uvicorn python-dotenv langchain-huggingface langchain-chroma
    pip install -U groq        # a recent version is needed for reasoning_effort

    1. Get a free API key at https://console.groq.com
    2. Create a file named .env in this folder containing:
           GROQ_API_KEY=your_key_here

Run:
    uvicorn main:app --reload

Then POST to http://127.0.0.1:8000/ask
"""

import os
from typing import List, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from groq import Groq

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
load_dotenv()

PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "campus_policies"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

GROQ_MODEL = "openai/gpt-oss-20b"  # confirmed available on this account (see list_groq_models.py)

# Per-tier retrieval counts (replaces a single shared TOP_K). Official still
# gets more slots since it's the primary source; informal gets a couple of
# guaranteed slots so it never gets crowded out by the much larger official
# corpus.
K_OFFICIAL = 3
K_INFORMAL = 2

# Chroma's similarity_search always returns the k nearest chunks even when
# none of them are actually relevant to the question — with only a handful
# of informal rows, "nearest 2" can easily be something unrelated (e.g. a
# vehicle-pass note showing up for an exam-policy question). This threshold
# drops informal hits whose distance is above the cutoff, so the informal
# tier can legitimately come back EMPTY when nothing relevant exists there.
#
# Chroma's default distance here is L2 (Euclidean) on the embedding space:
# LOWER = more similar. This is NOT a 0–1 similarity score.
#
# HOW TO TUNE: the "informal distances:" line printed to the terminal on
# every request shows the actual numbers for real queries. Ask a question
# you know SHOULD match an informal row (e.g. about hostel outing hours) and
# note its distance, then ask something unrelated (e.g. exam policy) and
# note that distance. Set the threshold somewhere between the two — closer
# to the relevant example. The starting value below is a reasonable guess,
# not a calibrated one; adjust it after watching a few real requests.
INFORMAL_SCORE_THRESHOLD = 1.1

# gpt-oss is a reasoning model: hidden reasoning tokens count against the
# output cap, so this needs headroom or answers get cut off mid-sentence.
ANSWER_MAX_TOKENS = 2000
REWRITE_MAX_TOKENS = 400
REASONING_EFFORT = "low"  # "low" | "medium" | "high"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY not found. Create a .env file with GROQ_API_KEY=your_key "
        "(get one free at https://console.groq.com)."
    )

SYSTEM_PROMPT = (
    "You are a helpful campus assistant for VIT students. Answer the "
    "student's question using ONLY the context chunks provided below.\n\n"
    "The context has two clearly labeled kinds of material:\n"
    "- OFFICIAL POLICY DOCUMENTS: text from official academic regulations "
    "and codes of conduct.\n"
    "- STUDENT-REPORTED NOTES: informal, unverified information students "
    "have shared about how things actually work day to day. This is NOT "
    "official policy, even when it describes a real, specific rule (like a "
    "fine amount) — treat it as unverified unless the official documents "
    "confirm it.\n\n"
    "Rules:\n"
    "- If the context does not contain enough information to answer, say "
    "so clearly instead of guessing.\n"
    "- Use only facts stated in the context. If the context does not say who "
    "to contact, which steps to follow, or which documents are needed, say "
    "that explicitly instead of filling in plausible details.\n"
    "- NEVER present a student-reported note as if it were official policy. "
    "If both official and student-reported material are relevant, answer in "
    "two short parts: first what the official documents say (or that they "
    "don't cover it), then what students report, explicitly labeled as "
    "student-reported/unverified. If the two conflict (e.g. a rule is "
    "official but enforcement differs in practice), say so plainly.\n"
    "- If only student-reported notes are relevant and no official document "
    "covers the topic, say plainly that this isn't in the official "
    "documents, then share what students report, labeled as unverified.\n"
    "- If only official material is relevant, answer normally and don't "
    "mention student reports at all.\n"
    "- Give a direct, well-organized answer. Use short paragraphs or "
    "bullet points where helpful.\n"
    "- Format with plain Markdown only: short paragraphs, bullet points, and "
    "bold. Never use tables or HTML tags (such as <br>); if the answer covers "
    "several cases, use one short bulleted section per case.\n"
    "- Keep answers under about 150 words (up to about 200 when covering "
    "both an official and a student-reported part).\n"
    "- Do not mention 'chunks', 'context', or the retrieval process itself "
    "— just answer naturally, as a knowledgeable campus advisor would.\n"
    "- If earlier turns in the conversation are relevant to resolving "
    "pronouns or follow-up references (e.g. 'what about that form?'), use "
    "them to understand what the student means.\n"
)

CONDENSE_PROMPT = (
    "Rewrite the student's latest question as one standalone question that "
    "makes sense without the conversation. Resolve pronouns and references "
    "such as 'that form' or 'it' using the conversation. If it is already "
    "standalone, return it unchanged. Output only the question."
)

# --------------------------------------------------------------------------
# App setup
# --------------------------------------------------------------------------
app = FastAPI(title="Campus Policies RAG API")

# Allow the frontend (running on a different port) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this to your frontend's origin before deploying
    allow_methods=["*"],
    allow_headers=["*"],
)

groq_client = Groq(api_key=GROQ_API_KEY)

print("🧠 Loading embedding model...")
embeddings = HuggingFaceEmbeddings(model_name=f"sentence-transformers/{EMBEDDING_MODEL_NAME}")

print(f"📦 Connecting to ChromaDB collection '{COLLECTION_NAME}'...")
vectordb = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=PERSIST_DIR,
)
print(f"✅ Ready — {vectordb._collection.count()} chunk(s) available.\n")


# --------------------------------------------------------------------------
# Request / response models
# --------------------------------------------------------------------------
class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    history: Optional[List[ChatTurn]] = Field(
        default=None,
        description="Prior conversation turns, oldest first, for follow-up questions.",
    )


class Source(BaseModel):
    text: str
    source: str
    page: Optional[int] = None
    tier: Literal["official", "informal"] = "official"


class AskResponse(BaseModel):
    answer: str
    sources: List[Source]


# --------------------------------------------------------------------------
# Core RAG logic
# --------------------------------------------------------------------------
def condense_question(question: str, history: Optional[List[ChatTurn]]) -> str:
    """Rewrite a follow-up into a standalone question for retrieval.

    With no history the question is already standalone, so it is returned
    unchanged (no extra LLM call). If the rewrite fails for any reason, fall
    back to the raw question so the request still succeeds.
    """
    if not history:
        return question

    transcript = "\n".join(f"{t.role}: {t.content[:500]}" for t in history[-4:])
    try:
        completion = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": CONDENSE_PROMPT},
                {
                    "role": "user",
                    "content": f"Conversation:\n{transcript}\n\nLatest question: {question}",
                },
            ],
            temperature=0,
            max_tokens=REWRITE_MAX_TOKENS,
            reasoning_effort=REASONING_EFFORT,
        )
        rewritten = (completion.choices[0].message.content or "").strip()
        return rewritten or question
    except Exception as e:
        print(f"⚠️  Query rewrite failed, using raw question: {e}")
        return question


def retrieve_tiered(query: str, k_official: int = K_OFFICIAL, k_informal: int = K_INFORMAL):
    """Retrieve from each tier separately so informal chunks can't be crowded
    out by the much larger official corpus — but ALSO so an irrelevant
    informal hit doesn't get forced in just to fill the quota.

    Official: plain top-k (the corpus is large and varied enough that the
    top-k is a reasonable candidate set most of the time).

    Informal: top-k by distance, then filtered down to only those within
    INFORMAL_SCORE_THRESHOLD. This can legitimately return fewer than
    k_informal results, including zero, when nothing in the informal tier
    is actually relevant.
    """
    official_hits = vectordb.similarity_search_with_score(
        query, k=k_official, filter={"tier": "official"}
    )
    informal_hits = vectordb.similarity_search_with_score(
        query, k=k_informal, filter={"tier": "informal"}
    )

    # Debug visibility for tuning INFORMAL_SCORE_THRESHOLD against real
    # queries — lower distance = more similar.
    if official_hits:
        print("   official distances:", [round(score, 3) for _, score in official_hits])
    if informal_hits:
        print("   informal distances:", [round(score, 3) for _, score in informal_hits])

    official = [doc for doc, _score in official_hits]
    informal = [
        doc for doc, score in informal_hits if score <= INFORMAL_SCORE_THRESHOLD
    ]

    return official, informal


def build_messages(
    question: str,
    history: Optional[List[ChatTurn]],
    official_chunks,
    informal_chunks,
):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if history:
        for turn in history:
            messages.append({"role": turn.role, "content": turn.content})

    context_parts = []
    if official_chunks:
        official_text = "\n\n---\n\n".join(doc.page_content for doc in official_chunks)
        context_parts.append(f"OFFICIAL POLICY DOCUMENTS:\n{official_text}")
    if informal_chunks:
        informal_text = "\n\n---\n\n".join(doc.page_content for doc in informal_chunks)
        context_parts.append(
            f"STUDENT-REPORTED NOTES (unverified, NOT official policy):\n{informal_text}"
        )
    context_text = "\n\n===\n\n".join(context_parts) if context_parts else "(nothing relevant found)"

    user_message = f"Context:\n{context_text}\n\nStudent's question: {question}"
    messages.append({"role": "user", "content": user_message})
    return messages


def generate_answer(
    question: str,
    history: Optional[List[ChatTurn]],
    official_chunks,
    informal_chunks,
) -> str:
    messages = build_messages(question, history, official_chunks, informal_chunks)

    completion = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.2,  # low temperature: favor grounded, consistent answers
        max_tokens=ANSWER_MAX_TOKENS,
        reasoning_effort=REASONING_EFFORT,
    )
    choice = completion.choices[0]
    if choice.finish_reason == "length":
        print("⚠️  Answer truncated (hit max_tokens) — consider raising ANSWER_MAX_TOKENS.")
    return choice.message.content or ""


def page_number(metadata: dict) -> Optional[int]:
    """PyPDFLoader pages are 0-indexed; convert to the 1-indexed PDF viewer page."""
    page = metadata.get("page")
    return page + 1 if isinstance(page, int) else None


def to_source(doc) -> Source:
    return Source(
        text=doc.page_content.strip(),
        source=doc.metadata.get("source", "unknown"),
        page=page_number(doc.metadata),
        tier=doc.metadata.get("tier", "official"),
    )


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": vectordb._collection.count()}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    try:
        search_query = condense_question(request.question, request.history)
        print(f"🔎 Retrieval query: {search_query}")
        official_chunks, informal_chunks = retrieve_tiered(search_query)
        print(f"   → {len(official_chunks)} official, {len(informal_chunks)} informal chunk(s)")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}")

    if not official_chunks and not informal_chunks:
        return AskResponse(
            answer="I couldn't find anything relevant in the campus policy documents for that question.",
            sources=[],
        )

    try:
        answer = generate_answer(request.question, request.history, official_chunks, informal_chunks)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

    sources = [to_source(doc) for doc in official_chunks] + [to_source(doc) for doc in informal_chunks]

    return AskResponse(answer=answer, sources=sources)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)