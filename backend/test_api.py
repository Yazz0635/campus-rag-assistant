"""
test_api.py
-----------
Quick manual test for the FastAPI /ask endpoint, including a follow-up
question that relies on conversation history to resolve context.

Make sure main.py is running first:
    uvicorn main:app --reload

Then in another terminal:
    python test_api.py
"""

import requests

BASE_URL = "http://127.0.0.1:8000"


def ask(question, history=None):
    response = requests.post(
        f"{BASE_URL}/ask",
        json={"question": question, "history": history or []},
    )
    if not response.ok:
        print(f"❌ Error {response.status_code}: {response.text}")
        response.raise_for_status()
    return response.json()


def print_result(question, result):
    print("=" * 60)
    print(f"❓ {question}")
    print("-" * 60)
    print(result["answer"])
    print("\n📚 Sources:")
    for s in result["sources"]:
        page = f" (page {s['page']})" if s.get("page") is not None else ""
        print(f"  - {s['source']}{page}")
    print()


def main():
    # Check the service is up first.
    health = requests.get(f"{BASE_URL}/health").json()
    print(f"✅ Service healthy — {health['chunks_indexed']} chunks indexed.\n")

    # --- First question ---
    q1 = "What is the minimum attendance requirement to write the FAT?"
    result1 = ask(q1)
    print_result(q1, result1)

    # --- Follow-up, using history to resolve 'that' ---
    history = [
        {"role": "user", "content": q1},
        {"role": "assistant", "content": result1["answer"]},
    ]
    q2 = "What happens if a student doesn't meet that requirement?"
    result2 = ask(q2, history=history)
    print_result(q2, result2)


if __name__ == "__main__":
    main()