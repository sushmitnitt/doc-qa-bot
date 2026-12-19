"""Answer a question from retrieved chunks using any OpenAI-compatible LLM API (default: Groq)."""
import os
import requests
from dotenv import load_dotenv
from retrieve import retrieve

load_dotenv()
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

PROMPT = """You answer questions using ONLY the context below.
If the answer is not in the context, say "I couldn't find that in the documents."
Cite sources after each claim as [filename, page].

Context:
{chunks}

Question: {question}"""


def answer(question, k=5):
    hits = retrieve(question, k)
    chunks = "\n\n".join(f"[{h['file']}, p{h['page']}]\n{h['text']}" for h in hits)
    r = requests.post(
        f"{BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"},
        json={
            "model": MODEL,
            "temperature": 0,
            "max_tokens": 800,
            "messages": [{"role": "user", "content": PROMPT.format(chunks=chunks, question=question)}],
        },
        timeout=60,
    )
    if r.status_code != 200:
        raise RuntimeError(f"LLM API error {r.status_code}: {r.text}")
    return r.json()["choices"][0]["message"]["content"], hits


if __name__ == "__main__":
    import sys
    a, _ = answer(" ".join(sys.argv[1:]))
    print(a)