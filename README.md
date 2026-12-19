# Document QA Bot (RAG) with a Retrieval Benchmark

A question-answering bot over a small set of research papers. It retrieves the most relevant passages, asks an LLM to answer using only those passages, and cites the source file and page for each claim. If the answer isn't in the documents, it says so.

The part I spent the most time on is the **benchmark**: instead of picking chunk sizes and models by feel, I measured retrieval quality on a hand-written test set.

![Demo of the Document QA Bot](demo.gif)
*Illustrative animation of the UI using a real question, answer and sources from the project.*

## How it works

```
Indexing (once)                          Query (every question)
---------------                          ----------------------
PDFs  -> text per page                   question
      -> chunks (word-based, overlap)          |
      -> embeddings (bge-small)          embed question
      -> Chroma vector DB                      |
                                         top-k similar chunks  --(optional)--> cross-encoder reranker
                                               |
                                         prompt: "answer ONLY from this context, cite [file, page]"
                                               |
                                         LLM (Groq, OpenAI-compatible API)
                                               |
                                         answer + citations + source chunks (Streamlit UI)
```

- **Corpus:** 6 arXiv papers (Attention Is All You Need, BERT, LoRA, RAG, Lost in the Middle, Dense Passage Retrieval).
- **Embeddings:** `BAAI/bge-small-en-v1.5` (local, free).
- **Vector DB:** Chroma.
- **LLM:** any OpenAI-compatible API, configured in `.env` (I used Groq's free tier).
- **UI:** Streamlit, showing the answer and expandable source chunks.

## Setup

Requires Python 3.12 (newer versions may lack prebuilt packages for some dependencies).

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1      Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # Windows: copy .env.example .env
```

Edit `.env`:

```
LLM_API_KEY=your_key_here
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-120b
```

Model names on hosted free tiers change over time. If you get a "model not found" error, pick a current chat model from your provider's model list.

Then:

```bash
python scripts/download_papers.py     # fetches the PDFs into data/
python src/ingest.py                  # builds the index
python src/answer.py "What retriever does the RAG paper use?"
streamlit run src/app.py              # web UI
```

The PDFs are not stored in this repo (`data/` is git-ignored); the download script fetches them from arXiv.

## Benchmark

**Setup.** 28 hand-written questions across the 6 papers. A retrieved chunk counts as a hit if it comes from the correct paper and contains a phrase that answers the question (matched after normalizing case, spacing and punctuation, so PDF extraction quirks don't cause false misses). I checked that every question is answerable from the extracted PDF text before running anything. Chunk sizes are in words, with 10% overlap. `hit@k` is the share of questions where a hit appears in the top k; MRR rewards ranking the hit higher.

| Embedding model | Chunk (words) | Reranker | Chunks | hit@1 | hit@3 | hit@5 | hit@10 | MRR | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| bge-small-en-v1.5 | 100 | no | 703 | 36% | 64% | 75% | 79% | 0.517 | 11 |
| bge-small-en-v1.5 | 100 | **yes** | 703 | **54%** | **71%** | 75% | **82%** | **0.630** | 2458 |
| bge-small-en-v1.5 | 200 | no | 374 | 18% | 36% | 54% | 79% | 0.337 | 32 |
| bge-small-en-v1.5 | 400 | no | 212 | 32% | 43% | 64% | 79% | 0.462 | 32 |
| all-MiniLM-L6-v2 | 200 | no | 374 | 25% | 43% | 50% | 57% | 0.367 | 17 |
| bge-base-en-v1.5 | 200 | no | 374 | 18% | 39% | 50% | 64% | 0.333 | 64 |

The reranker is `BAAI/bge-reranker-base`, applied to the top 20 candidates. Latency was measured on a laptop CPU and varied noticeably between runs, so treat it as a rough order of magnitude.

### What I learned

- **Smaller chunks retrieved better.** 100-word chunks gave the best results without a reranker (MRR 0.517, hit@5 75%). The trend wasn't monotonic (400 words beat 200), so with this test set I wouldn't claim a general rule.
- **Reranking improved ranking quality.** On the 100-word setup it raised hit@1 from 36% to 54% and MRR from 0.517 to 0.630, but cost roughly 2.5 seconds per query on CPU versus tens of milliseconds without it. hit@5 didn't change, so the gain is mostly in putting the right chunk first.
- **A bigger embedding model didn't help here.** `bge-base` scored about the same as `bge-small` at the same chunk size (MRR 0.333 vs 0.337) and was about twice as slow. `all-MiniLM` was similar at the top ranks but worse at hit@10 (57% vs 79%).
- **About a fifth of questions are never retrieved in the top 10** (hit@10 is 79-82% for the best configs), even though each answer phrase exists in the PDFs. I haven't yet analyzed which questions fail or why.

## Limitations and next steps

- **Small test set.** With 28 questions, each is worth about 3.6 percentage points, so differences of a few points are within noise.
- **Reranker was only run at one chunk size.** The 200- and 400-word reranker runs ran out of memory on my machine, so the reranker comparison covers the 100-word setting only.
- **Retrieval only.** I measured whether the right passage is retrieved, not whether the LLM's final answers are correct. An LLM-as-judge evaluation would close that gap.
- **Small chunks mean less context per hit.** Top-5 of 100-word chunks gives the LLM far less text than top-5 of 400-word chunks, which may matter for answer quality.
- **Possible improvements:** hybrid search (BM25 + vectors), analyzing the failed questions, sentence- or paragraph-aware chunking, and caching embeddings.

## Project structure

```
data/        PDFs (downloaded, not committed)
src/         ingest.py, retrieve.py, answer.py, app.py
eval/        questions.json, benchmark.py
results/     benchmark tables
scripts/     download_papers.py
```

Run the benchmark with `python eval/benchmark.py --check` (validate the test set) and `python eval/benchmark.py --no-rerank` (all experiments except the reranker).
