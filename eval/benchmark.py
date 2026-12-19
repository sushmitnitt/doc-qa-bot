"""RAG retrieval benchmark.

Run from the project root:
    python eval/benchmark.py --check        # verify the test set against your PDFs (do this first)
    python eval/benchmark.py                # run all experiments
    python eval/benchmark.py --no-rerank    # skip the (slow, ~1GB) reranker

A retrieved chunk counts as a hit when it comes from the expected file AND contains
one of the phrases in "any_of" (compared after lowercasing and stripping everything
except letters/digits, so PDF spacing/ligature quirks don't matter).
Chunk sizes are in words. Results are saved to results/benchmark.md.
"""
import argparse, gc, glob, json, os, re, time, unicodedata
import numpy as np

KS = [1, 3, 5, 10]
CANDIDATES = 20          # how many chunks the reranker looks at
OVERLAP_FRAC = 0.1
BATCH = 8                # small batches keep RAM use low
BASE_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER = "BAAI/bge-reranker-base"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "


def norm(s):
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"[^a-z0-9]+", "", s)


def load_pages():
    from pypdf import PdfReader
    pages = []
    for pdf in sorted(glob.glob("data/*.pdf")):
        name = os.path.basename(pdf)
        for i, p in enumerate(PdfReader(pdf).pages, start=1):
            pages.append((name, i, p.extract_text() or ""))
    return pages


def chunk_words(text, size, overlap):
    words = text.split()
    step = max(size - overlap, 1)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step) if words[i:i + size]]


def is_relevant(q, file, text_norm):
    return file == q["file"] and any(norm(p) in text_norm for p in q["any_of"])


def check(questions, pages):
    full = {}
    for f, _, t in pages:
        full[f] = full.get(f, "") + norm(t)
    bad = 0
    for i, q in enumerate(questions, 1):
        ok = q["file"] in full and any(norm(p) in full[q["file"]] for p in q["any_of"])
        if not ok:
            bad += 1
            print(f"[NOT FOUND] Q{i}: {q['question']}  ({q['file']}, any_of={q['any_of']})")
    print(f"\n{len(questions) - bad}/{len(questions)} questions are answerable from your PDFs.")
    if bad:
        print("Fix or delete the NOT FOUND ones in eval/questions.json (open the PDF and pick a phrase that really appears).")


def build_configs(rerank):
    cfgs = []
    for size in (100, 200, 400):
        cfgs.append(dict(model=BASE_MODEL, size=size, rerank=False))
        if rerank:
            cfgs.append(dict(model=BASE_MODEL, size=size, rerank=True))
    cfgs.append(dict(model="sentence-transformers/all-MiniLM-L6-v2", size=200, rerank=False))
    cfgs.append(dict(model="BAAI/bge-base-en-v1.5", size=200, rerank=False))
    return cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    args = ap.parse_args()

    questions = json.load(open("eval/questions.json", encoding="utf-8"))
    pages = load_pages()
    if not pages:
        raise SystemExit("No PDFs found in data/. Run scripts/download_papers.py first.")
    if args.check:
        return check(questions, pages)

    from sentence_transformers import SentenceTransformer, CrossEncoder
    models, emb_cache = {}, {}
    reranker = None
    rows = []

    for cfg in build_configs(not args.no_rerank):
        name, size = cfg["model"], cfg["size"]
        overlap = int(size * OVERLAP_FRAC)
        chunks = [(f, p, c) for f, p, t in pages for c in chunk_words(t, size, overlap)]
        texts = [c for _, _, c in chunks]
        norms = [norm(c) for c in texts]
        if name not in models:
            models.clear()          # keep only one embedding model in memory
            gc.collect()
            models[name] = SentenceTransformer(name)
        model = models[name]
        if cfg["rerank"] and reranker is None:
            reranker = CrossEncoder(RERANKER)
        key = (name, size)
        if key not in emb_cache:
            print(f"embedding {len(texts)} chunks with {name} (size {size})...")
            emb_cache[key] = model.encode(texts, normalize_embeddings=True, batch_size=BATCH)
        embs = emb_cache[key]
        prefix = BGE_PREFIX if "bge" in name else ""

        ranks, times = [], []
        for q in questions:
            t0 = time.perf_counter()
            qv = model.encode([prefix + q["question"]], normalize_embeddings=True)[0]
            order = np.argsort(-(embs @ qv))[:CANDIDATES]
            if cfg["rerank"]:
                scores = reranker.predict([(q["question"], texts[i]) for i in order])
                order = [order[j] for j in np.argsort(-np.array(scores))]
            times.append((time.perf_counter() - t0) * 1000)
            rank = next((r for r, i in enumerate(order, 1) if is_relevant(q, chunks[i][0], norms[i])), None)
            ranks.append(rank)

        n = len(questions)
        row = {"model": name.split("/")[-1], "chunk_words": size, "reranker": "yes" if cfg["rerank"] else "no",
               "chunks": len(texts)}
        for k in KS:
            row[f"hit@{k}"] = sum(1 for r in ranks if r and r <= k) / n
        row["MRR"] = sum(1 / r for r in ranks if r) / n
        row["ms/query"] = float(np.mean(times))
        rows.append(row)
        print(row)
        write_results(rows)

    print("\nSaved to results/benchmark.md")


def write_results(rows):
    cols = ["model", "chunk_words", "reranker", "chunks"] + [f"hit@{k}" for k in KS] + ["MRR", "ms/query"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:.0%}" if c.startswith("hit@") else f"{v:.3f}" if c == "MRR" else f"{v:.0f}" if c == "ms/query" else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    os.makedirs("results", exist_ok=True)
    open("results/benchmark.md", "w", encoding="utf-8").write(table + "\n")
    json.dump(rows, open("results/benchmark.json", "w"), indent=2)
    print("\n" + table + "\n")


if __name__ == "__main__":
    main()