"""Retrieve top-k chunks. Run: python src/retrieve.py "your question" """
import sys
import chromadb
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
_model = None


def retrieve(question, k=5):
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    col = chromadb.PersistentClient(path="chroma_db").get_collection("docs")
    q = _model.encode([question], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=q, n_results=k)
    return [
        {"text": d, "file": m["file"], "page": m["page"], "distance": dist}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


if __name__ == "__main__":
    for r in retrieve(" ".join(sys.argv[1:])):
        print(f"[{r['file']}, p{r['page']}] dist={r['distance']:.3f}\n{r['text'][:300]}\n")
