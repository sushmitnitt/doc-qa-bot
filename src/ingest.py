"""Load PDFs -> extract text per page -> chunk -> embed -> store in Chroma."""
import glob, os
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 500
OVERLAP = 50
MODEL_NAME = "BAAI/bge-small-en-v1.5"
DB_PATH = "chroma_db"
COLLECTION = "docs"


def chunk_words(text, size=CHUNK_SIZE, overlap=OVERLAP):
    words = text.split()
    step = max(size - overlap, 1)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step) if words[i:i + size]]


def main():
    model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=DB_PATH)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION)

    ids, docs, metas = [], [], []
    for pdf in glob.glob("data/*.pdf"):
        name = os.path.basename(pdf)
        for page_no, page in enumerate(PdfReader(pdf).pages, start=1):
            text = page.extract_text() or ""
            for j, ch in enumerate(chunk_words(text)):
                ids.append(f"{name}-p{page_no}-c{j}")
                docs.append(ch)
                metas.append({"file": name, "page": page_no})

    print(f"{len(docs)} chunks")
    embs = model.encode(docs, normalize_embeddings=True, show_progress_bar=True).tolist()
    for i in range(0, len(docs), 500):
        col.add(ids=ids[i:i+500], documents=docs[i:i+500],
                metadatas=metas[i:i+500], embeddings=embs[i:i+500])
    print("done. Read a few chunks by eye before moving on.")


if __name__ == "__main__":
    main()
