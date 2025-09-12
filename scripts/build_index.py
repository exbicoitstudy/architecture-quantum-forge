import glob
import uuid
import time
from pathlib import Path
from tqdm import tqdm

from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

KB_DIR = Path("knowledge_base")
ART_DIR = Path("artifacts/faiss_index")
ART_DIR.mkdir(parents=True, exist_ok=True)

def get_embedder():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",

        encode_kwargs={"normalize_embeddings": True},
    )

def extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return fallback


def chunk_docs(raw_docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for d in raw_docs:
        title = d.metadata.get("title") or extract_title(d.page_content, d.metadata.get("doc_id", ""))
        for i, ch in enumerate(splitter.split_text(d.page_content)):
            meta = dict(d.metadata)
            meta["title"] = title
            meta["chunk_index"] = str(i)
            meta["chunk_id"] = str(uuid.uuid4())
            chunks.append(type(d)(page_content=ch, metadata=meta))
    return chunks

def load_raw_docs():
    paths = sorted(glob.glob(str(KB_DIR / "**" / "*.*"), recursive=True))
    docs = []
    for p in tqdm(paths, desc="Loading files"):
        try:
            loader = TextLoader(p, encoding="utf-8")
            loaded = loader.load()
            for doc in loaded:
                doc.metadata.setdefault("source_path", p)
                doc.metadata.setdefault("doc_id", Path(p).stem)
            docs.extend(loaded)
        except Exception as e:
            print(f"[WARN] Skip {p}: {e}")
    return docs

def main():
    t0 = time.perf_counter()
    raw_docs = load_raw_docs()
    if not raw_docs:
        raise SystemExit("knowledge_base пустая. Добавь 30+ документов и запусти снова.")

    chunks = chunk_docs(raw_docs)
    print(f"Prepared chunks: {len(chunks)}")

    embeddings = get_embedder()

    vs = FAISS.from_documents(chunks, embeddings)
    vs.save_local(str(ART_DIR))
    t1 = time.perf_counter()

    print(f"Total: {(t1 - t0):.2f}s")
    print(f"FAISS index saved to: {ART_DIR.resolve()}")

if __name__ == "__main__":
    main()
