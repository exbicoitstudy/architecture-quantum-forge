from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

ART_DIR = Path("artifacts/faiss_index")

def get_embedder():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True},
    )

def main():
    if not ART_DIR.exists():
        raise SystemExit("Index not found.")

    embeddings = get_embedder()
    vs = FAISS.load_local(str(ART_DIR), embeddings, allow_dangerous_deserialization=True)

    print("Введите запрос. Пустая строка — выход.")
    while True:
        query = input("\nQ> ").strip()
        if not query:
            break

        docs = vs.similarity_search(query, k=5)

        if not docs:
            print("(ничего не найдено)")
            continue

        for i, d in enumerate(docs, 1):
            meta = d.metadata
            print(f"\n[{i}] source={meta.get('source_path')}")
            print(f"   doc_id={meta.get('doc_id')}  chunk_index={meta.get('chunk_index')}  chunk_id={meta.get('chunk_id')}")
            print("   ---")
            print(d.page_content[:600].replace("\n", " ") + ("..." if len(d.page_content) > 600 else ""))

if __name__ == "__main__":
    main()
