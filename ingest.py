from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from google_auth_config import get_gemini_api_key


KNOWLEDGE_BASE_DIR = Path("knowledge_base")
KNOWLEDGE_BASE_FILES = sorted(
    str(path) for path in KNOWLEDGE_BASE_DIR.iterdir()
    if path.is_file() and path.suffix.lower() in {".pdf", ".txt"}
)

CHROMA_PERSIST_DIR = "./fairguard_db"
CHROMA_COLLECTION = "fairness_knowledge"


def load_documents(file_paths: list[str]):
    all_docs = []

    for path in file_paths:
        p = Path(path)

        if not p.exists():
            print(f"[WARN] File not found, skipping: {path}")
            continue

        if p.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(p))
        else:
            loader = TextLoader(str(p), encoding="utf-8")

        docs = loader.load()
        print(f"[OK] Loaded {len(docs)} page(s) from {path}")
        all_docs.extend(docs)

    print(f"\nTotal documents loaded: {len(all_docs)}")
    return all_docs


def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=12000,
        chunk_overlap=500,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(docs)
    print(f"Total chunks after splitting: {len(chunks)}")
    return chunks


def build_vector_store(chunks):
    print("\nInitialising Gemini embedding model...")
    api_key = get_gemini_api_key()

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key,
    )

    print(f"Embedding {len(chunks)} chunks and writing to ChromaDB...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PERSIST_DIR,
        collection_name=CHROMA_COLLECTION,
    )

    print("Vector store built successfully.")
    print(f"Saved to: {CHROMA_PERSIST_DIR}/")
    return vectorstore


if __name__ == "__main__":
    print("=" * 55)
    print("FairGuard AI - Knowledge Base Ingestion")
    print("=" * 55)

    docs = load_documents(KNOWLEDGE_BASE_FILES)
    chunks = chunk_documents(docs)
    build_vector_store(chunks)

    print("\nDone. Run rag_agent.py to start querying.")
