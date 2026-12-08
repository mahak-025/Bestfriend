import os
import time

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from loaders import load_pdf, load_youtube

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

_embeddings = None
_vectorstore = None


def _get_embeddings():
    global _embeddings
    if _embeddings is None:
        if os.getenv("EMBED_BACKEND", "fastembed") == "fastembed":
            from langchain_community.embeddings import FastEmbedEmbeddings
            _embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
        else:
            from langchain_huggingface import HuggingFaceEmbeddings
            _embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return _embeddings


def _get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = Chroma(
            collection_name="knowledge_base",
            embedding_function=_get_embeddings(),
            persist_directory=CHROMA_DIR,
        )
    return _vectorstore


def add_pdf(path):
    chunks = splitter.split_documents(load_pdf(path))
    _get_vectorstore().add_documents(chunks)


def add_youtube(url):
    t0 = time.time()
    docs = load_youtube(url)
    print(f"[1] transcript fetched: {len(docs)} segments in {time.time() - t0:.1f}s")

    t1 = time.time()
    chunks = splitter.split_documents(docs)
    print(f"[2] split into {len(chunks)} chunks in {time.time() - t1:.1f}s")

    t2 = time.time()
    _get_vectorstore().add_documents(chunks)
    print(f"[3] embedded + stored in {time.time() - t2:.1f}s")