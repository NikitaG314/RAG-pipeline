"""Container/app entrypoint: ensure the vector store is populated, then start FastAPI."""

import os
import subprocess
import sys

import uvicorn


def ensure_vector_store() -> int:
    """Verify the vector store has documents; run ingestion automatically if empty."""
    from rag.answer import collection

    count = collection.count()
    if count > 0:
        print(f"Vector store ready ({count} chunks).")
        return count

    print("Vector store is empty (0 chunks). Running ingestion...")
    subprocess.run([sys.executable, "-m", "rag.ingest"], check=True)

    # Re-open collection to observe documents written by the ingest subprocess.
    from chromadb import PersistentClient
    from rag.answer import DB_NAME, collection_name

    new_count = PersistentClient(path=DB_NAME).get_or_create_collection(collection_name).count()
    if new_count == 0:
        raise RuntimeError("Vector store is still empty after ingestion.")
    print(f"Ingestion finished; vector store now has {new_count} chunks.")
    return new_count


if __name__ == "__main__":
    ensure_vector_store()
    uvicorn.run(
        "server:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )
