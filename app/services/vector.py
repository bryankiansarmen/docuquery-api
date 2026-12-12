"""Backend selected once at startup by both the worker and API."""
import os

from dotenv import load_dotenv

load_dotenv()
backend = os.getenv("VECTOR_BACKEND", "chroma")
if backend == "chroma":
    from app.services.chroma_vector import (
        get_semantic_question_cache, save_semantic_question_cache,
        search_document_chunks, store_document_chunks,
    )
elif backend == "pinecone":
    if not os.getenv("PINECONE_NAMESPACE_PREFIX", "").startswith("pc_sparse_v0_"):
        raise ValueError("Set PINECONE_NAMESPACE_PREFIX from the successful --regenerate-hosted run")
    from app.services.pinecone_vector import (
        get_semantic_question_cache, save_semantic_question_cache,
        search_document_chunks, store_document_chunks,
    )
else:
    raise ValueError("VECTOR_BACKEND must be chroma or pinecone")
