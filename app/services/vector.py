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
    from app.services.pinecone_vector import (
        get_semantic_question_cache, save_semantic_question_cache,
        search_document_chunks, store_document_chunks,
    )
else:
    raise ValueError("VECTOR_BACKEND must be chroma or pinecone")
