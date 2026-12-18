from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={
        "normalize_embeddings": True
    }
)

_db_instance = None

def get_db():
    global _db_instance
    if _db_instance is None:
        _db_instance = FAISS.load_local(
            "vectorstore",
            embedding_model,
            allow_dangerous_deserialization=True
        )
    return _db_instance

def reload_db():
    global _db_instance
    _db_instance = FAISS.load_local(
        "vectorstore",
        embedding_model,
        allow_dangerous_deserialization=True
    )
    return _db_instance


def retrieve_documents(question: str, filter_dict: dict = None, k: int = 4):
    """
    Retrieve documents from FAISS vector store with optional metadata filtering and MMR fallback.
    """
    question = question.strip()
    if not question:
        return []

    db = reload_db()

    clean_filters = {
        key: val for key, val in (filter_dict or {}).items()
        if val and val != "All"
    }

    if clean_filters:
        try:
            docs = db.max_marginal_relevance_search(
                question,
                k=k,
                fetch_k=15,
                filter=clean_filters
            )
            if docs:
                return docs
        except Exception:
            pass

    # Fallback to default MMR retrieval if no docs found or no clean_filters provided
    try:
        return db.max_marginal_relevance_search(
            question,
            k=k,
            fetch_k=15
        )
    except Exception:
        return []
