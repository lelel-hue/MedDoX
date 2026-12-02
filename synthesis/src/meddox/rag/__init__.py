__all__ = ["DynamicVectorRAG"]

def __getattr__(name):
    if name == "DynamicVectorRAG":
        from meddox.rag.dynamic_vector_rag import DynamicVectorRAG
        return DynamicVectorRAG
    raise AttributeError(f"module 'meddox.rag' has no attribute {name!r}")
