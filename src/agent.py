from typing import Callable

from .store import EmbeddingStore


class KnowledgeBaseAgent:
    """
    An agent that answers questions using a vector knowledge base.

    Retrieval-augmented generation (RAG) pattern:
        1. Retrieve top-k relevant chunks from the store.
        2. Build a prompt with the chunks as context.
        3. Call the LLM to generate an answer.
    """

    def __init__(self, store: EmbeddingStore, llm_fn: Callable[[str], str]) -> None:
        self._store = store
        self._llm_fn = llm_fn

    def answer(self, question: str, top_k: int = 3) -> str:
        results = self._store.search(question, top_k=top_k)

        if results:
            context_blocks = [
                f"[{i}] {result['content']}" for i, result in enumerate(results, start=1)
            ]
            context = "\n\n".join(context_blocks)
        else:
            context = "(no relevant context found)"

        prompt = (
            "Answer the question using only the context below. "
            "If the context is insufficient, say you don't know.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )

        return self._llm_fn(prompt)
