from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStoreServices


class RetrivalService:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStoreServices,
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    async def retrieve(self, query: str, limit: int = 5):

        if not query.strip():
            raise ValueError("Query cannot be empty")

        # Convert the user questions into an embedding
        query_embeddings = await self.embedding_service.embed_texts([query])

        query_embeddings = query_embeddings[0]

        # Search Qdrant for similar vectors
        results = self.vector_store.search(
            query_embedding=query_embeddings,
            limit=limit,
        )

        return results
