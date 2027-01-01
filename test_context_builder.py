import asyncio

from app.services.context_builder import ContextBuilder
from app.services.embeddings import EmbeddingService
from app.services.retrieval import RetrivalService
from app.services.vector_store import VectorStoreServices


async def main():

    embedding_service = EmbeddingService()
    vector_store = VectorStoreServices()

    retrieval_service = RetrivalService(embedding_service, vector_store)

    context_builder = ContextBuilder()

    try:
        query = "What backend technologies has Vishal worked with?"

        retrieved_chunks = await retrieval_service.retrieve(
            query=query,
            limit=3,
        )

        context = context_builder.build(retrieved_chunks)

        print("\nGenerated Context:\n")
        print(context)

    finally:
        await embedding_service.close()
        vector_store.close()


if __name__ == "__main__":
    asyncio.run(main())
