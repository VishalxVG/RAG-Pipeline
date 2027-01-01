import asyncio

from app.services.embeddings import EmbeddingService
from app.services.retrieval import RetrivalService
from app.services.vector_store import VectorStoreServices


async def main():

    embedding_service = EmbeddingService()
    vector_store = VectorStoreServices()

    retrieval_service = RetrivalService(
        embedding_service=embedding_service, vector_store=vector_store
    )

    try:
        query = "What are the four categories of information security controls listed in Annex A?"

        results = await retrieval_service.retrieve(query=query, limit=5)

        print(f"\nQuery: {query}")
        print(f"Results found: {len(results)}")

        for index, result in enumerate(results, start=1):
            payload = result.payload

            print("\n" + "=" * 50)
            print(f"Result: {index}")
            print(f"Similarity score: {result.score:.4f}")
            print(f"Source: {payload['source']}")
            print(f"Page: {payload['page_number']}")
            print(f"Chunk index: {payload['chunk_index']}")
            print(f"Content:\n{payload['content']}")

    finally:
        await embedding_service.close()
        vector_store.close()


if __name__ == "__main__":
    asyncio.run(main())
