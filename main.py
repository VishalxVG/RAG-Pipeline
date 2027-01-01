import asyncio

from app.ingestion.chunker import ChunkingService
from app.ingestion.loader import DocumentLoader
from app.services.embeddings import EmbeddingService
from app.services.indexing import IndexingService
from app.services.retrieval import RetrivalService
from app.services.vector_store import VectorStoreServices


async def main():
    loader = DocumentLoader()

    chunker = ChunkingService(
        chunk_size=2000,
        chunk_overlap=300,
    )

    embedding_service = EmbeddingService()
    indexing_service = IndexingService(embedding_service)

    vector_store = VectorStoreServices()
    vector_store.reset_collection()

    try:
        documents = loader.load("data/sample.pdf")

        chunks = []

        for document in documents:
            chunks.extend(chunker.chunk_document(document))

        embedded_chunks = await indexing_service.embed_chunks(chunks)

        vector_store.store_chunks(embedded_chunks)

        print(f"Documents extracted: {len(documents)}")
        print(f"Total chunks: {len(chunks)}")
        print(f"Total embedded chunks: {len(embedded_chunks)}")
        print("Chunks successfully stored in Qdrant!")

    finally:
        await embedding_service.close()
        vector_store.close()


if __name__ == "__main__":
    asyncio.run(main())
