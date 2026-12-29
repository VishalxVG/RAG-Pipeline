import asyncio
from app.ingestion.loader import DocumentLoader
from app.ingestion.chunker import ChunkingService
from app.services.embeddings import EmbeddingService
from app.services.indexing import IndexingService


async def main():
    loader = DocumentLoader()

    chunker = ChunkingService(
        chunk_size=2000,
        chunk_overlap=300,
    )

    embedding_service = EmbeddingService()
    indexing_service = IndexingService(embedding_service)

    try:
        documents = loader.load("data/sample.pdf")

        chunks = []

        for document in documents:
            chunks.extend(chunker.chunk_document(document))

        embedded_chunks = await indexing_service.embed_chunks(chunks)

        print(f"Total chunks: {len(chunks)}")
        print(f"Total embedded chunks: {len(embedded_chunks)}")

        for item in embedded_chunks:
            chunk = item["chunk"]
            embedding = item["embedding"]

            print("\n------------------------------")
            print(f"Source: {chunk.source}")
            print(f"Page: {chunk.page_number}")
            print(f"Chunk index: {chunk.chunk_index}")
            print(f"Embedding dimensions: {len(embedding)}")
            print(f"First 5 values: {embedding[:5]}")

    finally:
        await embedding_service.close()


if __name__ == "__main__":
    asyncio.run(main())
