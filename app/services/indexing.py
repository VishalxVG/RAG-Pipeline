from app.services.embeddings import EmbeddingService
from app.ingestion.chunk import Chunk


class IndexingService:
    def __init__(self, embedding_service: EmbeddingService):
        self.embedding_service = embedding_service

    async def embed_chunks(self, chunks: list[Chunk]):

        if not chunks:
            return []

        texts = [chunk.content for chunk in chunks]

        embeddings = await self.embedding_service.embed_texts(texts)

        if len(embeddings) != len(chunks):
            raise ValueError("Number of embeddings does not match the number of chunks")

        embedded_chunks = []

        for chunk, embedding in zip(chunks, embeddings):
            embedded_chunks.append(
                {
                    "chunk": chunk,
                    "embedding": embedding,
                }
            )
        return embedded_chunks
