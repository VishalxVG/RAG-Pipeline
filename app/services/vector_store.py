import shutil
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

from app.core.config import settings


class VectorStoreServices:
    def __init__(self):

        self.storage_path = Path(__file__).resolve().parents[2] / "qdrant_data"

        self.client = QdrantClient(path=str(self.storage_path))

        self.collection_name = "rag_documents"

        self._create_collection()

    def _create_collection(self):

        collections = self.client.get_collections().collections

        collection_exists = any(
            collection.name == self.collection_name for collection in collections
        )

        if not collection_exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=settings.EMBEDDING_DIMENSIONS,
                    distance=models.Distance.COSINE,
                ),
            )

    def store_chunks(self, embedded_chunks: list[dict]):

        if not embedded_chunks:
            return

        points = []

        for item in embedded_chunks:
            chunk = item["chunk"]
            embedding = item["embedding"]

            payload = {
                "content": chunk.content,
                "source": chunk.source,
                "file_type": chunk.file_type,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "metadata": chunk.metadata,
            }

            point = models.PointStruct(
                id=str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"{chunk.source}_{chunk.page_number}_{chunk.chunk_index}",
                    )
                ),
                vector=embedding,
                payload=payload,
            )

            points.append(point)

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )

    def search(self, query_embedding: list[float], limit: int = 5):

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            limit=limit,
            with_payload=True,
        )

        return results.points

    def reset_collection(self):

        print("\n--- RESET DIAGNOSTICS ---")

        print(
            "Points before reset:",
            self.client.count(collection_name=self.collection_name, exact=True).count,
        )

        # Close SQLite connections and release the storage lock.
        self.client.close()

        # Remove the entire local Qdrant database.
        if self.storage_path.exists():
            shutil.rmtree(self.storage_path)

        # Create a completely fresh Qdrant client.
        self.client = QdrantClient(path=str(self.storage_path))

        self._create_collection()

        print(
            "Points after reset:",
            self.client.count(collection_name=self.collection_name, exact=True).count,
        )

        print("--- END RESET DIAGNOSTICS ---\n")

    def close(self):
        self.client.close()
