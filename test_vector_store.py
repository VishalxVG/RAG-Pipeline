from qdrant_client import QdrantClient

client = QdrantClient(path="./qdrant_data")

collection = client.get_collection("rag_documents")

print("Collection:", "rag_documents")
print("Stored points:", collection.points_count)
print("Vector dimensions:", collection.config.params.vectors.size)

client.close()
