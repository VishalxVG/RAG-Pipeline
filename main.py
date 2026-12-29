from app.ingestion.loader import DocumentLoader
from app.ingestion.chunker import ChunkingService


def main():
    loader = DocumentLoader()

    chunker = ChunkingService(
        chunk_size=2000,
        chunk_overlap=300,
    )

    files = [
        "data/sample.txt",
        "data/sample.md",
        "data/sample.pdf",
    ]

    for file_path in files:
        print(f"\n{'=' * 60}")
        print(f"Processing: {file_path}")

        try:
            documents = loader.load(file_path)

            all_chunks = []

            for document in documents:
                chunks = chunker.chunk_document(document)
                all_chunks.extend(chunks)

            print(f"Document extracted: {len(documents)}")
            print(f"Total chunks generated: {len(all_chunks)}")

            for chunk in all_chunks:
                print(f"\nChunk Index : {chunk.chunk_index}")
                print(f"Source:{chunk.source}")
                print(f"Page : {chunk.page_number}")
                print(f"Characters: {len(chunk.content)}")
                print(f"Content:\n{chunk.content[:400]}")

        except Exception as error:
            print(f"Error : {error}")


if __name__ == "__main__":
    main()
