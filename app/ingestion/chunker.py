from app.ingestion.document import Document
from app.ingestion.chunk import Chunk


class ChunkingService:
    def __init__(
        self,
        chunk_size: int = 2000,
        chunk_overlap: int = 300,
    ):
        if chunk_size < 0:
            raise ValueError("Chunk size must be greater than zero")

        if chunk_overlap < 0:
            raise ValueError("Chunk overlap cannot be negative")

        if chunk_overlap >= chunk_size:
            raise ValueError("Overlap must be smaller than chunk size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Seperators are tried in order of preferance
        self.seperators = [
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ]

    def _split_text(self, text: str, seperators: list[str]) -> list[str]:

        if len(text) <= self.chunk_size:
            return [text]

        if not seperators:
            # Last Resort : Hard Split
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]

        seperator = seperators[0]

        if seperator:
            parts = text.split(seperator)
        else:
            parts = list(text)

        chunks = []
        current_chunk = ""

        for part in parts:
            candidate = current_chunk + seperator + part if current_chunk else part

            if len(candidate) <= self.chunk_size:
                current_chunk = candidate
                continue
            if current_chunk:
                chunks.append(current_chunk)

            # If an individual part is too large
            # recursively split it using finer seprators

            if len(part) > self.chunk_size:
                smaller_chunks = self._split_text(
                    part,
                    seperators[1:],
                )

                chunks.extend(smaller_chunks)
                current_chunk = ""
            else:
                current_chunk = part

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def _add_overlap(self, chunks: list[str]) -> list[str]:

        if not chunks or self.chunk_overlap == 0:
            return chunks

        overlapped_chunks = [chunks[0]]

        for index in range(1, len(chunks)):
            previous_chunk = chunks[index - 1]

            overlap = previous_chunk[-self.chunk_overlap :]

            current_chunk = chunks[index]

            overlapped_chunks.append(overlap + current_chunk)

        return overlapped_chunks

    def chunk_document(self, document: Document) -> list[Chunk]:

        if not document.content.strip():
            return []

        raw_chunks = self._split_text(document.content, self.seperators)

        overlapped_chunks = self._add_overlap(raw_chunks)

        chunks = []

        for index, content in enumerate(overlapped_chunks):
            content = content.strip()

            if not content:
                continue

            chunks.append(
                Chunk(
                    content=content,
                    source=document.source,
                    file_type=document.file_type,
                    page_number=document.page_number,
                    chunk_index=index,
                    metadata=document.metadata.copy(),
                )
            )
        return chunks
