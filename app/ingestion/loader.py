from pathlib import Path

from pypdf import PdfReader

from app.ingestion.document import Document


class DocumentLoader:
    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

    def __init__(self, max_file_size_mb: int = 20):
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024

    def load(self, file_path: str | Path) -> list[Document]:
        path = Path(file_path)

        # Validate file existence
        if not path.exists() or not path.is_file():
            raise ValueError(f"File not found: {path}")

        # Validate extension
        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type : {extension}")

        # Validate File Size
        if path.stat().st_size > self.max_file_size_bytes:
            raise ValueError("File exceeds the maximum allowed size")

        # Load Files
        if extension == ".pdf":
            return self._load_pdf(path)

        if extension == ".txt":
            return self._load_text(path)

        if extension == ".md":
            return self._load_markdown(path)

        raise ValueError("Unsupported file type")

    def _load_pdf(self, path: Path) -> list[Document]:
        reader = PdfReader(path)
        documents = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = text.strip()

            if not text:
                continue

            documents.append(
                Document(
                    content=text,
                    source=path.name,
                    file_type="pdf",
                    page_number=page_number,
                    metadata={
                        "file_name": path.name,
                        "page_number": page_number,
                    },
                )
            )

        if not documents:
            raise ValueError(
                "No extractable text found in PDF. "
                "The PDF maybe scanned or image-based. "
            )

        return documents

    def _read_text_file(self, path: Path) -> tuple[str, str]:

        try:
            return path.read_text(encoding="utf-8-sig"), "utf-8"
        except UnicodeDecodeError:
            # Fallback for common Windows text encodings
            return path.read_text(encoding="cp1252"), "cp1252"

    def _load_text(self, path: Path) -> list[Document]:

        content, encoding = self._read_text_file(path)
        content = content.strip()

        if not content:
            raise ValueError("Text file is empty")

        return [
            Document(
                content=content,
                source=path.name,
                file_type="txt",
                metadata={
                    "file_name": path.name,
                    "encoding": encoding,
                },
            )
        ]

    def _load_markdown(self, path: Path) -> list[Document]:

        content, encoding = self._read_text_file(path)
        content = content.strip()

        if not content:
            raise ValueError("Markdown file is empty")

        return [
            Document(
                content=content,
                source=path.name,
                file_type="md",
                metadata={
                    "file_name": path.name,
                    "encoding": encoding,
                },
            )
        ]
