from pydantic import BaseModel, Field


class Chunk(BaseModel):
    content: str
    source: str
    file_type: str
    page_number: int | None = None
    chunk_index: int
    metadata: dict = Field(default_factory=dict)
