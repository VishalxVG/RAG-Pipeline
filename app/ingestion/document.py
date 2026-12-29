from pydantic import BaseModel, Field


class Document(BaseModel):
    content: str
    source: str
    file_type: str
    page_number: int | None = None
    metadata: dict = Field(default_factory=dict)
