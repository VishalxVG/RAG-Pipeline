from openai import AsyncOpenAI

from app.core.config import settings


class EmbeddingService:
    def __init__(self):
        self.client = AsyncOpenAI(
            base_url=settings.LLM_BASE_URL,
            api_key=settings.LLM_API_KEY,
            timeout=30.0,
            max_retries=2,
        )

        self.model = settings.EMBEDDING_MODEL
        self.expected_dimensions = settings.EMBEDDING_DIMENSIONS

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:

        if not texts:
            raise ValueError("Input texts cannot be empty")

        if any(not text.strip() for text in texts):
            raise ValueError("Input texts cannot contain empty strings")

        response = await self.client.embeddings.create(
            model=self.model,
            input=texts,
        )

        # Sort results by their original input index
        results = sorted(response.data, key=lambda item: item.index)

        embeddings = [item.embedding for item in results]

        # Validate embeddig dimensions
        for embedding in embeddings:
            if len(embedding) != self.expected_dimensions:
                raise ValueError(
                    f"Expected  {self.expected_dimensions} dimensions, "
                    f"received {len(embedding)}"
                )

        return embeddings

    async def close(self):
        await self.client.close()
