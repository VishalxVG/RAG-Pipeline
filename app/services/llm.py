from openai import AsyncOpenAI

from app.core.config import settings


class LLMService:
    def __init__(self):
        self.client = AsyncOpenAI(
            base_url=settings.LLM_BASE_URL,
            api_key=settings.LLM_API_KEY,
            timeout=60.0,
            max_retries=2,
        )
        self.model = settings.LLM_MODEL

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        if not system_prompt.strip():
            raise ValueError("System Prompt cannot be empty")

        if not user_prompt.strip():
            raise ValueError("User Prompt cannot be empty")

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            temperature=0.2,
        )

        answer = response.choices[0].message.content

        if not answer:
            raise ValueError("LLM returned an empty response")

        return answer.strip()

    async def generate_stream(
        self,
        system_prompt: str,
        user_prompt: str,
    ):
        if not system_prompt.strip():
            raise ValueError("System Prompt cannot be empty")
        if not user_prompt.strip():
            raise ValueError("User Prompt cannot be empty")

        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            temperature=0.2,
            stream=True,
        )

        async for chunk in stream:
            # Some stream events may not contain choices
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            content = delta.content

            if content:
                yield content

    async def close(self):
        await self.client.close()
