import asyncio

from app.services.llm import LLMService


async def main():

    llm = LLMService()

    try:
        print("\nLLM Response:\n")

        async for token in llm.generate_stream(
            system_prompt="You are a helpful AI assistant.",
            user_prompt="Explain RAG in simple terms.",
        ):
            print(token, end="", flush=True)

        print("\n")

    finally:
        await llm.close()


if __name__ == "__main__":
    asyncio.run(main())
