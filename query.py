import asyncio

from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStoreServices
from app.services.context_builder import ContextBuilder
from app.services.retrieval import RetrivalService
from app.services.llm import LLMService
from app.services.rag import RAGService


async def main():
    # STEP 1 : Initialise dependencies
    embeddding_service = EmbeddingService()
    vector_store = VectorStoreServices()
    llm_service = LLMService()

    try:
        # STEP 2 : Initialise Rag Components
        retrieval_service = RetrivalService(
            embedding_service=embeddding_service,
            vector_store=vector_store,
        )

        context_builder = ContextBuilder()

        rag_service = RAGService(
            retrieval_service=retrieval_service,
            context_builder=context_builder,
            llm_service=llm_service,
        )

        # STEP 3 : Get user question
        question = input("\nAsk a Question:  \n")

        # STEP 4: Generate Answer
        answer = await rag_service.answer(
            question=question,
            limit=5,
        )

        print("\n" + "=" * 60)
        print("ANSWER:")
        print("=" * 60)
        print(answer)

    finally:
        await embeddding_service.close()
        await llm_service.close()
        vector_store.close()


if __name__ == "__main__":
    asyncio.run(main())
