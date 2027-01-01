class ContextBuilder:
    def build(self, retrieved_chunks: list) -> str:

        if not retrieved_chunks:
            return ""

        context_parts = []

        for index, result in enumerate(retrieved_chunks, start=1):
            payload = result.payload

            content = payload.get("content", "")
            source = payload.get("source", "Unknown source")
            page_number = payload.get("page_number")

            if not content.strip():
                continue

            source_information = f"Source: {source}"

            if page_number is not None:
                source_information += f" |  Page : {page_number}"

            context_parts.append(
                f"[Content {index}]\n[{source_information}]\n{content.strip()}"
            )

        return "\n\n".join(context_parts)
