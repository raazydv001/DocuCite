
from config.llm import get_llm
from rag.retriever import retrieve_documents
from prompts.qa_prompt import QA_PROMPT


# --------------------------------------------------
# Helper: Extract text from Gemini response
# --------------------------------------------------

def extract_response_text(response):

    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        text_parts = []

        for item in content:

            if isinstance(item, str):
                text_parts.append(item)

            elif isinstance(item, dict) and item.get("text"):
                text_parts.append(item["text"])

        return "\n".join(text_parts).strip()

    return str(content)


# --------------------------------------------------
# Main RAG Question Answering Function
# --------------------------------------------------

def answer_question(question, top_k=3):

    # Step 1: Validate question.
    if not question or not question.strip():
        raise ValueError("Please enter a valid question.")

    # Step 2: Retrieve relevant document chunks.
    retrieved_documents = retrieve_documents(
        question=question,
        top_k=top_k
    )

    # Step 3: Handle empty retrieval.
    if not retrieved_documents:

        return {
            "answer": (
                "No relevant document chunks were found. "
                "Please upload your documents, extract their text, "
                "create chunks and store them in ChromaDB."
            ),
            "sources": [],
            "retrieved_documents": []
        }

    # Step 4: Prepare document context and citations.
    context_parts = []
    sources = []
    seen_sources = set()

    for document in retrieved_documents:

        metadata = document.get("metadata") or {}

        source = metadata.get("source", "Unknown")
        page = metadata.get("page")
        text = document.get("text", "").strip()

        if not text:
            continue

        # Add source information to the context.
        if page is not None:
            citation = f"[Source: {source}, Page: {page}]"
        else:
            citation = f"[Source: {source}]"

        context_parts.append(
            f"{citation}\n{text}"
        )

        # Keep unique sources for the UI.
        source_key = (source, page)

        if source_key not in seen_sources:

            sources.append({
                "source": source,
                "page": page
            })

            seen_sources.add(source_key)

    # Handle documents containing only empty text.
    if not context_parts:

        return {
            "answer": "No readable document content was retrieved.",
            "sources": [],
            "retrieved_documents": []
        }

    context = "\n\n".join(context_parts)

    # Step 5: Prepare the Gemini prompt.
    formatted_prompt = QA_PROMPT.format(
        context=context,
        question=question
    )

    # Step 6: Initialize Gemini.
    llm = get_llm()

    # Step 7: Generate the answer.
    response = llm.invoke(formatted_prompt)

    answer = extract_response_text(response)

    # Step 8: Return answer and source information.
    return {
        "answer": answer,
        "sources": sources,
        "retrieved_documents": retrieved_documents
    }
