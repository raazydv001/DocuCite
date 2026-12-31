
from config.llm import get_llm
from rag.retriever import retrieve_documents
from prompts.qa_prompt import QA_PROMPT


def answer_question(question, top_k=3):

    # Validate the user question.
    if not question or not question.strip():
        raise ValueError("Please enter a valid question.")

    # Step 1: Retrieve relevant document chunks.
    retrieved_documents = retrieve_documents(
        question=question,
        top_k=top_k
    )

    # Stop if no relevant documents are available.
    if not retrieved_documents:

        return {
            "answer": (
                "The answer was not found in the uploaded documents. "
                "Please upload and store your documents first."
            ),
            "sources": [],
            "retrieved_documents": []
        }

    # Step 2: Prepare document context.
    context_parts = []
    sources = []
    seen_sources = set()

    for document in retrieved_documents:

        metadata = document["metadata"]

        source = metadata.get("source", "Unknown")
        page = metadata.get("page")
        text = document["text"]

        # Create a citation label.
        if page is not None:

            citation = (
                f"[Source: {source}, Page: {page}]"
            )

        else:

            citation = f"[Source: {source}]"

        # Add source label and document text to context.
        context_parts.append(
            f"{citation}\n{text}"
        )

        # Keep unique source references for the UI.
        source_key = (source, page)

        if source_key not in seen_sources:

            sources.append({
                "source": source,
                "page": page
            })

            seen_sources.add(source_key)

    context = "\n\n".join(context_parts)

    # Step 3: Insert question and context into the prompt.
    formatted_prompt = QA_PROMPT.format(
        context=context,
        question=question
    )

    # Step 4: Initialize Gemini.
    llm = get_llm()

    # Step 5: Generate the answer.
    response = llm.invoke(formatted_prompt)

    # Handle different possible Gemini response formats.
    content = response.content

    if isinstance(content, str):

        answer = content

    elif isinstance(content, list):

        text_parts = []

        for item in content:

            if isinstance(item, str):

                text_parts.append(item)

            elif isinstance(item, dict) and item.get("text"):

                text_parts.append(item["text"])

        answer = "\n".join(text_parts).strip()

    else:

        answer = str(content)

    # Step 6: Return answer and source information.
    return {
        "answer": answer,
        "sources": sources,
        "retrieved_documents": retrieved_documents
    }
