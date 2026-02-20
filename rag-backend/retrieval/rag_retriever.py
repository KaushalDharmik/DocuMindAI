from vectorstore.faiss_store import load_faiss_index


def retrieve_context(query: str, k: int = 3):
    db = load_faiss_index()
    # Use similarity_search_with_score to get distances (L2 squared)
    results_with_score = db.similarity_search_with_score(query, k=k)

    context_parts = []
    metadata_list = []
    similarities = []

    for doc, score in results_with_score:
        # FAISS returns squared L2 distance.
        # Cosine Similarity = 1 - (distance^2) / 2
        # Since score is distance^2:
        similarity = 1 - (score / 2)
        similarities.append(similarity)

        meta = doc.metadata
        metadata_list.append(meta)

        doc_name = meta.get("document_name", "Unknown")
        # PyPDFLoader uses 'page' (0-indexed usually)
        page = meta.get("page", "Unknown")
        if isinstance(page, int):
            page_display = page + 1
        else:
            page_display = page

        section = meta.get("section", "")

        # Format context header
        header = f"[Doc: {doc_name} | Page: {page_display}"
        if section:
            header += f" | Section: {section}"
        header += "]"

        context_parts.append(f"{header}\n{doc.page_content}")

    context = "\n\n".join(context_parts)

    # Calculate average similarity
    avg_score = sum(similarities) / len(similarities) if similarities else 0.0

    # Map to confidence level
    if avg_score > 0.85:
        level = "High"
    elif avg_score >= 0.6:
        level = "Medium"
    else:
        level = "Low"

    confidence = f"{level} ({avg_score:.0%})"

    return context, metadata_list, confidence
