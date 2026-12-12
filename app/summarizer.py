"""Single-document and multi-document summarization.

Long inputs are summarized in batches and then combined (map-reduce).
Every extracted chunk is included in some batch. The app does not cut off
the tail of a long document and call that a full summary.
"""

from app.config import settings
from app.grounding import SYSTEM_PROMPT
from app.rag_pipeline import RAGPipeline, RAGPipelineError
from app.vector_store import VectorStore

SUMMARY_STYLES = {
    "short": "Write a short summary in 4 to 6 sentences.",
    "detailed": "Write a detailed summary that keeps important specifications, limits, and conditions.",
    "bullets": "Write a bullet-point summary. One fact per bullet.",
    "executive": "Write an executive summary a manager can read in under a minute.",
    "takeaways": "List the key takeaways as bullets.",
    "custom": "Follow the user's custom summary instruction.",
}


def _style_instruction(style: str, custom_instruction: str | None) -> str:
    if style == "custom":
        instruction = (custom_instruction or "").strip()
        if not instruction:
            raise RAGPipelineError("A custom summary needs an instruction.", status_code=400)
        return instruction[:1000]
    if style not in SUMMARY_STYLES:
        raise RAGPipelineError(
            "Summary style must be short, detailed, bullets, executive, takeaways, or custom.",
            status_code=400,
        )
    return SUMMARY_STYLES[style]


def _batches(pieces: list[str], batch_chars: int) -> list[str]:
    groups: list[str] = []
    current: list[str] = []
    size = 0
    for piece in pieces:
        if current and size + len(piece) > batch_chars:
            groups.append("\n\n".join(current))
            current = []
            size = 0
        current.append(piece)
        size += len(piece)
    if current:
        groups.append("\n\n".join(current))
    return groups


def summarize_documents(
    pipeline: RAGPipeline,
    vector_store: VectorStore,
    document_ids: list[str],
    style: str,
    custom_instruction: str | None,
    provider: str | None,
    local_only: bool | None,
) -> dict:
    """Summarize one or more indexed documents with the selected provider."""
    if not document_ids:
        raise RAGPipelineError("Select at least one document to summarize.", status_code=400)

    wanted = set(document_ids)
    records = [rec for rec in vector_store.export_records() if rec.get("document_id") in wanted]
    if not records:
        raise RAGPipelineError("No indexed text was found for the selected documents.", status_code=404)

    records.sort(key=lambda rec: (str(rec.get("filename")), int(rec.get("chunk_index", 0))))
    pieces = [
        f"[{rec['filename']}, Page {rec['page_number']}]\n{rec['text']}"
        for rec in records
    ]
    instruction = _style_instruction(style, custom_instruction)
    system = (
        SYSTEM_PROMPT
        + "\nYou are writing a summary. Cover only what is in the supplied text. "
        "Keep source labels like [filename, Page N] when you state a specific fact."
    )
    filenames = sorted({str(rec["filename"]) for rec in records})
    batches = _batches(pieces, settings.summary_batch_chars)
    used_map_reduce = len(batches) > 1

    if not used_map_reduce:
        prompt = (
            f"{instruction}\n\n"
            "Summarize the complete document text below. Do not skip sections.\n\n"
            f"{batches[0]}"
        )
        generated = pipeline.generate(
            user_prompt=prompt,
            system_prompt=system,
            provider=provider,
            local_only=local_only,
        )
        summary = generated.text
    else:
        partials: list[str] = []
        last = None
        for index, batch in enumerate(batches, start=1):
            prompt = (
                f"Summarize part {index} of {len(batches)}. Keep specific facts and source labels. "
                "This is one part of a longer document, not the whole document.\n\n"
                f"{batch}"
            )
            last = pipeline.generate(
                user_prompt=prompt,
                system_prompt=system,
                provider=provider,
                local_only=local_only,
            )
            partials.append(last.text)
        reduce_prompt = (
            f"{instruction}\n\n"
            "Combine these partial summaries into one summary of the full document set. "
            "The partial summaries together cover the entire text. Do not claim something was "
            "omitted unless a partial summary says it was missing.\n\n"
            + "\n\n".join(f"Partial {i}:\n{text}" for i, text in enumerate(partials, start=1))
        )
        generated = pipeline.generate(
            user_prompt=reduce_prompt,
            system_prompt=system,
            provider=provider,
            local_only=local_only,
        )
        summary = generated.text

    return {
        "summary": summary,
        "style": style,
        "document_ids": document_ids,
        "filenames": filenames,
        "chunks_covered": len(records),
        "map_reduce": used_map_reduce,
        "provider_used": generated.provider_used,
        "model_used": generated.model_used,
        "requested_provider": generated.requested_provider,
        "fallback_triggered": generated.fallback_triggered,
        "fallback_reason": generated.fallback_reason,
        "local_only": generated.local_only,
        "latency_ms": generated.latency_ms,
    }
