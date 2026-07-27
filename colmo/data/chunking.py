"""Traceable fixed-token and section-preserving document chunking."""

from __future__ import annotations

import tiktoken

from colmo.config import ChunkingConfig
from colmo.schemas import Chunk, Document


def chunk_documents(
    documents: list[Document],
    config: ChunkingConfig,
    *,
    encoding_name: str = "cl100k_base",
) -> list[Chunk]:
    """Chunk documents deterministically while preserving source identifiers."""
    encoding = tiktoken.get_encoding(encoding_name)
    chunks: list[Chunk] = []
    for document in documents:
        token_ids = encoding.encode(document.text)
        section = document.section_id or "root"
        if config.strategy in {"section", "semantic"}:
            chunks.append(
                Chunk(
                    chunk_id=f"{document.document_id}:{section}:chunk-0000",
                    document_id=document.document_id,
                    section_id=document.section_id,
                    text=document.text,
                    start_token=0,
                    end_token=len(token_ids),
                    token_count=len(token_ids),
                    metadata={"strategy": config.strategy, "encoding": encoding_name},
                )
            )
            continue
        if config.strategy != "fixed_token":
            raise ValueError(f"unsupported chunking strategy {config.strategy!r}")
        start = 0
        index = 0
        while start < len(token_ids):
            end = min(start + config.chunk_size_tokens, len(token_ids))
            chunks.append(
                Chunk(
                    chunk_id=f"{document.document_id}:{section}:chunk-{index:04d}",
                    document_id=document.document_id,
                    section_id=document.section_id,
                    text=encoding.decode(token_ids[start:end]),
                    start_token=start,
                    end_token=end,
                    token_count=end - start,
                    metadata={"strategy": config.strategy, "encoding": encoding_name},
                )
            )
            if end == len(token_ids):
                break
            start = end - config.overlap_tokens
            index += 1
    return chunks
