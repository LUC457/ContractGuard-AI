"""PDF extraction, page-aware chunking, and optional Qdrant indexing."""

import hashlib
import re
import uuid
from io import BytesIO
from typing import Any, Dict, Iterable, List, Optional

from pypdf import PdfReader


HEADING_PATTERN = re.compile(
    r"^\s*(?:(?:\d+(?:\.\d+)*\.?)\s+\S.{2,}|[A-Z][A-Z\s/&-]{4,})\s*$"
)


def extract_pdf_pages(pdf_bytes: bytes) -> List[Dict[str, Any]]:
    """Return one-based page text records and report unreadable/empty PDFs clearly."""
    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")
    try:
        reader = PdfReader(BytesIO(pdf_bytes))
        if reader.is_encrypted:
            raise ValueError("The PDF is encrypted; upload an unlocked copy.")
        pages = [
            {"page_number": page_number, "text": page.extract_text() or ""}
            for page_number, page in enumerate(reader.pages, start=1)
        ]
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Could not read the uploaded PDF. Check that it is a valid PDF.") from exc

    if not pages or not any(page["text"].strip() for page in pages):
        raise ValueError("No selectable text was found. OCR the scanned PDF before uploading it.")
    return pages


def chunk_pdf_pages(
    pages: Iterable[Dict[str, Any]], chunk_size: int = 1200, overlap: int = 180
) -> List[Dict[str, Any]]:
    """Split page text into overlapping chunks while retaining page and section metadata."""
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller than chunk_size.")

    chunks: List[Dict[str, Any]] = []
    for page in pages:
        page_number = int(page["page_number"])
        text = str(page["text"]).strip()
        if not text:
            continue
        headings = []
        cursor = 0
        for line in text.splitlines():
            if HEADING_PATTERN.match(line):
                position = text.find(line, cursor)
                headings.append((position, line.strip()))
                cursor = max(cursor, position + len(line))

        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            section = next(
                (heading for position, heading in reversed(headings) if position <= start),
                None,
            )
            chunks.append(
                {
                    "text": text[start:end],
                    "page_number": page_number,
                    "section_number": section,
                    "chunk_index": len(chunks),
                }
            )
            if end == len(text):
                break
            start = end - overlap
    return chunks


def document_id_for(pdf_bytes: bytes) -> str:
    return hashlib.sha256(pdf_bytes).hexdigest()


def index_chunks(
    chunks: List[Dict[str, Any]],
    document_id: str,
    qdrant_url: str,
    qdrant_api_key: Optional[str],
    openai_api_key: str,
    collection_name: str = "contractguard_documents",
) -> int:
    """Create embeddings and upsert page-aware chunks; never hide provider errors."""
    if not chunks:
        raise ValueError("There are no text chunks to index.")
    if not qdrant_url.strip():
        raise ValueError("A Qdrant URL is required to index this document.")
    if not openai_api_key.strip():
        raise ValueError("An OpenAI API key is required to create document embeddings.")

    try:
        from openai import OpenAI
        from qdrant_client import QdrantClient, models

        openai_client = OpenAI(api_key=openai_api_key)
        qdrant_client = QdrantClient(
            url=qdrant_url.strip(), api_key=qdrant_api_key.strip() if qdrant_api_key else None
        )
        vectors = []
        texts = [chunk["text"] for chunk in chunks]
        for offset in range(0, len(texts), 64):
            response = openai_client.embeddings.create(
                model="text-embedding-3-small", input=texts[offset : offset + 64]
            )
            vectors.extend(item.embedding for item in response.data)

        if len(vectors) != len(chunks):
            raise RuntimeError("The embedding service returned an unexpected number of vectors.")
        if not qdrant_client.collection_exists(collection_name):
            qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
            )

        points = []
        for chunk, vector in zip(chunks, vectors):
            point_id = str(
                uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{chunk['chunk_index']}")
            )
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={**chunk, "document_id": document_id},
                )
            )
        qdrant_client.upsert(collection_name=collection_name, points=points, wait=True)
        return len(points)
    except (ValueError, RuntimeError):
        raise
    except Exception as exc:
        raise RuntimeError(
            "Qdrant indexing failed. Verify the Qdrant URL/API key and OpenAI access, "
            "then retry."
        ) from exc


def search_qdrant(
    query: str,
    document_id: str,
    qdrant_url: str,
    qdrant_api_key: Optional[str],
    openai_api_key: str,
    limit: int = 5,
    collection_name: str = "contractguard_documents",
) -> List[Dict[str, Any]]:
    """Retrieve chunks restricted to the uploaded document."""
    try:
        from openai import OpenAI
        from qdrant_client import QdrantClient, models

        openai_client = OpenAI(api_key=openai_api_key)
        embedding = openai_client.embeddings.create(
            model="text-embedding-3-small", input=query
        ).data[0].embedding
        client = QdrantClient(
            url=qdrant_url.strip(), api_key=qdrant_api_key.strip() if qdrant_api_key else None
        )
        response = client.query_points(
            collection_name=collection_name,
            query=embedding,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id", match=models.MatchValue(value=document_id)
                    )
                ]
            ),
            limit=limit,
            with_payload=True,
        )
        return [point.payload for point in response.points if point.payload]
    except Exception as exc:
        raise RuntimeError("Qdrant retrieval failed; check the configured endpoint and key.") from exc
