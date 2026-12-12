from io import BytesIO
from typing import Dict, List
from pypdf import PdfReader


def extract_chunks_from_pdf(
    file_bytes: bytes,
    filename: str,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> List[Dict[str, str | int]]:
    reader = PdfReader(BytesIO(file_bytes))
    chunks: List[Dict[str, str | int]] = []
    step = max(1, chunk_size - chunk_overlap)

    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue

        for i in range(0, len(text), step):
            chunk_text = text[i : i + chunk_size].strip()
            if chunk_text:
                chunks.append(
                    {
                        "source": filename,
                        "page": page_num,
                        "text": chunk_text,
                    }
                )

    return chunks
