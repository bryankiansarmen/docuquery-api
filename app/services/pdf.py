import os

import pymupdf

# Small chunks keep retrieval precise and page references meaningful. This is
# also well under Pinecone's 40 KB metadata limit per record.
MAX_CHUNK_BYTES = 2000
DEFAULT_OVERLAP_LINES = 2
# A small file can hold a great deal of text, and all of it is paid for.
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "300"))
MAX_PDF_CHARS = int(os.getenv("MAX_PDF_CHARS", "2000000"))
NO_TEXT_MESSAGE = "This PDF has no selectable text. It may be a scanned document."


class UnreadablePdf(ValueError):
    """A PDF that can never be processed; the message is safe to show users."""


def extract_pages_from_pdf(file_stream: bytes) -> list[str]:
    """Return the text of every page, keeping blank ones so positions match."""
    try:
        document = pymupdf.open(stream=file_stream, filetype="pdf")
    except Exception as error:
        raise UnreadablePdf("This file could not be read as a PDF.") from error

    try:
        if document.needs_pass:
            raise UnreadablePdf(
                "This PDF is password-protected. Remove the password and upload it again."
            )
        if document.page_count > MAX_PDF_PAGES:
            raise UnreadablePdf(f"This PDF has {document.page_count} pages. The limit is {MAX_PDF_PAGES}.")
        pages = []
        total_chars = 0
        for page in document:
            pages.append(page.get_text())
            total_chars += len(pages[-1])
            if total_chars > MAX_PDF_CHARS:
                raise UnreadablePdf("This PDF has too much text to process. Please split it into smaller files.")
        is_repaired = document.is_repaired
    finally:
        document.close()

    if not any(page.strip() for page in pages):
        # A damaged file can be "repaired" into empty pages; it is not a scan.
        if is_repaired:
            raise UnreadablePdf("This file could not be read as a PDF.")
        raise UnreadablePdf(NO_TEXT_MESSAGE)
    return pages


def _split_long_line(line: str, max_bytes: int) -> list[str]:
    """Break a single line that exceeds max_bytes into smaller word-based pieces."""
    if len(line.encode("utf-8")) + 1 <= max_bytes:
        return [line]

    pieces = []
    current = ""
    for word in line.split(" "):
        candidate = f"{current} {word}" if current else word
        if len(candidate.encode("utf-8")) + 1 > max_bytes:
            if current:
                pieces.append(current)
            # Leave one byte for the newline added when the chunk is joined.
            if len(word.encode("utf-8")) + 1 <= max_bytes:
                current = word
            else:
                # The word alone exceeds max_bytes; slice it by bytes.
                pieces.extend(_split_by_bytes(word, max(1, max_bytes - 1)))
                current = ""
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _split_by_bytes(text: str, max_bytes: int) -> list[str]:
    """Slice a long token into pieces of, at most, max_bytes bytes."""
    pieces = []
    current = ""
    current_bytes = 0
    for char in text:
        char_bytes = len(char.encode("utf-8"))
        if current_bytes + char_bytes > max_bytes:
            pieces.append(current)
            current = char
            current_bytes = char_bytes
        else:
            current += char
            current_bytes += char_bytes
    if current:
        pieces.append(current)
    return pieces


def chunk_text(
    text: str,
    max_bytes: int = MAX_CHUNK_BYTES,
    overlap_lines: int = DEFAULT_OVERLAP_LINES,
) -> list[dict]:
    """Line-based chunking respecting the vector store's record size limit.

    Lines are accumulated into chunks of, at most, ``max_bytes`` bytes. Chunks
    that would otherwise fall on a sequence boundary carry an overlap of the
    previous chunk's trailing lines to preserve context across splits.

    Returns a list of ``{"index": int, "text": str}`` payloads.
    """
    if not text:
        return []

    chunks = []
    buffer: list[str] = []
    buffer_bytes = 0

    def flush():
        nonlocal buffer, buffer_bytes
        if buffer:
            chunks.append({"index": len(chunks), "text": "\n".join(buffer)})

        if overlap_lines > 0:
            overlap = buffer[-overlap_lines:] if buffer else []
            buffer = list(overlap)
            buffer_bytes = sum(len(line.encode("utf-8")) + 1 for line in overlap)
        else:
            buffer = []
            buffer_bytes = 0

    for raw_line in text.split("\n"):
        line = raw_line.rstrip("\r")
        for piece in _split_long_line(line, max_bytes):
            piece_bytes = len(piece.encode("utf-8")) + 1  # +1 for the newline
            if buffer and buffer_bytes + piece_bytes > max_bytes:
                flush()
                # Overlap can itself fill the budget. Drop the oldest overlap
                # lines until the next piece fits, so no chunk exceeds the
                # store's record limit.
                while buffer and buffer_bytes + piece_bytes > max_bytes:
                    removed = buffer.pop(0)
                    buffer_bytes -= len(removed.encode("utf-8")) + 1
            buffer.append(piece)
            buffer_bytes += piece_bytes

    flush()
    return chunks


def chunk_pages(pages: list[str]) -> list[dict]:
    """Chunk each page on its own, so every chunk belongs to one page.

    Returns ``{"index": int, "text": str, "page": int}`` payloads. ``page``
    starts at 1 and ``index`` is unique across the document. Chunks without a
    letter or digit hold nothing to search for and are dropped.
    """
    chunks = []
    for page_number, page in enumerate(pages, start=1):
        for chunk in chunk_text(page):
            if any(char.isalnum() for char in chunk["text"]):
                chunks.append({"index": len(chunks), "text": chunk["text"], "page": page_number})
    if not chunks:
        raise UnreadablePdf(NO_TEXT_MESSAGE)
    return chunks
