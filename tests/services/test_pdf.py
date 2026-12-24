from unittest.mock import MagicMock

import pymupdf
import pytest

from app.services.pdf import (
    MAX_CHUNK_BYTES,
    UnreadablePdf,
    _split_long_line,
    chunk_pages,
    chunk_text,
    extract_pages_from_pdf,
)

def test_max_chunk_bytes_within_store_limit():
    assert MAX_CHUNK_BYTES <= 40_000

def test_chunk_text_small_text():
    text = "hello world"

    chunks = chunk_text(text)

    assert len(chunks) == 1
    assert chunks[0]["text"] == "hello world"
    assert chunks[0]["index"] == 0

def test_chunk_text_line_based():
    text = "line one\nline two\nline three\nline four\nline five\nline six\n"

    chunks = chunk_text(text, max_bytes=40, overlap_lines=0)

    assert len(chunks) > 1
    for chunk in chunks:
        assert isinstance(chunk, dict)
        assert "text" in chunk
        assert "index" in chunk
        assert len(chunk["text"].encode("utf-8")) <= 40

def test_chunk_text_respects_max_bytes():
    text = "a" * 100 + "\n" + "b" * 100 + "\n" + "c" * 100

    chunks = chunk_text(text, max_bytes=50, overlap_lines=0)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk["text"].encode("utf-8")) <= 50

def test_chunk_text_splits_long_line():
    text = "word " * 40

    chunks = chunk_text(text, max_bytes=20, overlap_lines=0)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk["text"].encode("utf-8")) <= 20

def test_chunk_text_overlap_preserves_context():
    lines = [f"line {i} content" for i in range(20)]
    text = "\n".join(lines)

    chunks = chunk_text(text, max_bytes=80, overlap_lines=2)

    assert len(chunks) >= 2
    for current, following in zip(chunks, chunks[1:]):
        current_tail = current["text"].split("\n")[-2:]
        following_head = following["text"].split("\n")[:2]
        assert following_head == current_tail

def test_chunk_text_overlap_never_exceeds_max_bytes():
    # Long lines leave the overlap with no room for the next piece. The oldest
    # overlap lines must be dropped rather than producing an oversized chunk.
    text = ("x" * 1990 + "\n") * 4

    chunks = chunk_text(text)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk["text"].encode("utf-8")) <= MAX_CHUNK_BYTES

def test_chunk_text_empty():
    assert chunk_text("") == []

def test_chunk_pages_numbers_pages_and_skips_blank_ones():
    chunks = chunk_pages(["first", "  \n", "third"])
    assert chunks == [{"index": 0, "text": "first", "page": 1},
                      {"index": 1, "text": "third", "page": 3}]

def test_chunk_pages_drops_chunks_without_letters_or_digits():
    chunks = chunk_pages(["first", "\u2022 \u2014\n***", "7", "\u65e5\u672c\u8a9e", "\u0645\u0631\u062d\u0628\u0627"])

    assert [(c["index"], c["page"]) for c in chunks] == [(0, 1), (1, 3), (2, 4), (3, 5)]

def test_chunk_pages_without_any_usable_text_is_unreadable():
    with pytest.raises(UnreadablePdf, match="no selectable text"):
        chunk_pages(["\u2022", "\n- - -\n"])

def test_chunk_pages_keeps_indexes_unique_when_a_page_splits():
    chunks = chunk_pages(["word " * 1000, "end"])
    assert [c["index"] for c in chunks] == list(range(len(chunks)))
    assert chunks[-1]["page"] == 2
    assert all(len(c["text"].encode()) <= 2000 for c in chunks)

@pytest.mark.parametrize(
    "page",
    ["\u65e5" * 3000, "\u00e9t\u00e9 \U0001f600 " * 600, ("\u65e5" * 300 + "\n") * 8],
    ids=["unbroken-token", "long-line", "many-lines"],
)
def test_chunk_pages_limits_multi_byte_text_by_bytes(page):
    chunks = chunk_pages([page])

    assert len(chunks) > 1
    assert all(len(c["text"].encode("utf-8")) <= 2000 for c in chunks)

def test_long_line_split_leaves_no_one_word_chunk():
    line = "word " * 1000

    chunks = chunk_pages([line])

    assert all(len(c["text"].split()) > 1 for c in chunks)
    assert all(len(c["text"].encode("utf-8")) <= 2000 for c in chunks)
    pieces = _split_long_line(line, MAX_CHUNK_BYTES)
    assert " ".join(pieces).split() == ["word"] * 1000

def test_long_line_with_an_oversized_word_keeps_all_text_within_the_limit():
    long_word = "x" * 30
    line = f"alpha bravo charlie delta echo {long_word} foxtrot golf hotel india juliett"

    pieces = _split_long_line(line, 20)

    # Only the word that cannot fit on its own is cut.
    assert pieces == ["alpha bravo charlie", "delta echo", "x" * 19, "x" * 11,
                      "foxtrot golf hotel", "india juliett"]
    assert "".join(pieces).replace(" ", "") == line.replace(" ", "")
    chunks = chunk_text(line, max_bytes=20, overlap_lines=0)
    assert all(len(c["text"].encode("utf-8")) <= 20 for c in chunks)

def test_extract_pages_from_pdf(mocker):
    mock_doc = MagicMock(page_count=2)
    mock_doc.needs_pass = False
    mock_page_1 = MagicMock()
    mock_page_1.get_text.return_value = "Page 1 Text. "
    mock_page_2 = MagicMock()
    mock_page_2.get_text.return_value = "Page 2 Text."

    # Mock pymupdf Document iterator behavior
    mock_doc.__iter__.return_value = [mock_page_1, mock_page_2]

    mock_pymupdf = mocker.patch("app.services.pdf.pymupdf")
    mock_pymupdf.open.return_value = mock_doc

    pages = extract_pages_from_pdf(b"fake-bytes")

    assert pages == ["Page 1 Text. ", "Page 2 Text."]
    mock_pymupdf.open.assert_called_once_with(stream=b"fake-bytes", filetype="pdf")
    mock_doc.close.assert_called_once()

def _pdf_bytes(text: str = "", **save_options) -> bytes:
    with pymupdf.open() as document:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
        return document.tobytes(**save_options)

@pytest.mark.parametrize(
    "file_bytes, message",
    [
        (
            _pdf_bytes(),
            "This PDF has no selectable text. It may be a scanned document.",
        ),
        (
            _pdf_bytes(
                "secret", encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y"
            ),
            "This PDF is password-protected. Remove the password and upload it again.",
        ),
        (b"not a pdf", "This file could not be read as a PDF."),
        (b"", "This file could not be read as a PDF."),
    ],
    ids=["blank", "encrypted", "not-a-pdf", "empty"],
)
def test_unreadable_pdf_has_a_user_safe_reason(file_bytes, message):
    with pytest.raises(UnreadablePdf) as raised:
        extract_pages_from_pdf(file_bytes)

    assert str(raised.value) == message

def test_blank_pages_are_kept_so_page_numbers_stay_correct():
    with pymupdf.open() as document:
        document.new_page()
        document.new_page().insert_text((72, 72), "second")
        file_bytes = document.tobytes()

    assert extract_pages_from_pdf(file_bytes) == ["", "second\n"]

def test_truncated_pdf_is_reported_as_unreadable_not_as_a_scan():
    # An embedded font sits ahead of the page text, so half the file still
    # opens (after repair) but has lost every word.
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_font(fontname="F0", fontbuffer=pymupdf.Font("helv").buffer)
        page.insert_text((72, 72), "Annual leave is twenty days.", fontname="F0")
        file_bytes = document.tobytes()
    truncated = file_bytes[: len(file_bytes) // 2]
    with pymupdf.open(stream=truncated, filetype="pdf") as document:
        assert document.is_repaired
    assert "Annual leave" in extract_pages_from_pdf(file_bytes)[0]

    with pytest.raises(UnreadablePdf) as raised:
        extract_pages_from_pdf(truncated)

    assert str(raised.value) == "This file could not be read as a PDF."

def test_document_is_closed_when_reading_a_page_fails(mocker):
    mock_doc = MagicMock(page_count=1)
    mock_doc.needs_pass = False
    mock_doc.__iter__.side_effect = RuntimeError("corrupt page")
    mocker.patch("app.services.pdf.pymupdf").open.return_value = mock_doc

    with pytest.raises(RuntimeError):
        extract_pages_from_pdf(b"fake-bytes")

    mock_doc.close.assert_called_once()


def pdf_bytes(pages: int, text: str = "hello world") -> bytes:
    document = pymupdf.open()
    for _ in range(pages):
        document.new_page().insert_text((72, 72), text)
    return document.tobytes()


def test_a_pdf_with_too_many_pages_is_refused(mocker):
    mocker.patch("app.services.pdf.MAX_PDF_PAGES", 3)

    assert len(extract_pages_from_pdf(pdf_bytes(3))) == 3
    with pytest.raises(UnreadablePdf, match=r"^This PDF has 4 pages\. The limit is 3\.$"):
        extract_pages_from_pdf(pdf_bytes(4))


def test_a_pdf_with_too_much_text_is_refused(mocker):
    size = len(extract_pages_from_pdf(pdf_bytes(1))[0])
    mocker.patch("app.services.pdf.MAX_PDF_CHARS", 2 * size)

    assert len(extract_pages_from_pdf(pdf_bytes(2))) == 2
    with pytest.raises(UnreadablePdf, match="^This PDF has too much text to process"):
        extract_pages_from_pdf(pdf_bytes(3))
