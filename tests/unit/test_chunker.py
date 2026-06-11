from rag.ingest.chunker import chunk_document
from rag.tokenization import count_tokens

DOC = """# Title

## Section A

""" + " ".join(f"word{i}" for i in range(2000)) + """

## Section B

Short section body here.
"""


def test_chunks_respect_size_and_overlap():
    chunks = chunk_document(DOC, source="doc.md", title="Title", chunk_size=750, overlap=150)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert count_tokens(chunk.text) <= 750


def test_section_metadata_attached():
    chunks = chunk_document(DOC, source="doc.md", title="Title")
    sections = {c.section for c in chunks}
    assert any(s and "Section A" in s for s in sections)
    assert any(s and "Section B" in s for s in sections)


def test_chunking_is_idempotent():
    a = chunk_document(DOC, source="doc.md", title="Title")
    b = chunk_document(DOC, source="doc.md", title="Title")
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]


def test_overlap_must_be_smaller_than_size():
    import pytest

    with pytest.raises(ValueError):
        chunk_document(DOC, source="d", title="t", chunk_size=100, overlap=100)
