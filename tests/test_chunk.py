from app.ingest import chunk_text


def test_chunks_respect_size():
    chunks = chunk_text("word " * 500, size=200, overlap=50)
    assert chunks
    assert all(len(c) <= 200 for c in chunks)


def test_overlap_repeats_tail():
    text = "abcdefghij" * 30
    chunks = chunk_text(text, size=100, overlap=20)
    assert chunks[0][-20:] == chunks[1][:20]


def test_blank_input_gives_nothing():
    assert chunk_text("   \n\t ") == []
