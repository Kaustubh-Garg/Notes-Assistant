import pytest

from notes_assistant.chunking import chunk_markdown


def chunk(text, max_chars=1000):
    return chunk_markdown(text, source="ai/rag.md", max_chars=max_chars)


def test_each_section_keeps_its_heading_path():
    chunks = chunk("# RAG\nintro\n## Chunking\nsplit\n### Size\nsmall\n## Search\nfind")

    assert [(c.heading, c.text) for c in chunks] == [
        ("RAG", "intro"),
        ("RAG > Chunking", "split"),
        ("RAG > Chunking > Size", "small"),
        ("RAG > Search", "find"),
    ]
    assert [c.position for c in chunks] == [0, 1, 2, 3]


def test_text_before_the_first_heading_is_kept():
    chunks = chunk("loose text\n# Title\nbody")

    assert [(c.heading, c.text) for c in chunks] == [
        ("", "loose text"),
        ("Title", "body"),
    ]


def test_heading_without_text_makes_no_chunk_but_stays_in_the_path():
    chunks = chunk("# RAG\n## Chunking\nsplit")

    assert [(c.heading, c.text) for c in chunks] == [("RAG > Chunking", "split")]


def test_obsidian_tags_are_not_headings():
    assert [c.heading for c in chunk("# Title\n#machine-learning\nbody")] == ["Title"]


@pytest.mark.parametrize(
    "block",
    [
        "```python\n# comment\n```",
        "~~~\n# comment\n~~~",
        "````\n```\n# comment\n```\n````",
    ],
)
def test_hash_inside_a_code_block_is_not_a_heading(block):
    chunks = chunk(f"# Code\n{block}\n# After\nend")

    assert [(c.heading, c.text) for c in chunks] == [("Code", block), ("After", "end")]


def test_frontmatter_is_removed():
    chunks = chunk("---\ntags: [ai]\ndate: 2026-01-01\n---\n# Title\nbody")

    assert [(c.heading, c.text) for c in chunks] == [("Title", "body")]


def test_opening_horizontal_rule_is_not_frontmatter():
    chunks = chunk("---\nkeep this\n\n---\nand this")

    assert "keep this" in chunks[0].text


def test_long_section_is_split_between_paragraphs():
    first, second, third = "a" * 40, "b" * 40, "c" * 40
    chunks = chunk(f"# T\n{first}\n\n{second}\n\n{third}", max_chars=90)

    assert [c.text for c in chunks] == [f"{first}\n\n{second}", third]
    assert {c.heading for c in chunks} == {"T"}


@pytest.mark.parametrize(
    "body",
    [
        "word " * 200,  # one long line
        "line of text\n" * 100,  # no paragraph breaks
        "x" * 1000,  # nothing to split on
        "short\n\n" + "y " * 300 + "\n\nend",  # mixed
    ],
)
def test_no_chunk_exceeds_the_limit_and_no_text_is_lost(body):
    chunks = chunk(f"# T\n{body}", max_chars=100)

    assert all(0 < len(c.text) <= 100 for c in chunks)
    assert "".join("".join(c.text for c in chunks).split()) == "".join(body.split())


@pytest.mark.parametrize("text", ["", "\n\n  \n", "# Only a heading"])
def test_note_without_text_has_no_chunks(text):
    assert chunk(text) == []


def test_content_adds_the_note_title_and_headings():
    chunks = chunk("before\n# RAG\n## Chunking\nsplit")

    assert chunks[0].content == "rag\n\nbefore"
    assert chunks[1].content == "rag > RAG > Chunking\n\nsplit"


def test_windows_line_endings_are_handled():
    assert [(c.heading, c.text) for c in chunk("# T\r\none\r\ntwo")] == [
        ("T", "one\ntwo")
    ]
