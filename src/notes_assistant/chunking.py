"""Split Markdown notes into chunks that follow the note's headings."""

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
# Requires a "key:" line, so an opening horizontal rule is not mistaken for YAML.
FRONTMATTER = re.compile(r"\A---\n[\w-]+[\w -]*:.*?\n---[ \t]*(?:\n|\Z)", re.DOTALL)


@dataclass(frozen=True)
class Chunk:
    source: str  # note path relative to the notes folder, e.g. "ai/rag.md"
    heading: str  # heading path, e.g. "RAG > Chunking"; "" before any heading
    text: str
    position: int

    @property
    def content(self) -> str:
        """Text to search over: the chunk plus the title and headings above it."""
        title = PurePosixPath(self.source).stem
        header = f"{title} > {self.heading}" if self.heading else title
        return f"{header}\n\n{self.text}"


def chunk_markdown(text: str, source: str, max_chars: int) -> list[Chunk]:
    """Split a note by heading, then split any section longer than max_chars.

    The limit applies to Chunk.text, not to the short header in Chunk.content.
    """
    text = FRONTMATTER.sub("", text.replace("\r\n", "\n"))
    pieces = [
        (heading, piece)
        for heading, body in _split_sections(text)
        for piece in _split_text(body, max_chars)
    ]
    return [
        Chunk(source=source, heading=heading, text=piece, position=i)
        for i, (heading, piece) in enumerate(pieces)
    ]


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Return (heading path, body) pairs in document order."""
    sections = []
    path: list[tuple[int, str]] = []  # (level, title) of the open headings
    body: list[str] = []
    open_fence = ""

    def close_section() -> None:
        sections.append((" > ".join(title for _, title in path), "\n".join(body)))
        body.clear()

    for line in text.split("\n"):
        fence = FENCE.match(line)
        if open_fence:
            # A block closes on the same marker, at least as long, with no text.
            if fence and fence[1].startswith(open_fence) and not fence[2].strip():
                open_fence = ""
        elif fence:
            open_fence = fence[1]
        elif heading := HEADING.match(line):
            close_section()
            level = len(heading[1])
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, heading[2]))
            continue
        body.append(line)

    close_section()
    return sections


def _split_text(text: str, max_chars: int) -> list[str]:
    """Split at the largest natural break that works: paragraph, line, word."""
    text = text.strip("\n")
    if not text.strip():
        return []
    if len(text) <= max_chars:
        return [text]

    separator = next((s for s in ("\n\n", "\n", " ") if s in text), None)
    if separator is None:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    chunks = []
    current = ""
    for part in text.split(separator):
        joined = f"{current}{separator}{part}" if current else part
        if len(joined) <= max_chars:
            current = joined
            continue
        chunks.extend(_split_text(current, max_chars))
        current = part
        if len(part) > max_chars:
            chunks.extend(_split_text(part, max_chars))
            current = ""
    chunks.extend(_split_text(current, max_chars))
    return chunks
