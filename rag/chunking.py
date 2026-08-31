"""
Splits a markdown file's body into small chunks for embedding.

Two strategies, auto-selected:
- Heading-based: if the doc has ## / ### headings (platform/background docs),
each heading + its content becomes one chunk, then oversized chunks are
split further (see _split_large_chunk) so one embedding vector doesn't
have to represent several unrelated sub-topics at once.
- Bullet-based: if the doc is mostly a flat bullet list (trend snippet docs),
each top-level bullet becomes its own chunk.
"""

import re

# Chunks longer than this get split further -- tuned to keep each chunk
# focused on roughly one sub-topic rather than a whole multi-point chapter.
MAX_CHUNK_CHARS = 600

NUMBERED_ITEM_PATTERN = re.compile(r"^\d+\.\s+\*\*.+$", re.MULTILINE)


def _normalize(text: str) -> str:
    """Strip markdown heading markers/whitespace so '## Chapter Seven: X' and
    'Chapter Seven: X' compare equal when checking for heading-only chunks."""
    return re.sub(r"^#{1,6}\s*", "", text.strip()).strip().lower()


def _split_large_chunk(chunk: str) -> list[str]:
    """
    A heading-level chunk that's still long (e.g. a whole chapter with several
    numbered sub-points) gets split further so retrieval isn't matching against
    one blurry averaged-over-everything vector.

    Strategy: split on numbered list items ("1. **Secure the Border.**...") if
    present, keeping the heading line attached to each piece for context.
    Falls back to paragraph splitting if there's no numbering to key off of.
    """
    if len(chunk) <= MAX_CHUNK_CHARS:
        return [chunk]

    lines = chunk.splitlines()
    heading_line = lines[0] if lines and lines[0].lstrip().startswith("#") else ""
    body = "\n".join(lines[1:]) if heading_line else chunk

    items = list(NUMBERED_ITEM_PATTERN.finditer(body))
    if len(items) >= 2:
        sub_chunks = []
        for i, match in enumerate(items):
            start = match.start()
            end = items[i + 1].start() if i + 1 < len(items) else len(body)
            text = body[start:end].strip()
            if text and _normalize(text) != _normalize(heading_line):
                sub_chunks.append(
                    f"{heading_line}\n{text}".strip() if heading_line else text
                )
        return sub_chunks if sub_chunks else [chunk]

    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
    paragraphs = [p for p in paragraphs if _normalize(p) != _normalize(heading_line)]
    if len(paragraphs) >= 2:
        return [
            f"{heading_line}\n{p}".strip() if heading_line else p for p in paragraphs
        ]
    if len(paragraphs) == 1:
        return [
            f"{heading_line}\n{paragraphs[0]}".strip()
            if heading_line
            else paragraphs[0]
        ]

    return [chunk]


def chunk_markdown(body: str) -> list[str]:
    heading_pattern = re.compile(r"^#{2,3}\s+.+$", re.MULTILINE)
    headings = list(heading_pattern.finditer(body))

    if len(headings) >= 2:
        chunks = []
        for i, match in enumerate(headings):
            start = match.start()
            end = headings[i + 1].start() if i + 1 < len(headings) else len(body)
            chunk = body[start:end].strip()
            if not chunk:
                continue
            first_line = chunk.splitlines()[0]
            if _normalize(chunk) == _normalize(first_line):
                # Heading with no body content (e.g. the source repeats a heading
                # on consecutive lines, which our own heading regex also matches
                # as a second boundary) -- nothing worth embedding here, skip it.
                continue
            chunks.extend(_split_large_chunk(chunk))
        return chunks

    bullet_lines = [l.strip() for l in body.splitlines() if l.strip().startswith("- ")]
    if len(bullet_lines) >= 2:
        return bullet_lines

    # Fallback: treat the whole body as one chunk (short files, preambles, etc.)
    stripped = body.strip()
    return [stripped] if stripped else []
