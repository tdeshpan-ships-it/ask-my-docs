from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class LoadedDocument:
    source: str
    title: str
    text: str
    page_offsets: list[int] = field(default_factory=list)


def _load_text(path: Path) -> LoadedDocument:
    text = path.read_text(encoding="utf-8")
    return LoadedDocument(source=str(path), title=path.stem.replace("_", " ").title(), text=text)


def _load_pdf(path: Path) -> LoadedDocument:
    try:
        import pypdf
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            f"PDF support needs the 'loaders' extra: pip install 'ask-my-docs[loaders]' ({path})"
        ) from exc
    pages, offsets = [], [0]
    with pypdf.PdfReader(path) as pdf:
        for page in pdf.pages:
            t = page.extract_text() or ""
            pages.append(t)
            offsets.append(offsets[-1] + len(t))
    return LoadedDocument(
        source=str(path),
        title=path.stem.replace("_", " ").title(),
        text="\n".join(pages),
        page_offsets=offsets,
    )


def _load_docx(path: Path) -> LoadedDocument:
    try:
        import docx
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            f"DOCX support needs the 'loaders' extra: pip install 'ask-my-docs[loaders]' ({path})"
        ) from exc
    doc = docx.Document(path)
    text = "\n".join(p.text for p in doc.paragraphs)
    return LoadedDocument(source=str(path), title=path.stem.replace("_", " ").title(), text=text)


def _load_html(path: Path) -> LoadedDocument:
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            f"HTML support needs the 'loaders' extra: pip install 'ask-my-docs[loaders]' ({path})"
        ) from exc
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    return LoadedDocument(
        source=str(path),
        title=path.stem.replace("_", " ").title(),
        text=soup.get_text(separator="\n"),
    )


_LOADERS = {
    ".md": _load_text,
    ".txt": _load_text,
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".html": _load_html,
    ".htm": _load_html,
}


def load_document(path: Path) -> LoadedDocument:
    loader = _LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return loader(path)


def load_directory(directory: Path) -> list[LoadedDocument]:
    docs = []
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() in _LOADERS:
            docs.append(load_document(path))
    return docs
