"""PDF ingestion, boilerplate normalization, and section-aware chunking."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

_CORPUS_HEADER_RE = re.compile(
    r"^AeroVantage X9 Industrial Hexacopter Technical Maintenance Manual\s*-\s*Official Reference Corpus\s*$",
    re.IGNORECASE,
)
_DOC_PAGE_RE = re.compile(r"^Document Page \d+ of \d+\s*$", re.IGNORECASE)
_FOOTER_RE = re.compile(
    r"^Page \d+ of \d+\s*\|\s*Confidential Assessment Corpus\s*-\s*Do Not Distribute\s*$",
    re.IGNORECASE,
)
_RULE_LINE_RE = re.compile(r"^={5,}\s*$")
_CHAPTER_MODULE_RE = re.compile(
    r"^(CHAPTER\s+\d+)\s*\|\s*(MODULE\s+\d+\.\d+:\s*.+?)$",
    re.IGNORECASE,
)
_SECTION_BOUNDARY_RE = re.compile(
    r"(?=(?:^|\n)(?:SECTION\s+\d+(?:\.\d+)*\s*:|\d+\.\s+[A-Z]))"
)
_COMPLIANCE_SPLIT_RE = re.compile(
    r"(?=(?:^|\n)\s*Operational Compliance Note\s*\()"
)
_BOILERPLATE_MARKERS = (
    "establishes the baseline operational procedures, governance standards",
    "conduct periodic reviews of system state, documentation completeness",
    "no external assumptions or unverified parameters may be substituted",
)


@dataclass(frozen=True)
class PageMetadata:
    """Structural metadata extracted from a single manual page."""

    page_number: int
    chapter: str
    module: str
    section: str
    is_boilerplate_page: bool


def compute_file_sha256(pdf_path: Path) -> str:
    """Return the SHA-256 hex digest of the PDF file for index freshness checks."""
    digest = hashlib.sha256()
    with pdf_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _clean_page_lines(raw_text: str) -> tuple[str, str, str]:
    """Strip repetitive corpus headers/footers and extract chapter/module metadata."""
    lines = [line.rstrip() for line in raw_text.replace("\r\n", "\n").split("\n")]
    chapter = ""
    module_lines: list[str] = []
    body_lines: list[str] = []
    collecting_module = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if collecting_module:
                collecting_module = False
            body_lines.append("")
            continue

        if (
            _CORPUS_HEADER_RE.match(stripped)
            or _DOC_PAGE_RE.match(stripped)
            or _FOOTER_RE.match(stripped)
        ):
            continue

        if _RULE_LINE_RE.match(stripped):
            collecting_module = False
            continue

        cm_match = _CHAPTER_MODULE_RE.match(stripped)
        if cm_match:
            chapter = cm_match.group(1).strip()
            module_lines = [cm_match.group(2).strip()]
            collecting_module = True
            continue

        if collecting_module:
            module_lines.append(stripped)
            continue

        body_lines.append(stripped)

    module = " ".join(module_lines).strip()
    cleaned_body = re.sub(r"\n{3,}", "\n\n", "\n".join(body_lines)).strip()
    return chapter, module, cleaned_body


def _split_into_sections(body_text: str) -> list[str]:
    """Split cleaned page body on numbered sections and compliance notes."""
    if not body_text:
        return []

    first_pass = [part.strip() for part in _SECTION_BOUNDARY_RE.split(body_text) if part.strip()]
    sections: list[str] = []
    for part in first_pass:
        subparts = [sub.strip() for sub in _COMPLIANCE_SPLIT_RE.split(part) if sub.strip()]
        sections.extend(subparts)
    return sections


def _extract_section_title(text: str) -> str:
    """Extract a concise section heading if present in the chunk."""
    first_line = text.splitlines()[0].strip() if text else ""
    if re.match(r"^(?:SECTION\s+\d+(?:\.\d+)*\s*:|\d+\.\s+|Operational Compliance Note)", first_line):
        return first_line[:160]
    return ""


def _is_boilerplate_text(text: str) -> bool:
    """Detect whether a page/chunk consists exclusively of generic module boilerplate."""
    lowered = text.lower()
    return any(marker in lowered for marker in _BOILERPLATE_MARKERS)


def load_and_chunk_pdf(
    pdf_path: str | Path,
    chunk_size: int = 750,
    chunk_overlap: int = 100,
) -> list[Document]:
    """Load the PDF manual page-by-page and produce metadata-rich LangChain Documents.

    Repetitive running headers/footers are stripped, and technical sections are split
    into self-contained chunks so specific specifications are not diluted by repetitive
    module titles or boilerplate paragraphs.
    """
    resolved_path = Path(pdf_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Manual PDF not found at: {resolved_path}")

    reader = PdfReader(str(resolved_path))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents: list[Document] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        chapter, module, cleaned_body = _clean_page_lines(raw_text)
        if not cleaned_body:
            continue

        section_blocks = _split_into_sections(cleaned_body)
        if not section_blocks:
            section_blocks = [cleaned_body]

        page_is_boilerplate = _is_boilerplate_text(cleaned_body)
        chunk_counter = 0

        for block in section_blocks:
            block_section = _extract_section_title(block)
            sub_chunks = (
                [block]
                if len(block) <= chunk_size
                else splitter.split_text(block)
            )
            for sub in sub_chunks:
                text = sub.strip()
                if not text:
                    continue
                chunk_counter += 1
                chunk_id = f"page_{page_idx:02d}_chunk_{chunk_counter:02d}"
                is_compliance_note = text.startswith("Operational Compliance Note")

                # Prefix lightweight page/section context only when not redundant,
                # keeping boilerplate module titles out of unrelated technical sections.
                contextual_header = f"[Page {page_idx}"
                if block_section and not text.startswith(block_section):
                    contextual_header += f" | {block_section}"
                elif not block_section and module:
                    contextual_header += f" | {module}"
                contextual_header += "]"

                enriched_content = f"{contextual_header}\n{text}"
                documents.append(
                    Document(
                        page_content=enriched_content,
                        metadata={
                            "chunk_id": chunk_id,
                            "page": page_idx,
                            "chapter": chapter,
                            "module": module,
                            "section": block_section,
                            "source": resolved_path.name,
                            "is_boilerplate": page_is_boilerplate or is_compliance_note,
                        },
                    )
                )

    return documents
