
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from docx import Document
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".html", ".htm"}


def extract_pdf(file_path: Path) -> list[dict[str, Any]]:
    reader = PdfReader(str(file_path))
    content_blocks = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()

        if text:
            content_blocks.append({
                "content_type": "page",
                "page_number": page_number,
                "text": text
            })

    return content_blocks


def extract_docx(file_path: Path) -> list[dict[str, Any]]:
    document = Document(str(file_path))
    content_blocks = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if text:
            content_blocks.append({
                "content_type": "paragraph",
                "text": text
            })

    for table_number, table in enumerate(document.tables, start=1):
        rows = []

        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]

            if any(cells):
                rows.append(cells)

        if rows:
            content_blocks.append({
                "content_type": "table",
                "table_number": table_number,
                "rows": rows
            })

    return content_blocks


def extract_txt(file_path: Path) -> list[dict[str, Any]]:
    text = file_path.read_text(
        encoding="utf-8",
        errors="replace"
    ).strip()

    if not text:
        return []

    return [{
        "content_type": "text",
        "text": text
    }]


def extract_html(file_path: Path) -> list[dict[str, Any]]:
    with open(file_path, "r", encoding="utf-8", errors="replace") as file:
        soup = BeautifulSoup(file.read(), "html.parser")

    # Preserve original table identifiers
    table_numbers = {
        id(table): index
        for index, table in enumerate(
            soup.find_all("table"),
            start=1
        )
    }

    # Remove non-content elements
    for element in soup(["script", "style", "noscript", "nav", "footer"]):
        element.decompose()

    content_blocks = []

    content_tags = [
        "h1", "h2", "h3", "h4", "h5", "h6",
        "p", "li", "table", "span"
    ]

    for element in soup.find_all(content_tags):

        if element.name == "span":

            if element.find_parent(
                ["table", "p", "li", "h1", "h2", "h3",
                 "h4", "h5", "h6", "span"]
            ):
                continue

            text = element.get_text(" ", strip=True)

            if text:
                content_blocks.append({
                    "content_type": "standalone_span",
                    "text": text
                })

        elif element.name in ["h1", "h2", "h3", "h4", "h5", "h6"]:

            if element.find_parent("table"):
                continue

            text = element.get_text(" ", strip=True)

            if text:
                content_blocks.append({
                    "content_type": "heading",
                    "heading_level": element.name,
                    "text": text
                })

        elif element.name == "p":

            if element.find_parent("table"):
                continue

            text = element.get_text(" ", strip=True)

            if text:
                content_blocks.append({
                    "content_type": "paragraph",
                    "text": text
                })

        elif element.name == "li":

            if element.find_parent("table"):
                continue

            text = element.get_text(" ", strip=True)

            if text:
                content_blocks.append({
                    "content_type": "list_item",
                    "text": text
                })

        elif element.name == "table":

            meaningful_rows = []

            for table_row in element.find_all("tr"):

                cells = [
                    cell.get_text(" ", strip=True)
                    for cell in table_row.find_all(["th", "td"])
                ]

                if any(cells):
                    meaningful_rows.append(cells)

            if meaningful_rows:
                content_blocks.append({
                    "content_type": "table",
                    "table_number": table_numbers[id(element)],
                    "rows": meaningful_rows
                })

    return content_blocks


def extract_document(file_path: str | Path) -> dict[str, Any]:
    file_path = Path(file_path)

    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(
            f"Document not found: {file_path}"
        )

    extension = file_path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported document format: {extension}"
        )

    extractors = {
        ".pdf": extract_pdf,
        ".docx": extract_docx,
        ".txt": extract_txt,
        ".html": extract_html,
        ".htm": extract_html
    }

    content_blocks = extractors[extension](file_path)

    if not content_blocks:
        raise ValueError(
            f"No extractable text found in: {file_path.name}"
        )

    return {
        "document_name": file_path.name,
        "file_extension": extension,
        "file_size_bytes": file_path.stat().st_size,
        "content_blocks": content_blocks,
        "total_content_blocks": len(content_blocks)
    }
