
from pathlib import Path
from src.ingestion import extract_document

PROJECT_ROOT = Path(__file__).resolve().parent

sample_documents = [
    PROJECT_ROOT / "data/raw/corporate_hr/Employee Handbook.html",
    PROJECT_ROOT / "data/raw/financial_business/aapl-20250927.html",
    PROJECT_ROOT / "data/raw/technical/postgresql-18-A4.pdf"
]

for file_path in sample_documents:

    result = extract_document(file_path)

    print("=" * 70)
    print("DOCUMENT:", result["document_name"])
    print("FORMAT:", result["file_extension"])
    print("CONTENT BLOCKS:", result["total_content_blocks"])
    print("FILE SIZE (MB):", round(result["file_size_bytes"] / (1024 ** 2), 2))
    print("FIRST BLOCK:", result["content_blocks"][0]["content_type"])
    print("TEXT PREVIEW:", result["content_blocks"][0].get("text", "")[:200])
