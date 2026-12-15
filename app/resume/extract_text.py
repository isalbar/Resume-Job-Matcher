"""Extract plain text from .pdf and .txt resume files."""

from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

MAX_RESUME_CHARS = 20_000
SUPPORTED_EXTENSIONS = frozenset({".pdf", ".txt"})


def extract_text_from_bytes(data: bytes, filename: str) -> str:
    """Extract plain text from PDF or TXT bytes, capped at 20,000 characters."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix or 'none'}'. Only .pdf and .txt are supported."
        )

    if suffix == ".txt":
        text = data.decode("utf-8", errors="replace")
    else:
        reader = PdfReader(BytesIO(data))
        pages = [(page.extract_text() or "") for page in reader.pages]
        text = "\n".join(pages)

    return text.strip()[:MAX_RESUME_CHARS]


def extract_text(path: str | Path) -> str:
    """Read a .pdf or .txt file from disk and return extracted text (max 20,000 chars)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Resume file not found: {file_path}")
    return extract_text_from_bytes(file_path.read_bytes(), file_path.name)
