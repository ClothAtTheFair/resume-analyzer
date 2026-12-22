import io
import pymupdf
from pathlib import Path
from docx import Document

def extract_text(file_bytes: bytes, filename: str) -> str:
    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        with pymupdf.open(stream=file_bytes, filetype="pdf") as document:
            return "\n".join(page.get_text(sort=True) for page in document)

    if extension == ".docx":
        document = Document(io.BytesIO(file_bytes))

        paragraphs = [ p.textte for p in document.paragraphs ]

        for table in document.tables:
            for row in table.rows:
                paragraphs.extend(cell.text for cell in row.cells)

        return "\n".join(paragraphs)

    if extension == ".txt":
        return file_bytes.decode("utf-8", errors="replace")

    raise ValueError("Unsupported file format.")
