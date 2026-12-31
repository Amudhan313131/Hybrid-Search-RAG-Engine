"""Write small PDFs for tests, with every piece of text at an exact position."""

from pathlib import Path

Text = tuple[float, float, str]  # x, y from the bottom of the page, text


def write_pdf(path: Path, pages: list[list[Text]], size: int = 10) -> Path:
    objects = ["<< /Type /Catalog /Pages 2 0 R >>"]
    page_ids = [4 + 2 * i for i in range(len(pages))]
    kids = " ".join(f"{i} 0 R" for i in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for page_id, texts in zip(page_ids, pages, strict=True):
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F 3 0 R >> >> /Contents {page_id + 1} 0 R >>"
        )
        drawn = "\n".join(f"BT /F {size} Tf {x} {y} Td ({_escape(t)}) Tj ET" for x, y, t in texts)
        objects.append(f"<< /Length {len(drawn)} >>\nstream\n{drawn}\nendstream")

    data = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    table = "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    start = len(data)
    data += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}".encode()
    data += f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\n".encode()
    data += f"startxref\n{start}\n%%EOF\n".encode()
    path.write_bytes(data)
    return path


def lines(*texts: str, top: float = 700, spacing: float = 12) -> list[Text]:
    return [(50, top - i * spacing, text) for i, text in enumerate(texts)]


def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
