from __future__ import annotations

from pathlib import Path


class PDFParser:
    """
    Extract text from PDF files and save it to a processed directory.

    Reads PDFs from ``input_dir`` (default: ``data/raw/Vinfast``) and writes
    one ``.txt`` file per PDF into ``output_dir`` (default: ``data/processed``).
    Each output file mirrors the PDF's stem (e.g. ``VF3_spec.pdf`` becomes
    ``VF3_spec.txt``).
    """

    DEFAULT_INPUT_DIR = Path("data/raw/Vinfast")
    DEFAULT_OUTPUT_DIR = Path("data/processed")

    def __init__(
        self,
        input_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
    ) -> None:
        self.input_dir = Path(input_dir) if input_dir else self.DEFAULT_INPUT_DIR
        self.output_dir = Path(output_dir) if output_dir else self.DEFAULT_OUTPUT_DIR

    def extract_text(self, pdf_path: str | Path) -> str:
        """Extract all text from a single PDF file."""
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF not found: {path}")

        reader = self._load_reader()
        return reader(path)

    def parse_file(self, pdf_path: str | Path) -> Path:
        """Extract text from one PDF and write it to ``output_dir``."""
        path = Path(pdf_path)
        text = self.extract_text(path)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / f"{path.stem}.txt"
        output_path.write_text(text, encoding="utf-8")
        return output_path

    def parse_all(self) -> list[Path]:
        """Parse every PDF in ``input_dir`` and return the written text paths."""
        if not self.input_dir.is_dir():
            raise FileNotFoundError(f"Input directory not found: {self.input_dir}")

        written: list[Path] = []
        for pdf_path in sorted(self.input_dir.glob("*.pdf")):
            try:
                written.append(self.parse_file(pdf_path))
            except Exception as exc:
                print(f"[PDFParser] Failed to parse {pdf_path.name}: {exc}")
        return written

    @staticmethod
    def _load_reader():
        """Return a function that reads a PDF path and returns its text."""
        try:
            from pypdf import PdfReader

            def read_with_pypdf(path: Path) -> str:
                reader = PdfReader(str(path))
                pages = []
                for page in reader.pages:
                    try:
                        pages.append(page.extract_text() or "")
                    except Exception:
                        pages.append("")
                return "\n\n".join(pages).strip()

            return read_with_pypdf
        except ImportError:
            pass

        try:
            import pdfplumber

            def read_with_pdfplumber(path: Path) -> str:
                pages = []
                with pdfplumber.open(str(path)) as pdf:
                    for page in pdf.pages:
                        pages.append(page.extract_text() or "")
                return "\n\n".join(pages).strip()

            return read_with_pdfplumber
        except ImportError:
            pass

        raise ImportError(
            "No PDF backend available. Install one of: `pip install pypdf` or `pip install pdfplumber`."
        )


def main() -> int:
    parser = PDFParser()
    print(f"[PDFParser] Input dir : {parser.input_dir.resolve()}")
    print(f"[PDFParser] Output dir: {parser.output_dir.resolve()}")

    written = parser.parse_all()

    print(f"[PDFParser] Wrote {len(written)} text file(s):")
    for path in written:
        print(f"  - {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
