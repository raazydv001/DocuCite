
import fitz
from docx import Document
from io import BytesIO


def extract_pdf(file_bytes, filename):
    """
    Extract text from each page of a PDF.
    Preserve the original page number.
    """

    extracted_data = []

    pdf_document = fitz.open(
        stream=file_bytes,
        filetype="pdf"
    )

    try:
        for page_number, page in enumerate(pdf_document, start=1):

            text = page.get_text("text").strip()

            if text:
                extracted_data.append({
                    "text": text,
                    "source": filename,
                    "page": page_number
                })

    finally:
        pdf_document.close()

    return extracted_data


def extract_txt(file_bytes, filename):
    """
    Extract text from a TXT file.
    """

    text = file_bytes.decode("utf-8-sig").strip()

    if not text:
        raise ValueError("The TXT file is empty.")

    return [{
        "text": text,
        "source": filename,
        "page": None
    }]


def extract_docx(file_bytes, filename):
    """
    Extract paragraphs and table content from a DOCX file.
    """

    document = Document(BytesIO(file_bytes))

    content = []

    # Extract paragraphs
    for paragraph in document.paragraphs:

        text = paragraph.text.strip()

        if text:
            content.append(text)

    # Extract tables
    for table in document.tables:

        for row in table.rows:

            row_text = [
                cell.text.strip()
                for cell in row.cells
            ]

            row_text = [text for text in row_text if text]

            if row_text:
                content.append(" | ".join(row_text))

    extracted_text = "\n".join(content).strip()

    if not extracted_text:
        raise ValueError("No readable text found in the DOCX file.")

    return [{
        "text": extracted_text,
        "source": filename,
        "page": None
    }]


def extract_document(uploaded_file):
    """
    Identify the uploaded file type and call
    the appropriate extraction function.
    """

    filename = uploaded_file.name

    extension = filename.rsplit(".", 1)[-1].lower()

    file_bytes = uploaded_file.getvalue()

    if not file_bytes:
        raise ValueError(f"{filename} is empty.")

    try:

        if extension == "pdf":

            extracted_data = extract_pdf(
                file_bytes,
                filename
            )

        elif extension == "txt":

            extracted_data = extract_txt(
                file_bytes,
                filename
            )

        elif extension == "docx":

            extracted_data = extract_docx(
                file_bytes,
                filename
            )

        else:

            raise ValueError(
                f"Unsupported file format: .{extension}"
            )

        if not extracted_data:
            raise ValueError(
                f"No readable text found in {filename}."
            )

        return extracted_data

    except (ValueError, UnicodeDecodeError):
        raise

    except Exception as e:
        raise RuntimeError(
            f"Failed to extract {filename}: {str(e)}"
        ) from e
