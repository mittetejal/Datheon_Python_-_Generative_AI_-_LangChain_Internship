"""Extract resume or invoice fields with Gemini and validate the JSON."""
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field, ValidationError

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


class ResumeData(BaseModel):
    full_name: str | None = None
    email: str | None = None
    phone: str | None = None
    skills: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    experience: list[str] = Field(default_factory=list)


class InvoiceData(BaseModel):
    invoice_number: str | None = None
    invoice_date: str | None = None
    seller: str | None = None
    buyer: str | None = None
    currency: str | None = None
    total_amount: float | None = None
    line_items: list[dict] = Field(default_factory=list)


def get_client():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is missing. Copy .env.example to .env and add your key.")
    return genai.Client(api_key=api_key)


def extract_data(document_text: str, document_type: str) -> dict:
    """Extract only stated facts and validate the returned structure."""
    schemas = {"resume": ResumeData, "invoice": InvoiceData}
    if document_type not in schemas:
        raise ValueError("document_type must be 'resume' or 'invoice'.")
    if not document_text.strip():
        raise ValueError("document_text cannot be empty.")

    schema = schemas[document_type]
    prompt = f"""
You are an information extraction assistant.
Extract only facts explicitly present in the supplied {document_type}.
Do not guess, infer, or invent details. Use null for missing scalar values and [] for missing lists.
Return only valid JSON matching this schema:
{json.dumps(schema.model_json_schema(), indent=2)}

DOCUMENT:
{document_text}
"""
    response = get_client().models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )
    raw = response.text or ""
    parsed = json.loads(raw)
    return schema.model_validate(parsed).model_dump()


def main():
    print("Resume / Invoice JSON Extractor")
    kind = input("Document type (resume/invoice): ").strip().lower()
    print("Paste the document text. Enter END on a separate line when finished:")
    lines = []
    while True:
        line = input()
        if line.strip() == "END":
            break
        lines.append(line)
    text = "\n".join(lines).strip()
    if not text:
        print("No document text was entered.")
        return
    try:
        result = extract_data(text, kind)
        print("\nValidated JSON:\n")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ValueError, RuntimeError, json.JSONDecodeError, ValidationError) as exc:
        print(f"Could not extract valid data: {exc}")
    except Exception as exc:
        print(f"Gemini/API error: {exc}")


if __name__ == "__main__":
    main()
