"""Terminal interface for indexing a document and asking questions."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from task2_rag_assistant.rag import index_document, answer_question


def main():
    print("Document Q&A using retrieval-augmented generation")
    path = input("PDF/TXT file path: ").strip().strip('"')
    try:
        count = index_document(path)
        print(f"Indexed {count} text chunks.")
        print("Ask a question. Type exit to stop.")
        while True:
            question = input("\nQuestion: ").strip()
            if question.lower() in {"exit", "quit"}:
                break
            if not question:
                continue
            answer, sources = answer_question(question)
            print("\nAnswer:\n", answer)
            print("\nRetrieved passages:")
            for source in sources:
                print(f"- {source['source']} (chunk {source['chunk']})")
    except Exception as exc:
        print(f"RAG error: {exc}")


if __name__ == "__main__":
    main()
