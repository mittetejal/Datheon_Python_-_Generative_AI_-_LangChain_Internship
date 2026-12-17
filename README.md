# Document and Language Model Projects

A small Python portfolio containing four practical exercises with Google Gemini. Each task has its own entry point so it can be run and tested independently. The code is kept readable, configuration stays outside source files, and local tests cover deterministic behavior.

## Included tasks

1. **Structured prompt pipeline and JSON extraction** — accepts resume or invoice text, asks Gemini for structured fields, parses the JSON response, and validates it with Pydantic models. Missing information is left empty rather than invented.
2. **Document Q&A with retrieval-augmented generation** — reads PDF/TXT/MD files, splits text into overlapping passages, embeds passages with Gemini, stores vectors in ChromaDB, and retrieves relevant excerpts before generating an answer.
3. **Multi-tool assistant** — Gemini can choose between public web search, a restricted arithmetic calculator, and a file reader limited to `sample_files/`.
4. **Streamlit chat application** — provides document upload, indexing, a chat interface, progressive token streaming, conversation history, and expandable source excerpts.

## Setup

Python 3.11 or 3.12 is recommended.

Windows PowerShell:
```powershell
py -3.11 -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

macOS/Linux:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Add your Google AI Studio key to `.env`. Never commit that file. `.gitignore` excludes it.

```env
GOOGLE_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

## Run the tasks

Run commands from the repository root.

- Task 1: `python task1_json_extractor/app.py` — choose resume or invoice, paste text, and enter `END` on its own line.
- Task 2: `python task2_rag_assistant/app.py` — provide a PDF/TXT path, then ask questions; type `exit` to stop.
- Task 3: `python task3_ai_agent/agent.py` — try web search, arithmetic, and reading `sample_files/example_notes.txt`.
- Task 4: `streamlit run task4_streamlit_chatbot/app.py` — upload PDF/TXT documents, index them, and ask questions in the chat.

## Tests

```bash
python -m unittest discover -s tests -v
python -m compileall -q task1_json_extractor task2_rag_assistant task3_ai_agent task4_streamlit_chatbot tests
```

Local tests cover arithmetic restrictions, the sample file reader, directory traversal protection, and absolute-path rejection. They do not call Gemini.

## Design notes

- API credentials are read from environment variables and are never hard-coded.
- Task 1 validates model output before displaying it. Check important fields against the original document.
- Task 2 returns source passages so answers can be checked. If retrieved excerpts do not contain an answer, the prompt instructs the model to say so.
- Task 3 uses an AST-based arithmetic evaluator rather than Python `eval`, and limits file access to the included sample folder.
- Task 4 uses Streamlit session state for chat history and `st.write_stream` for progressive output.
- Uploaded documents and prompts are sent to Google's API for embedding or generation. Do not use confidential material unless you have permission.

## Originality and attribution

This is an independently assembled learning implementation using documented third-party libraries and APIs. Those dependencies retain their own licenses and attribution. Do not present library code or model output as your own. Add your own test documents, screenshots, observations, and explanations of design decisions before submitting. No tool can guarantee a zero-plagiarism result; cite sources you consulted and follow the internship provider's rules on AI assistance.

## Before submission

- [ ] Run each task with a valid Gemini API key.
- [ ] Check Task 1 fields against source documents.
- [ ] Test Task 2 with an answerable and an unanswerable question.
- [ ] Test all three Task 3 tools and its file-access restriction.
- [ ] Verify Task 4 streaming, multi-turn history, and source display.
- [ ] Add screenshots and a short demo if required.
- [ ] Confirm the submission rules allow AI-assisted work and disclose assistance if required.
