"""Streamlit interface for document-grounded chat with token streaming."""
from pathlib import Path
import sys
import tempfile

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from task2_rag_assistant.rag import index_document, stream_answer_question

st.set_page_config(page_title="Document Q&A", page_icon="📄", layout="wide")
st.title("Document Q&A Assistant")
st.write("Add PDF or text files, index them, and ask questions about their contents.")
st.caption("Answers use retrieved document passages. Check the excerpts before relying on a response.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

with st.sidebar:
    st.subheader("Your documents")
    uploads = st.file_uploader(
        "Choose PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    if st.button("Index documents", type="primary", disabled=not uploads):
        for uploaded in uploads:
            temporary_path = None
            try:
                suffix = Path(uploaded.name).suffix.lower()
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
                    temporary.write(uploaded.getvalue())
                    temporary_path = Path(temporary.name)
                chunk_count = index_document(str(temporary_path))
                st.session_state.indexed_files.append(uploaded.name)
                st.success(f"{uploaded.name}: indexed {chunk_count} chunks")
            except Exception as exc:
                st.error(f"Could not index {uploaded.name}: {exc}")
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

    if st.session_state.indexed_files:
        st.markdown("**Indexed during this session**")
        for filename in st.session_state.indexed_files:
            st.write(f"• {filename}")
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask something about the indexed documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Finding relevant passages..."):
                token_stream, sources = stream_answer_question(question)
            answer = st.write_stream(token_stream)
            if not answer:
                answer = "No response was returned. Try asking another way."
            if sources:
                with st.expander("Review the passages used"):
                    for source in sources:
                        st.markdown(f"**{source['source']} — chunk {source['chunk']}**")
                        st.write(source["text"])
        except Exception as exc:
            answer = f"I could not complete that request: {exc}"
            st.error(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
