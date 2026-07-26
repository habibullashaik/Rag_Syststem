"""
Loads uploaded files (txt, pdf, md) into LangChain Document objects.
"""
import os
import tempfile
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from fastapi import UploadFile


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def _load_single_file(path: str, original_name: str) -> List[Document]:
    ext = os.path.splitext(original_name)[1].lower()

    if ext == ".pdf":
        loader = PyPDFLoader(path)
    elif ext in (".txt", ".md"):
        loader = TextLoader(path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {SUPPORTED_EXTENSIONS}")

    docs = loader.load()
    for doc in docs:
        doc.metadata["source"] = original_name
    return docs


async def load_uploaded_files(files: List[UploadFile]) -> List[Document]:
    all_docs: List[Document] = []

    for file in files:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}' for '{file.filename}'. "
                f"Supported types: {sorted(SUPPORTED_EXTENSIONS)}"
            )

        contents = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        try:
            docs = _load_single_file(tmp_path, file.filename)
            all_docs.extend(docs)
        finally:
            os.unlink(tmp_path)

    return all_docs


def load_text_snippets(snippets: dict) -> List[Document]:
    """For programmatic ingestion of raw text, e.g. {"name.txt": "content..."}"""
    return [
        Document(page_content=content, metadata={"source": name})
        for name, content in snippets.items()
    ]
