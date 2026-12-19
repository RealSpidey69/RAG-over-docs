from contextlib import asynccontextmanager
from io import BytesIO
import os
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
import httpx
from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from qdrant_client import QdrantClient

from .answers import ChatGenerator, answer, extractive
from .retrieval import Index


MAX_PDF = 12 * 1024 * 1024
Strategy = Literal["fixed", "overlap", "paragraph"]
Workspace = Annotated[UUID, Header(alias="X-Workspace")]


def read_pdf(data):
    if not data.startswith(b"%PDF-"):
        raise ValueError("Choose a valid PDF file")
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are unsupported")
    if not 1 <= len(reader.pages) <= 120:
        raise ValueError("PDFs must have 1 to 120 pages")
    pages = []
    total = 0
    for page in reader.pages:
        text = page.extract_text(extraction_mode="layout") or ""
        total += len(text)
        if total > 750_000:
            raise ValueError("Extracted document text is too large")
        pages.append(text)
    return pages


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    document_id: UUID | None = None


def create_app(index=None):
    @asynccontextmanager
    async def lifespan(app):
        if index:
            app.state.index = index
            yield
        else:
            url = os.getenv("QDRANT_URL")
            client = QdrantClient(url=url) if url else QdrantClient(path=os.getenv("QDRANT_PATH", "data/qdrant"))
            try:
                app.state.index = Index(client)
                yield
            finally:
                client.close()

    generator = extractive
    if model := os.getenv("CHAT_MODEL"):
        generator = ChatGenerator(os.getenv("CHAT_BASE_URL", "https://api.openai.com/v1"),
                                  model, os.getenv("CHAT_API_KEY"))
    app = FastAPI(title="Folio PDF Search", lifespan=lifespan)

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.post("/api/documents", status_code=201)
    def upload(workspace: Workspace, file: Annotated[UploadFile, File()],
               strategy: Annotated[Strategy, Form()] = "paragraph"):
        data = file.file.read(MAX_PDF + 1)
        if len(data) > MAX_PDF:
            raise HTTPException(413, "PDF exceeds 12 MiB")
        try:
            pages = read_pdf(data)
            name = Path(file.filename or "document.pdf").name[:160]
            return app.state.index.add(str(workspace), name, pages, strategy)
        except (PdfReadError, ValueError, RecursionError) as error:
            raise HTTPException(400, str(error)) from error

    @app.post("/api/ask")
    def ask(workspace: Workspace, data: Question):
        question = data.question.strip()
        if len(question) < 2:
            raise HTTPException(422, "Enter a question")
        passages = app.state.index.retrieve(str(workspace), question, document_id=str(data.document_id) if data.document_id else None)
        try:
            return answer(question, passages, generator)
        except (httpx.HTTPError, KeyError, ValueError, TypeError, IndexError) as error:
            raise HTTPException(502, "The configured answer model could not provide a cited response") from error

    dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app()
