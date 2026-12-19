# Folio

Folio indexes PDF text and answers questions with page citations. FastAPI serves the React interface and retrieval API. Qdrant stores embedded passages and their source metadata.

## Run locally

Use Python 3.12 and Node.js 24.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
python -m uvicorn backend.app:app --host 127.0.0.1 --port 3600
```

Open http://127.0.0.1:3600. Select a text PDF and a chunking strategy, upload it, and ask about all indexed documents or one selected document. A citation displays the original filename, one-based PDF page, and retrieved passage. The app accepts PDFs up to 12 MiB and 120 pages. Scanned pages need OCR before upload.

An embedded Qdrant database persists to `data/qdrant`. Set QDRANT_PATH for a different local path or QDRANT_URL to connect to a running Qdrant server. Use one API worker with embedded storage. Local browser storage keeps the list of uploaded documents and the generated workspace ID. The workspace ID isolates queries as a bearer capability. The demo has no account or document deletion interface.

## How answers are produced

```mermaid
flowchart LR
  React -->|Upload PDF| API[FastAPI]
  API -->|pypdf text by page| Split[Chunking]
  Split --> Embed[Local embeddings]
  Embed --> DB[(Qdrant)]
  React -->|Question| API
  API -->|Top 12 cosine candidates| DB
  DB --> Rank[Query coverage reranker]
  Rank -->|Top 3 passages| Answer[Cited answer]
  Answer --> React
```

All strategies preserve page boundaries. **Fixed** uses 45-word windows. **Overlap** uses 45-word windows with a 30-word stride. **Paragraph** follows paragraph breaks inferred from PDF layout and splits long paragraphs into 90-word windows with a 70-word stride.

The deterministic local embedding hashes word and adjacent-word features into a normalized 1,024-dimensional vector. Qdrant ranks by cosine similarity. The reranker combines exact query-term coverage, matching-term density, and vector similarity. The default answerer selects a source sentence and abstains when overlap is too low. This runs without model downloads or API keys. Lexical embeddings can miss paraphrases or pick a nearby but incorrect sentence.

To enable generated prose, set CHAT_MODEL and provide CHAT_API_KEY and CHAT_BASE_URL for your OpenAI-compatible chat endpoint. CHAT_BASE_URL defaults to `https://api.openai.com/v1`. The question and retrieved passages are sent to that endpoint. The server validates that every returned claim identifies an available source, but the model can still misinterpret the evidence. The measured benchmark below uses the reproducible local extractive mode.

## Evaluation results

The evaluation creates three synthetic PDFs with nine pages, processes them through the upload pipeline, and searches an in-memory Qdrant index. The dataset includes 12 answerable questions with gold answers and exact evidence spans, plus two unanswerable questions. Candidate count, embeddings, reranker, and answerer are held constant.

| Strategy | Retrieval hit@3 | Answer faithfulness | Gold-answer accuracy | Unanswerable abstention |
| --- | ---: | ---: | ---: | ---: |
| fixed | 33.3% (4/12) | 100.0% (10/10) | 41.7% (5/12) | 100.0% (2/2) |
| overlap | 100.0% (12/12) | 100.0% (12/12) | 91.7% (11/12) | 100.0% (2/2) |
| paragraph | 100.0% (12/12) | 100.0% (12/12) | 91.7% (11/12) | 100.0% (2/2) |

- **Retrieval hit@3** counts answerable questions with the complete gold evidence span on the correct document and page among the three reranked passages.
- **Answer faithfulness** is the fraction of emitted claims that appear verbatim in their cited passage after whitespace and case normalization. Abstentions emit no claims. This tests citation grounding for the extractive mode.
- **Gold-answer accuracy** counts answerable questions whose answer includes the normalized gold answer. It catches questions answered with the wrong source sentence even when that sentence is quoted faithfully.
- **Unanswerable abstention** reports how often the two unsupported questions receive no answer.

The corpus is small and synthetic. The scores characterize these fixtures. To reproduce the table or export sample PDFs for the UI, run the following.

```sh
pip install -r requirements-eval.txt
python -m unittest discover -s tests -v
python -m evals.run --pdf-dir /tmp/folio-fixtures
```

CI builds React, runs API and storage tests, and compares the generated metrics against the table above.
