"""Evaluate the same PDF corpus under each supported chunker."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import json
import re
from textwrap import wrap

from qdrant_client import QdrantClient
from reportlab.pdfgen import canvas

from backend.answers import answer
from backend.app import read_pdf
from backend.retrieval import Index, STRATEGIES

ROOT = Path(__file__).parent


def fixture_pdf(pages):
    output = BytesIO()
    pdf = canvas.Canvas(output, invariant=True)
    for page in pages:
        text = pdf.beginText(50, 775)
        for paragraph in page.split("\n\n"):
            for line in wrap(paragraph, width=95):
                text.textLine(line)
            text.textLine("")
        pdf.drawText(text)
        pdf.showPage()
    pdf.save()
    return output.getvalue()


def normalize(text):
    return " ".join(text.casefold().split())


def contains(text, snippet):
    return re.search(r"(?<!\w)" + re.escape(normalize(snippet)) + r"(?!\w)", normalize(text)) is not None


def measure(index, strategy, questions):
    scores = CounterScores()
    for case in questions:
        question = case["question"]
        retrieved = index.retrieve(strategy, question, k=3)
        result = answer(question, retrieved)
        if case["gold"] is None:
            scores.unanswerable += 1
            scores.abstained += result["abstained"]
        else:
            scores.answerable += 1
            scores.hits += any(
                passage.filename == case["document"] and passage.page == case["page"]
                and contains(passage.text, case["evidence"]) for passage in retrieved
            )
            scores.correct += contains(result["answer"], case["gold"])
        citations = {source["id"]: source for source in result["citations"]}
        for claim in result["claims"]:
            scores.claims += 1
            scores.supported += contains(citations[claim["citation"]]["text"], claim["text"])
    return scores


class CounterScores:
    def __init__(self):
        self.answerable = self.unanswerable = self.hits = self.correct = 0
        self.claims = self.supported = self.abstained = 0

    def row(self, strategy):
        def rate(numerator, denominator):
            return f"{numerator/denominator:.1%} ({numerator}/{denominator})" if denominator else "—"
        return ("| " + " | ".join([strategy, rate(self.hits, self.answerable),
                rate(self.supported, self.claims), rate(self.correct, self.answerable),
                rate(self.abstained, self.unanswerable)]) + " |")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, help="Also save generated fixture PDFs here")
    args = parser.parse_args()
    corpus = json.loads((ROOT / "corpus.json").read_text())
    questions = json.loads((ROOT / "questions.json").read_text())
    if args.pdf_dir:
        args.pdf_dir.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(":memory:")
    try:
        index = Index(client)
        for name, content in corpus.items():
            raw = fixture_pdf(content)
            if args.pdf_dir:
                (args.pdf_dir / name).write_bytes(raw)
            pages = read_pdf(raw)
            for strategy in STRATEGIES:
                index.add(strategy, name, pages, strategy)
        print("| Strategy | Retrieval hit@3 | Answer faithfulness | Gold-answer accuracy | Unanswerable abstention |")
        print("| --- | ---: | ---: | ---: | ---: |")
        for strategy in STRATEGIES:
            print(measure(index, strategy, questions).row(strategy))
    finally:
        client.close()


if __name__ == "__main__":
    main()
