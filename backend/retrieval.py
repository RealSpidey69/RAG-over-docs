from collections import Counter
from dataclasses import dataclass
from hashlib import blake2b
from math import sqrt
import re
from uuid import uuid4

from qdrant_client import QdrantClient, models


DIMENSIONS = 1024
STRATEGIES = ("fixed", "overlap", "paragraph")
STOP = set("a an and are as at be by can did do does for from had how i in is it of on or the to was were what when where which who why will with would".split())


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold())


def terms(text):
    return [word for word in tokens(text) if word not in STOP]


def embed(text):
    """A deterministic local embedding of word and adjacent-word features."""
    words = terms(text)
    features = Counter(words)
    features.update(left + ":" + right for left, right in zip(words, words[1:]))
    vector = [0.0] * DIMENSIONS
    for feature, count in features.items():
        key = int.from_bytes(blake2b(feature.encode(), digest_size=8).digest(), "little")
        weight = sqrt(count) * (0.4 if ":" in feature else 1)
        vector[key % DIMENSIONS] += weight if key >> 63 else -weight
    magnitude = sqrt(sum(number * number for number in vector))
    return [number / magnitude for number in vector] if magnitude else vector


def window(words, size, step):
    for start in range(0, len(words), step):
        yield " ".join(words[start:start + size])
        if start + size >= len(words):
            break


def chunks(text, strategy):
    if strategy == "fixed":
        yield from window(text.split(), 45, 45)
    elif strategy == "overlap":
        yield from window(text.split(), 45, 30)
    elif strategy == "paragraph":
        for paragraph in re.split(r"\n\s*\n", text.strip()):
            yield from window(paragraph.split(), 90, 70)
    else:
        raise ValueError("Unknown chunking strategy")


@dataclass(frozen=True)
class Passage:
    document_id: str
    filename: str
    page: int
    text: str


def coverage(question, passage):
    query = set(terms(question))
    words = set(terms(passage))
    if not query:
        return 0.0
    matched = query & words
    overlap = len(matched) / len(query)
    density = len(matched) / max(1, len(words))
    return overlap * (0.85 + 0.15 * density)


def sentences(text):
    # Skip boundary fragments from fixed windows when a complete sentence exists.
    parts = re.split(r"(?<=[.!?])\s+", text)
    complete = [part for part in parts if part and part[0].isupper() and part[-1] in ".!?"]
    return complete or [text]


class Index:
    def __init__(self, client: QdrantClient, collection="passages_v1"):
        self.client = client
        self.collection = collection
        if not client.collection_exists(collection):
            client.create_collection(collection, vectors_config=models.VectorParams(
                size=DIMENSIONS, distance=models.Distance.COSINE,
            ))

    @staticmethod
    def scope(workspace):
        return models.FieldCondition(key="workspace", match=models.MatchValue(value=workspace))

    def add(self, workspace, filename, pages, strategy):
        document_id = str(uuid4())
        points = []
        for page, text in enumerate(pages, 1):
            for chunk in chunks(text, strategy):
                points.append(models.PointStruct(id=str(uuid4()), vector=embed(chunk), payload={
                    "workspace": workspace, "document_id": document_id,
                    "filename": filename, "page": page, "text": chunk, "strategy": strategy,
                }))
                if len(points) > 2500:
                    raise ValueError("PDF produces more than 2500 chunks")
        if not points:
            raise ValueError("No searchable text found. Scanned PDFs require OCR first.")
        self.client.upsert(self.collection, points=points, wait=True)
        return {"id": document_id, "filename": filename, "pages": len(pages),
                "chunks": len(points), "strategy": strategy}

    def retrieve(self, workspace, question, k=3, document_id=None):
        vector = embed(question)
        if not any(vector):
            return []
        conditions = [self.scope(workspace)]
        if document_id:
            conditions.append(models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)))
        hits = self.client.query_points(
            self.collection, query=vector, limit=max(12, k),
            query_filter=models.Filter(must=conditions), with_payload=True,
        ).points
        ranked = []
        for hit in hits:
            payload = hit.payload
            score = coverage(question, payload["text"])
            if score:
                passage = Passage(**{field: payload[field] for field in Passage.__dataclass_fields__})
                ranked.append((0.8 * score + 0.2 * hit.score, passage))
        ranked.sort(key=lambda pair: (-pair[0], pair[1].filename, pair[1].page, pair[1].text))
        return [passage for _, passage in ranked[:k]]
