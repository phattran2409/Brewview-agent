"""Semantic search over public cafe data (P2-4).

Sync: read every visible cafe from Core's PUBLIC API (no user token, so only public data is indexed), build two
documents per cafe (PROFILE, REVIEWS), embed only the ones whose text or model changed, and delete documents of
cafes that are no longer listed. Search: embed the query and rank documents by cosine distance (pgvector on
PostgreSQL; Python on SQLite in tests). Callers re-check each hit with Core, because the index can be stale.
"""

import asyncio
import hashlib
import logging
import uuid
from dataclasses import dataclass

from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.core_client import CoreClient, CoreError
from app.db.models import CafeDocument, utcnow
from app.db.types import to_text
from app.rag.embeddings import Embedder

log = logging.getLogger(__name__)

PAGE_SIZE = 50
REVIEWS_PER_CAFE = 20
MAX_DOCUMENT_CHARS = 4000  # gemini-embedding-001 reads at most 2048 tokens per text


@dataclass(frozen=True)
class Hit:
    cafe_id: str
    kind: str
    content: str
    score: float  # cosine similarity, 1 = identical


class SyncInProgress(Exception):
    pass


def _clip(value, limit: int) -> str:
    text_value = " ".join(str(value or "").split())
    return text_value if len(text_value) <= limit else text_value[:limit] + "…"


def profile_document(cafe: dict, tags: list[str]) -> str:
    # Owner identity, hotline and coordinates are not useful for "vibe" matching and stay out of the index.
    parts = [
        f"Quán {cafe.get('name')}.",
        f"Loại hình: {cafe.get('categoryName')}." if cafe.get("categoryName") else "",
        f"Địa chỉ: {cafe.get('address')}." if cafe.get("address") else "",
        f"Giá: {cafe.get('priceMin')}–{cafe.get('priceMax')} VND." if cafe.get("priceMin") is not None else "",
        f"Giờ mở cửa: {str(cafe.get('openingTime'))[:5]}–{str(cafe.get('closingTime'))[:5]}." if cafe.get("openingTime") else "",
        f"Tiện ích: {', '.join(tags)}." if tags else "",
        f"Mô tả: {_clip(cafe.get('description'), 2500)}" if cafe.get("description") else "",
    ]
    return " ".join(p for p in parts if p)[:MAX_DOCUMENT_CHARS]


def reviews_document(cafe: dict, reviews: list[dict]) -> str | None:
    lines = []
    for r in reviews:
        body = " ".join(p for p in (_clip(r.get("title"), 120), _clip(r.get("content"), 400)) if p)
        if body:
            lines.append(f"- ({r.get('rating')}/5) {body}")  # reviewer name/id deliberately left out
    if not lines:
        return None
    return (f"Khách nhận xét về quán {cafe.get('name')}:\n" + "\n".join(lines))[:MAX_DOCUMENT_CHARS]


class RagService:
    def __init__(self, embedder: Embedder, sessionmaker: async_sessionmaker, dialect: str,
                 batch_size: int = 50, batch_delay: float = 1.0, max_cafes: int = 5000):
        self.embedder = embedder
        self._sessionmaker = sessionmaker
        self._dialect = dialect
        self._batch_size = max(1, batch_size)
        self._batch_delay = batch_delay
        self._max_cafes = max_cafes
        self._lock = asyncio.Lock()

    @property
    def enabled(self) -> bool:
        return self.embedder.enabled

    def _hash(self, content: str) -> str:
        return hashlib.sha256(f"{self.embedder.model_name}\n{content}".encode()).hexdigest()

    # ---------- search ----------

    async def search(self, query: str, k: int) -> list[Hit]:
        [vector] = await self.embedder.embed([query])
        async with self._sessionmaker() as session:
            if self._dialect == "postgresql":
                rows = (await session.execute(text(
                    "SELECT cafe_id, kind, content, 1 - (embedding <=> CAST(:q AS vector)) AS score "
                    "FROM cafe_documents WHERE model = :model "
                    "ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k"),
                    {"q": to_text(vector), "model": self.embedder.model_name, "k": k})).all()
                return [Hit(str(r.cafe_id), r.kind, r.content, float(r.score)) for r in rows]
            documents = (await session.scalars(select(CafeDocument).where(CafeDocument.model == self.embedder.model_name))).all()
        scored = [Hit(str(d.cafe_id), d.kind, d.content, sum(a * b for a, b in zip(vector, d.embedding))) for d in documents]
        return sorted(scored, key=lambda h: h.score, reverse=True)[:k]

    async def count(self) -> int:
        async with self._sessionmaker() as session:
            return len((await session.scalars(select(CafeDocument.id).where(CafeDocument.model == self.embedder.model_name))).all())

    # ---------- sync ----------

    async def sync(self, core: CoreClient) -> dict:
        if self._lock.locked():
            raise SyncInProgress()
        async with self._lock:
            return await self._sync(core)

    async def _list_public_cafes(self, core: CoreClient) -> tuple[list[dict], bool]:
        cafes, page = [], 0
        while len(cafes) < self._max_cafes:
            body = await core.get("/api/cafes", params={"page": page, "size": PAGE_SIZE, "sort": "name"})
            cafes.extend(c for c in body.get("data") or [] if c.get("cafeId"))
            if not (body.get("pagination") or {}).get("hasNext"):
                return cafes, True
            page += 1
        return cafes[:self._max_cafes], False

    async def _documents(self, core: CoreClient, cafes: list[dict]) -> dict[tuple[str, str], str]:
        documents: dict[tuple[str, str], str] = {}
        for cafe in cafes:
            cafe_id = str(cafe["cafeId"])
            try:
                tags = [t.get("name") for t in (await core.get(f"/api/cafes/{cafe_id}/feature-tags")).get("data") or [] if t.get("name")]
                reviews = (await core.get(f"/api/reviews/cafe/{cafe_id}",
                                          params={"size": REVIEWS_PER_CAFE, "sort": "createdAt,desc"})).get("data") or []
            except CoreError:
                continue  # hidden or deleted between the list and this call: treat as not public
            documents[(cafe_id, "PROFILE")] = profile_document(cafe, tags)
            review_text = reviews_document(cafe, reviews)
            if review_text:
                documents[(cafe_id, "REVIEWS")] = review_text
        return documents

    async def _sync(self, core: CoreClient) -> dict:
        cafes, complete = await self._list_public_cafes(core)
        documents = await self._documents(core, cafes)
        async with self._sessionmaker() as session:
            existing = {(str(d.cafe_id), d.kind): d for d in (await session.scalars(select(CafeDocument))).all()}
        changed = [(key, content) for key, content in documents.items()
                   if key not in existing or existing[key].content_hash != self._hash(content)]

        embedded = 0
        for start in range(0, len(changed), self._batch_size):
            if start:
                await asyncio.sleep(self._batch_delay)  # free tiers limit requests per minute
            batch = changed[start:start + self._batch_size]
            vectors = await self.embedder.embed([content for _, content in batch])
            async with self._sessionmaker() as session:
                for ((cafe_id, kind), content), vector in zip(batch, vectors):
                    row = (await session.scalars(select(CafeDocument).where(
                        CafeDocument.cafe_id == uuid.UUID(cafe_id), CafeDocument.kind == kind))).first()
                    if row is None:
                        row = CafeDocument(cafe_id=uuid.UUID(cafe_id), kind=kind)
                        session.add(row)
                    row.content, row.content_hash, row.model = content, self._hash(content), self.embedder.model_name
                    row.embedding, row.updated_at = vector, utcnow()
                await session.commit()  # progress survives a quota error in a later batch
            embedded += len(batch)

        stale = [key for key in existing if key not in documents]
        deleted = 0
        if complete and stale:
            async with self._sessionmaker() as session:
                for cafe_id, kind in stale:
                    result = await session.execute(delete(CafeDocument).where(
                        CafeDocument.cafe_id == uuid.UUID(cafe_id), CafeDocument.kind == kind))
                    deleted += result.rowcount or 0
                await session.commit()
        stats = {"cafes": len(cafes), "documents": len(documents), "embedded": embedded,
                 "unchanged": len(documents) - len(changed), "deleted": deleted, "complete": complete,
                 "model": self.embedder.model_name}
        log.info("RAG sync finished: %s", stats)
        return stats

