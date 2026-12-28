"""JSON-backed cached reader and answer store for deterministic CPU replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from inforce.models import PageText
from inforce.readers.base import PageImageInput, Reader, resolve_page_id


class CacheStore:
    """Stores PageText records and optional recorded answerer outputs in one JSON file."""

    def __init__(
        self,
        records: dict[str, dict[str, dict[str, Any]]] | None = None,
        meta: dict[str, Any] | None = None,
        answers: dict[str, dict[str, dict[str, Any]]] | None = None,
    ) -> None:
        self.records: dict[str, dict[str, dict[str, Any]]] = records or {}
        self.meta: dict[str, Any] = meta or {}
        self.answers: dict[str, dict[str, dict[str, Any]]] = answers or {}

    @classmethod
    def load(cls, path: str | Path) -> "CacheStore":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            records=raw.get("readers", {}),
            meta=raw.get("meta", {}),
            answers=raw.get("answers", {}),
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"meta": self.meta, "readers": self.records}
        if self.answers:
            payload["answers"] = self.answers
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)

    def put(self, page_text: PageText) -> None:
        bucket = self.records.setdefault(page_text.reader_name, {})
        bucket[page_text.page_id] = page_text.to_dict()

    def get(self, reader_name: str, page_id: str) -> PageText | None:
        entry = self.records.get(reader_name, {}).get(page_id)
        return PageText.from_dict(entry) if entry is not None else None

    def has(self, reader_name: str, page_id: str) -> bool:
        return page_id in self.records.get(reader_name, {})

    def reader_names(self) -> list[str]:
        return sorted(self.records.keys())

    def put_answer(self, answerer_name: str, key: str, record: dict[str, Any]) -> None:
        bucket = self.answers.setdefault(answerer_name, {})
        bucket[key] = dict(record)

    def get_answer(self, answerer_name: str, key: str) -> dict[str, Any] | None:
        entry = self.answers.get(answerer_name, {}).get(key)
        return dict(entry) if entry is not None else None

    def has_answer(self, answerer_name: str, key: str) -> bool:
        return key in self.answers.get(answerer_name, {})

    def answerer_names(self) -> list[str]:
        return sorted(self.answers.keys())


class CachedReader(Reader):
    """Replays pre-recorded reader outputs from a JSON cache file."""

    def __init__(
        self,
        cache: CacheStore | str | Path,
        reader_name: str,
        mode: str | None = None,
    ) -> None:
        self.store = cache if isinstance(cache, CacheStore) else CacheStore.load(cache)
        self.name = reader_name
        self.mode = mode or self._infer_mode(reader_name)

    def _infer_mode(self, reader_name: str) -> str:
        bucket = self.store.records.get(reader_name, {})
        for entry in bucket.values():
            return str(entry.get("mode", "ocr"))
        return "ocr"

    def read(self, page_image: PageImageInput, **kwargs: Any) -> PageText:
        page_id = resolve_page_id(page_image, kwargs.get("page_id"))
        cached = self.store.get(self.name, page_id)
        if cached is not None:
            return cached
        if isinstance(page_image, (str, Path)):
            alt_key = str(Path(page_image).as_posix())
            cached = self.store.get(self.name, alt_key)
            if cached is not None:
                return cached
        raise KeyError(
            f"Cache miss for reader='{self.name}', page_id='{page_id}'. "
            "Record outputs first with scripts/record_gpu.py or use --demo-cache."
        )
