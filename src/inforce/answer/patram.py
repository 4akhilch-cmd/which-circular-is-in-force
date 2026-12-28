"""Default Patram multimodal answerer (evidence text + cited page image) and cache replay."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

from inforce.answer.base import Answerer, format_uncertainty_note
from inforce.answer.extractive import find_replaced_value
from inforce.links.chain import SupersessionChain
from inforce.models import AnswerResult, Citation, RetrievalHit
from inforce.quality import UNREADABLE_ANSWER, PageQuality
from inforce.readers.base import ModelLoadError, load_pil_image
from inforce.readers.cached import CacheStore
from inforce.readers.patram import DEFAULT_PATRAM_MODEL, PatramReader, compute_generation_stats
from inforce.retrieve.chunkers import PageInput

_NOT_FOUND_RE = re.compile(
    r"^(?:not\s+found|not\s+answerable|unanswerable|cannot\s+be\s+determined|"
    r"no\s+information\s+found)\.?$",
    re.IGNORECASE,
)


def make_answer_cache_key(question: str, page_id: str, config_tag: str = "") -> str:
    """Build a deterministic cache key for a (config, page_id, question) answer query."""
    q_hash = hashlib.sha1(question.strip().lower().encode("utf-8")).hexdigest()[:12]
    prefix = f"{config_tag}|" if config_tag else ""
    return f"{prefix}{page_id}|{q_hash}"


def _parse_not_found(text: str) -> bool:
    cleaned = text.strip().strip("\"'")
    return not cleaned or bool(_NOT_FOUND_RE.fullmatch(cleaned))


def _unreadable_answer_result(hit: RetrievalHit, cit: Citation, pq: PageQuality) -> AnswerResult:
    return AnswerResult(
        answer=UNREADABLE_ANSWER,
        citations=(cit,),
        is_not_found=False,
        source_circular=hit.chunk.circular_no,
        source_status=hit.status,
        evidence=hit.chunk.text[:400],
        is_unreadable=True,
        review_reasons=pq.reasons,
    )


def _finalize_patram_answer(
    raw_answer: str,
    top_hit: RetrievalHit,
    cit: Citation,
    chain: SupersessionChain,
    replaced_val: str | None = None,
    replaced_cit: Citation | None = None,
) -> AnswerResult:
    ans = raw_answer.strip() or "not found"
    is_nf = _parse_not_found(ans)
    uncertainty_note = "" if is_nf else format_uncertainty_note(chain, top_hit.chunk.circular_no)
    chain_uncertain = bool(uncertainty_note)
    if chain_uncertain and uncertainty_note not in ans:
        ans = f"{ans} ({uncertainty_note})"
    citations = () if is_nf else ((cit,) if replaced_cit is None else (cit, replaced_cit))
    return AnswerResult(
        answer="not found" if is_nf else ans,
        citations=citations,
        replaced_value=None if is_nf else replaced_val,
        replaced_citation=None if is_nf else replaced_cit,
        is_not_found=is_nf,
        source_circular=None if is_nf else top_hit.chunk.circular_no,
        source_status=None if is_nf else top_hit.status,
        evidence=top_hit.chunk.text[:400],
        chain_uncertain=chain_uncertain,
        uncertainty_note=uncertainty_note,
    )


class PatramAnswerer(Answerer):
    """Default multimodal answerer using Patram over evidence text + cited page image."""

    name = "patram_vlm"

    def __init__(
        self,
        model_id: str = DEFAULT_PATRAM_MODEL,
        max_new_tokens: int = 256,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        share_model: bool = True,
    ) -> None:
        self.model_id = str(model_id)
        self.max_new_tokens = max_new_tokens
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.share_model = share_model
        self._model: Any = None
        self._processor: Any = None
        self._load_error: ModelLoadError | None = None
        self.last_generation_meta: dict[str, Any] = {}

    def load(self) -> None:
        """Eagerly load (or share) the Patram backend, failing fast on ModelLoadError."""
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        if self._load_error is not None:
            raise self._load_error
        try:
            self._processor, self._model = PatramReader.load_shared_backend(
                model_id=self.model_id,
                device_map=self.device_map,
                torch_dtype=self.torch_dtype,
                share_model=self.share_model,
            )
            offloaded = set(getattr(self._model, "hf_device_map", {}).values()) & {"cpu", "disk"}
            if offloaded:
                self._model = self._processor = None
                raise ModelLoadError(f"Patram was offloaded to {sorted(offloaded)}: free GPU memory")
        except ModelLoadError as exc:
            self._load_error = exc
            raise

    def build_prompt(
        self,
        question: str,
        top_hit: RetrievalHit,
        replaced_value: str | None = None,
    ) -> str:
        cit = f"[{top_hit.chunk.circular_no}, p. {top_hit.chunk.page_num}]"
        lines = [
            "Answer the question using ONLY the page image and extracted evidence below.",
            f"Give a concise, direct free-form answer grounded in the page and cite {cit}.",
            "If the page does not contain enough information to answer, reply exactly: not found",
            f"Question: {question}",
            f"Evidence ({cit}):\n{top_hit.chunk.text[:1400]}",
        ]
        if replaced_value:
            lines.append(f"Earlier version context: {replaced_value}")
        return "\n\n".join(lines)

    def generate(self, prompt: str, image_path: str) -> str:
        """Run Patram once on a prompt and one page image."""
        self._ensure_loaded()
        import torch

        image = load_pil_image(image_path)

        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
        ]
        tokenizer = getattr(self._processor, "tokenizer", self._processor)
        prompt_text = (
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if hasattr(tokenizer, "apply_chat_template")
            else prompt
        )
        inputs = self._processor(text=prompt_text, images=[image], return_tensors="pt")
        model_device = getattr(self._model, "device", None)
        if model_device is not None:
            inputs = {
                k: v.to(model_device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }

        with torch.inference_mode():
            out_ids = self._model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
            )
        prompt_len = inputs["input_ids"].shape[-1] if "input_ids" in inputs else 0
        generated_ids = out_ids[:, prompt_len:]
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is None:
            eos_id = getattr(getattr(self._model, "generation_config", None), "eos_token_id", None)
        gen_stats = compute_generation_stats(generated_ids, self.max_new_tokens, eos_token_id=eos_id)
        self.last_generation_meta = {
            "torch_dtype": self.torch_dtype,
            "max_new_tokens": gen_stats["max_new_tokens"],
            "generated_tokens": gen_stats["generated_tokens"],
            "truncated": gen_stats["truncated"],
        }
        decoded = self._processor.batch_decode(generated_ids, skip_special_tokens=True)
        return decoded[0].strip() if decoded else "not found"

    def answer(
        self,
        question: str,
        hits: list[RetrievalHit],
        chain: SupersessionChain,
        as_of: date | None = None,
        pages_by_circular: Mapping[str, list[PageInput]] | None = None,
        page_quality: Mapping[str, PageQuality] | None = None,
    ) -> AnswerResult:
        if not hits:
            return AnswerResult(answer="not found", is_not_found=True)

        top_hit = hits[0]
        cit = Citation(
            circular_no=top_hit.chunk.circular_no,
            page_num=top_hit.chunk.page_num,
            page_id=top_hit.chunk.page_id,
            image_path=top_hit.chunk.image_path,
        )
        if page_quality:
            pq = page_quality.get(top_hit.chunk.page_id)
            if pq is not None and not pq.readable:
                return _unreadable_answer_result(top_hit, cit, pq)

        if not top_hit.chunk.image_path or not Path(top_hit.chunk.image_path).exists():
            raise FileNotFoundError(
                f"PatramAnswerer requires a valid page image path; got '{top_hit.chunk.image_path}'."
            )

        replaced_val, replaced_cit = find_replaced_value(
            question=question,
            current_circular=top_hit.chunk.circular_no,
            current_value=None,
            chain=chain,
            pages_by_circular=pages_by_circular,
        )
        prompt = self.build_prompt(question, top_hit, replaced_value=replaced_val)
        raw_ans = self.generate(prompt, top_hit.chunk.image_path)
        return _finalize_patram_answer(raw_ans, top_hit, cit, chain, replaced_val, replaced_cit)


class CachedPatramAnswerer(Answerer):
    """Replays recorded PatramAnswerer outputs from a CacheStore on CPU."""

    name = "patram_vlm"

    def __init__(
        self,
        cache: CacheStore | str | Path,
        config_tag: str = "",
        answerer_name: str = "patram_vlm",
    ) -> None:
        self.store = cache if isinstance(cache, CacheStore) else CacheStore.load(cache)
        self.config_tag = config_tag
        self.name = answerer_name

    def _lookup(self, question: str, page_id: str) -> dict[str, Any] | None:
        for tag in (self.config_tag, ""):
            key = make_answer_cache_key(question, page_id, config_tag=tag)
            rec = self.store.get_answer(self.name, key)
            if rec is not None:
                return rec
        return None

    def answer(
        self,
        question: str,
        hits: list[RetrievalHit],
        chain: SupersessionChain,
        as_of: date | None = None,
        pages_by_circular: Mapping[str, list[PageInput]] | None = None,
        page_quality: Mapping[str, PageQuality] | None = None,
    ) -> AnswerResult:
        if not hits:
            return AnswerResult(answer="not found", is_not_found=True)

        top_hit = hits[0]
        cit = Citation(
            circular_no=top_hit.chunk.circular_no,
            page_num=top_hit.chunk.page_num,
            page_id=top_hit.chunk.page_id,
            image_path=top_hit.chunk.image_path,
        )
        if page_quality:
            pq = page_quality.get(top_hit.chunk.page_id)
            if pq is not None and not pq.readable:
                return _unreadable_answer_result(top_hit, cit, pq)

        rec = self._lookup(question, top_hit.chunk.page_id)
        if rec is None:
            raise KeyError(
                f"Recorded Patram answer miss for page_id='{top_hit.chunk.page_id}' "
                f"(config='{self.config_tag}'). Record answers with scripts/record_gpu.py."
            )

        replaced_val = rec.get("replaced_value")
        replaced_cit = None
        if rec.get("replaced_citation"):
            rc = rec["replaced_citation"]
            replaced_cit = Citation(
                circular_no=rc["circular_no"],
                page_num=int(rc["page_num"]),
                page_id=rc.get("page_id", ""),
                image_path=rc.get("image_path", ""),
            )
        return _finalize_patram_answer(
            str(rec.get("raw_answer", rec.get("answer", "not found"))),
            top_hit,
            cit,
            chain,
            replaced_val,
            replaced_cit,
        )
