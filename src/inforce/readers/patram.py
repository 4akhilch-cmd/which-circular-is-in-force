"""Patram VLM reader using Hugging Face transformers with lazy imports and fail-fast loading."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from inforce.models import PageText
from inforce.readers.base import (
    ModelLoadError,
    PageImageInput,
    Reader,
    load_pil_image,
    resolve_page_id,
)

PATRAM_PROMPTS: dict[str, str] = {
    "ocr": "give me ocr for this page",
    "markdown": "Parse this document to Markdown.",
    "json": "Parse this document to JSON.",
    "html": "Parse this document to HTML.",
}

DEFAULT_PATRAM_MODEL = "bharatgenai/Patram1.5-7B"
VALID_TORCH_DTYPES = frozenset({"auto", "float16", "bfloat16", "float32"})


def resolve_patram_dtype(torch_dtype: str, torch_mod: Any) -> Any:
    """Resolve a dtype string ('auto', 'float16', 'bfloat16', 'float32') to a torch dtype."""
    if not isinstance(torch_dtype, str):
        return torch_dtype
    if torch_dtype not in VALID_TORCH_DTYPES:
        valid = ", ".join(sorted(VALID_TORCH_DTYPES))
        raise ValueError(f"Unsupported torch_dtype '{torch_dtype}'. Choose from: {valid}")
    if torch_dtype == "auto":
        return "auto"
    return getattr(torch_mod, torch_dtype)


def compute_generation_stats(
    generated_ids: Any,
    max_new_tokens: int,
    eos_token_id: Any = None,
) -> dict[str, Any]:
    """Compute generated token count and whether generation hit `max_new_tokens` (truncated)."""
    seq: Any = generated_ids
    if hasattr(seq, "ndim"):
        if seq.ndim >= 2:
            seq = seq[0]
        n_tokens = int(seq.shape[-1]) if hasattr(seq, "shape") else len(seq)
        last_tok = int(seq[-1].item()) if n_tokens > 0 else None
    else:
        if isinstance(seq, (list, tuple)) and seq and isinstance(seq[0], (list, tuple)):
            seq = seq[0]
        n_tokens = len(seq) if seq is not None else 0
        last_tok = int(seq[-1]) if n_tokens > 0 else None

    if isinstance(eos_token_id, (list, tuple, set)):
        eos_ids = {int(x) for x in eos_token_id if x is not None}
    elif eos_token_id is not None:
        eos_ids = {int(eos_token_id)}
    else:
        eos_ids = set()

    truncated = bool(
        max_new_tokens > 0
        and n_tokens >= max_new_tokens
        and (not eos_ids or last_tok not in eos_ids)
    )
    return {
        "generated_tokens": n_tokens,
        "max_new_tokens": int(max_new_tokens),
        "truncated": truncated,
    }


class PatramReader(Reader):
    """Reads page images with Patram using greedy decoding and lazy HF imports."""

    _shared_backends: dict[tuple[str, str, str], tuple[Any, Any]] = {}
    _failed_backends: dict[tuple[str, str, str], ModelLoadError] = {}

    def __init__(
        self,
        mode: str = "markdown",
        model_id: str = DEFAULT_PATRAM_MODEL,
        max_new_tokens: int = 2048,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        share_model: bool = True,
    ) -> None:
        if mode not in PATRAM_PROMPTS:
            valid = ", ".join(sorted(PATRAM_PROMPTS))
            raise ValueError(f"Unknown Patram mode '{mode}'. Choose from: {valid}")
        self.mode = mode
        self.prompt = PATRAM_PROMPTS[mode]
        self.model_id = str(model_id)
        self.max_new_tokens = max_new_tokens
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.share_model = share_model
        self.name = f"patram_{mode}"
        self._model: Any = None
        self._processor: Any = None
        self._load_error: ModelLoadError | None = None

    @classmethod
    def load_shared_backend(
        cls,
        model_id: str,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        share_model: bool = True,
    ) -> tuple[Any, Any]:
        """Load (or reuse) a Patram (processor, model) pair with fail-fast error caching."""
        key = (str(model_id), str(device_map), str(torch_dtype))
        if share_model and key in cls._failed_backends:
            raise cls._failed_backends[key]
        if share_model and key in cls._shared_backends:
            return cls._shared_backends[key]

        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            err = ModelLoadError(
                "Patram requires optional dependencies: pip install -e .[patram]"
            )
            if share_model:
                cls._failed_backends[key] = err
            raise err from exc

        try:
            dtype = resolve_patram_dtype(torch_dtype, torch)
            local_only = Path(model_id).exists()
            processor = AutoProcessor.from_pretrained(
                model_id,
                local_files_only=local_only,
                trust_remote_code=True,
            )
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                device_map=device_map,
                torch_dtype=dtype,
                local_files_only=local_only,
                trust_remote_code=True,
            )
            model.eval()
        except Exception as exc:  # noqa: BLE001
            err = ModelLoadError(f"Failed to load Patram model '{model_id}': {exc}")
            if share_model:
                cls._failed_backends[key] = err
            raise err from exc

        if share_model:
            cls._shared_backends[key] = (processor, model)
        return processor, model

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        if self._load_error is not None:
            raise self._load_error
        try:
            self._processor, self._model = self.load_shared_backend(
                model_id=self.model_id,
                device_map=self.device_map,
                torch_dtype=self.torch_dtype,
                share_model=self.share_model,
            )
        except ModelLoadError as exc:
            self._load_error = exc
            raise

    def load(self) -> None:
        """Eagerly load the Patram backend, raising ModelLoadError immediately on failure."""
        self._ensure_loaded()

    @classmethod
    def release_shared_models(cls) -> None:
        """Drop references to shared loaded models, cached load failures, and CUDA cache."""
        cls._shared_backends.clear()
        cls._failed_backends.clear()
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            try:
                torch_mod.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

    def _build_prompt_text(self) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]
        tokenizer = getattr(self._processor, "tokenizer", self._processor)
        if hasattr(tokenizer, "apply_chat_template"):
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return self.prompt

    def read(self, page_image: PageImageInput, **kwargs: Any) -> PageText:
        self._ensure_loaded()
        import torch

        image = load_pil_image(page_image)
        page_id = resolve_page_id(page_image, kwargs.get("page_id"))
        prompt_text = self._build_prompt_text()

        inputs = self._processor(
            text=prompt_text,
            images=[image],
            return_tensors="pt",
        )
        model_device = getattr(self._model, "device", None)
        if model_device is not None:
            inputs = {
                k: v.to(model_device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }

        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
            )

        prompt_len = inputs["input_ids"].shape[-1] if "input_ids" in inputs else 0
        generated_ids = output_ids[:, prompt_len:]
        tokenizer = getattr(self._processor, "tokenizer", self._processor)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is None:
            eos_id = getattr(getattr(self._model, "generation_config", None), "eos_token_id", None)
        gen_stats = compute_generation_stats(generated_ids, self.max_new_tokens, eos_token_id=eos_id)
        decoded = self._processor.batch_decode(generated_ids, skip_special_tokens=True)
        text = decoded[0].strip() if decoded else ""

        return PageText(
            page_id=page_id,
            text=text,
            reader_name=self.name,
            mode=self.mode,
            metadata={
                "model_id": self.model_id,
                "prompt": self.prompt,
                "decoding": "greedy",
                "torch_dtype": self.torch_dtype,
                "max_new_tokens": gen_stats["max_new_tokens"],
                "generated_tokens": gen_stats["generated_tokens"],
                "truncated": gen_stats["truncated"],
            },
        )


class CroppedPatramReader(Reader):
    """Reads a page as a top and a bottom half that overlap, then joins the two texts."""

    def __init__(self, base: PatramReader, overlap: float = 0.1) -> None:
        self.base = base
        self.overlap = overlap
        self.name = f"{base.name}_crops"

    def load(self) -> None:
        """Load the model behind the base reader."""
        self.base.load()

    def read(self, page_image: PageImageInput, **kwargs: Any) -> PageText:
        image = load_pil_image(page_image)
        page_id = resolve_page_id(page_image, kwargs.get("page_id"))
        width, height = image.size
        margin = self.overlap / 2
        halves = [
            image.crop((0, 0, width, int(height * (0.5 + margin)))),
            image.crop((0, int(height * (0.5 - margin)), width, height)),
        ]
        parts = [self.base.read(half, page_id=page_id) for half in halves]
        return PageText(
            page_id=page_id,
            text="\n\n".join(part.text for part in parts),
            reader_name=self.name,
            mode=self.base.mode,
            metadata={**parts[0].metadata, "crops": len(parts), "overlap": self.overlap,
                      "truncated": any(part.metadata.get("truncated") for part in parts)},
        )
