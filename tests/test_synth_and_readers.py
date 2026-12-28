"""Tests for synth determinism, Tesseract preprocessing, record_gpu resumability, and leak guards."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import types
from pathlib import Path

from PIL import Image, ImageDraw

from inforce.eval.runner import _read_pages_from_cache, run_single_config
from inforce.models import PageText, Question
from inforce.readers.cached import CachedReader, CacheStore
from inforce.readers.simulated import FakeReader
from inforce.readers.tesseract import TesseractReader, estimate_skew_angle, preprocess_image
from inforce.synth.generator import generate_synthetic_corpus
from inforce.synth.render import render_page_image


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_synthetic_corpus_is_deterministic_and_complete(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    corpus_a = generate_synthetic_corpus(dir_a, seed=42, render_images=False)
    corpus_b = generate_synthetic_corpus(dir_b, seed=42, render_images=False)

    assert corpus_a == corpus_b
    assert (dir_a / "corpus.json").read_text(encoding="utf-8") == (
        dir_b / "corpus.json"
    ).read_text(encoding="utf-8")
    assert (dir_a / "questions.json").read_text(encoding="utf-8") == (
        dir_b / "questions.json"
    ).read_text(encoding="utf-8")

    # Verify structural requirements from spec
    assert corpus_a["meta"]["num_chains"] == 12
    assert corpus_a["meta"]["num_circulars"] == 40
    assert corpus_a["meta"]["num_questions"] == 120
    assert any(p["total_pages"] >= 2 for p in corpus_a["pages"])
    tiers = {p["degradation_tier"] for p in corpus_a["pages"]}
    assert tiers == {"clean", "medium", "hard"}
    assert all("SYNTHETIC" in p["markdown"].upper() for p in corpus_a["pages"])

    # Verify deterministic PNG rendering on one sample page per degradation tier
    seen_tiers: set[str] = set()
    sample_pages = []
    for idx, page in enumerate(corpus_a["pages"]):
        if page["degradation_tier"] not in seen_tiers:
            seen_tiers.add(page["degradation_tier"])
            sample_pages.append((idx, page))
        if len(seen_tiers) == 3:
            break
    for idx, page in sample_pages:
        page_seed = 42 * 1000 + idx + 1
        img_a = render_page_image(
            page["markdown"], dir_a / page["image_path"],
            tier=page["degradation_tier"], seed=page_seed,
            page_num=page["page_num"], total_pages=page["total_pages"],
        )
        img_b = render_page_image(
            page["markdown"], dir_b / page["image_path"],
            tier=page["degradation_tier"], seed=page_seed,
            page_num=page["page_num"], total_pages=page["total_pages"],
        )
        assert _sha256(img_a) == _sha256(img_b)


def _make_skewed_text_image(skew_deg: float) -> Image.Image:
    """Create a synthetic low-contrast RGB page with horizontal text lines rotated by `skew_deg`."""
    img = Image.new("RGB", (600, 420), color=(225, 225, 220))
    draw = ImageDraw.Draw(img)
    for y in range(40, 380, 28):
        draw.rectangle([50, y, 540, y + 6], fill=(95, 95, 95))
    return img.rotate(skew_deg, resample=Image.Resampling.BICUBIC, fillcolor=(225, 225, 220))


def test_tesseract_preprocessing_grayscale_upscale_autocontrast_deskew() -> None:
    skewed = _make_skewed_text_image(skew_deg=2.5)
    processed, angle = preprocess_image(skewed, upscale=2.0, deskew=True, max_skew_angle=4.0)

    # 1. Grayscale
    assert processed.mode == "L"
    # 2. Upscaled 2x
    assert processed.size == (skewed.width * 2, skewed.height * 2)
    # 3. Autocontrast expanded the narrow [95, 225] dynamic range
    lo, hi = processed.getextrema()
    assert lo < 40 and hi > 240
    # 4. Deskew recovered ~-2.5 deg correction angle
    assert abs(angle - (-2.5)) <= 0.6

    # Clean horizontal image stays near 0 deg
    straight = _make_skewed_text_image(skew_deg=0.0)
    est0 = estimate_skew_angle(straight.convert("L"), max_angle=4.0)
    assert abs(est0) <= 0.4


def test_tesseract_reader_calls_pytesseract_on_preprocessed_image(monkeypatch) -> None:
    captured: dict[str, object] = {}

    fake_mod = types.ModuleType("pytesseract")

    def fake_image_to_string(img, lang="eng", config=""):
        captured["mode"] = img.mode
        captured["size"] = img.size
        captured["lang"] = lang
        captured["config"] = config
        return "  Circular No.: REG/2025/CIR/001  "

    fake_mod.image_to_string = fake_image_to_string  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pytesseract", fake_mod)

    raw_img = _make_skewed_text_image(skew_deg=-2.0)
    reader = TesseractReader(lang="eng", upscale=1.5, deskew=True)
    result = reader.read(raw_img, page_id="p_skew")

    assert result.text == "Circular No.: REG/2025/CIR/001"
    assert captured["mode"] == "L"
    assert captured["size"] == (int(raw_img.width * 1.5), int(raw_img.height * 1.5))
    assert result.metadata["preprocessed"] is True
    assert abs(float(result.metadata["deskew_angle"]) - 2.0) <= 0.6


def test_record_gpu_resumable_and_checkpointed(tmp_path: Path) -> None:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "record_gpu.py"
    spec = importlib.util.spec_from_file_location("record_gpu_mod", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    pages = [
        {"page_id": "doc1_p1", "image_path": "p1.png", "page_num": 1},
        {"page_id": "doc2_p1", "image_path": "p2.png", "page_num": 1},
        {"page_id": "doc3_p1", "image_path": "p3.png", "page_num": 1},
    ]
    fake_reader = FakeReader(
        {"doc1_p1": "text 1", "doc2_p1": "text 2", "doc3_p1": "text 3"},
        name="fake_patram",
    )
    cache_path = tmp_path / "recorded.json"

    # First run with limit=2
    s1 = mod.record_pages([fake_reader], pages, tmp_path, cache_path, limit=2)
    assert s1 == {"recorded": 2, "skipped": 0, "errors": 0}
    store = CacheStore.load(cache_path)
    assert store.meta["simulated"] is False
    assert store.has("fake_patram", "doc1_p1")
    assert store.has("fake_patram", "doc2_p1")
    assert not store.has("fake_patram", "doc3_p1")

    # Resume full run: first 2 skipped, 3rd recorded
    s2 = mod.record_pages([fake_reader], pages, tmp_path, cache_path)
    assert s2 == {"recorded": 1, "skipped": 2, "errors": 0}
    assert CacheStore.load(cache_path).has("fake_patram", "doc3_p1")


def test_no_synth_or_gold_metadata_leak_in_eval_runner(tmp_path: Path) -> None:
    """Ensure runner does NOT leak corpus circular_no or question.as_of into linking/retrieval."""
    corpus = {
        "circulars": [
            {"circular_no": "SECRET/2021/CIR/001", "page_ids": ["p1"]},
            {"circular_no": "SECRET/2025/CIR/002", "page_ids": ["p2"]},
        ],
        "pages": [
            {"page_id": "p1", "circular_no": "SECRET/2021/CIR/001", "page_num": 1, "image_path": "p1.png"},
            {"page_id": "p2", "circular_no": "SECRET/2025/CIR/002", "page_num": 1, "image_path": "p2.png"},
        ],
    }
    store = CacheStore()
    # Reader completely failed to read circular_no on p1 -> must NOT fall back to SECRET/2021/CIR/001
    store.put(PageText(page_id="p1", reader_name="fake", text="Garbled header. Wallet limit: INR 20,000."))
    store.put(
        PageText(
            page_id="p2",
            reader_name="fake",
            text="Circular No.: REAL/2025/CIR/002\nEffective Date: 2025-01-01\nWallet limit: INR 75,000.",
        )
    )

    reader = CachedReader(store, reader_name="fake")
    chain, _, _ = _read_pages_from_cache(corpus, tmp_path, reader)
    assert "SECRET/2021/CIR/001" not in chain.circulars
    assert "SECRET/2025/CIR/002" not in chain.circulars
    assert "doc_0000" in chain.circulars
    assert "REAL/2025/CIR/002" in chain.circulars

    # Question has gold q.as_of="2020-01-01" (before REAL/2025/CIR/002),
    # but question TEXT has no date -> runner must NOT read q.as_of!
    q = Question(
        question_id="q_leak",
        question="What is the wallet limit?",
        qtype="current",
        gold_answer="INR 75,000",
        gold_circular="REAL/2025/CIR/002",
        gold_page=1,
        as_of="2020-01-01",
    )
    _, records, _ = run_single_config(
        corpus=corpus,
        corpus_dir=tmp_path,
        questions=[q],
        cache_store=store,
        reader_name="fake",
        chunker_name="page",
        status_filter=True,
    )
    _, hits, _ = records[0]
    assert any(h.chunk.circular_no == "REAL/2025/CIR/002" for h in hits)


def test_demo_html_contains_simulated_banner() -> None:
    html = (Path(__file__).resolve().parent.parent / "demo" / "index.html").read_text(encoding="utf-8")
    assert "SIMULATED" in html
    assert "simulated_cache" in html
    assert 'class="banner simulated"' in html
