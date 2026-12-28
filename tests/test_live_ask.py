"""Tests for live_ask, api/ask.py Vercel handler, and scripts/build_site.py."""

from __future__ import annotations

import importlib.util
import io
import json
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

from inforce.answer.stepped import fix_rupee_misread
from inforce.eval.demo_export import _clean_text
from inforce.eval.runner import run_eval_matrix
from inforce.live_ask import ask_live

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _invoke_handler_post(
    handler_cls: type,
    body: bytes | None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    h = object.__new__(handler_cls)
    h.rfile = io.BytesIO(body or b"")
    h.wfile = io.BytesIO()
    h.request_version = "HTTP/1.1"
    h.requestline = "POST /api/ask HTTP/1.1"
    h.command = "POST"
    h.path = "/api/ask"
    h.client_address = ("127.0.0.1", 0)
    h.close_connection = True

    msg = Message()
    for k, v in (headers or {}).items():
        msg[k] = v
    h.headers = msg

    captured_status: list[int] = []
    orig_send_response = h.send_response

    def _capture_status(code: int, message: str | None = None) -> None:
        captured_status.append(code)
        orig_send_response(code, message)

    h.send_response = _capture_status  # type: ignore[method-assign]
    h.log_message = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    h.do_POST()

    raw_resp = h.wfile.getvalue()
    _head, _sep, body_bytes = raw_resp.partition(b"\r\n\r\n")
    return captured_status[0], json.loads(body_bytes.decode("utf-8"))


def test_ask_live_matches_eval_showcase_for_five_questions() -> None:
    output = run_eval_matrix(
        corpus_dir=REPO_ROOT / "synth_corpus",
        cache_path=REPO_ROOT / "cache" / "recorded_cache.json",
        chunkers=("page",),
        readers=["patram_markdown"],
        quality_gates=(False,),
    )
    showcase = output["showcase"]
    paired = list(zip(showcase["filter_off"], showcase["filter_on"]))
    assert len(paired) >= 5

    checked = 0
    for (q, _off_hits, off_res), (_, _on_hits, on_res) in paired[:8]:
        live = ask_live(q.question)
        assert live["question"] == q.question.strip()
        assert live["plain"]["answer"] == fix_rupee_misread(_clean_text(off_res.answer))
        assert live["inforce"]["answer"] == fix_rupee_misread(_clean_text(on_res.answer))
        assert live["plain"]["not_found"] is off_res.is_not_found
        assert live["inforce"]["not_found"] is on_res.is_not_found

        if not on_res.is_not_found and on_res.citations:
            assert live["page_image"] == f"assets/{on_res.citations[0].page_id}.png"
            assert live["patram_text"]
            assert live["tesseract_text"]
            assert "```" not in live["patram_text"]
            assert "```" not in live["tesseract_text"]
        checked += 1

    assert checked >= 5


def test_ask_live_historical_as_of_date() -> None:
    question = "What is the digital wallet per-transaction limit for full-KYC accounts?"
    hist = ask_live(question, as_of="2022-01-15")
    assert hist["as_of"] == "2022-01-15"
    assert hist["inforce"]["not_found"] is False
    assert hist["inforce"]["document"] == "MFCA/2021/CIR/004"
    assert hist["inforce"]["status"] == "in force"
    assert hist["inforce"]["answer"] == "INR 20,000"
    assert any(
        node["document"] == "MFCA/2021/CIR/004" and node["status"] == "in force"
        for node in hist["chain"]
    )

    latest = ask_live(question)
    assert latest["as_of"] is None
    assert latest["inforce"]["document"] == "MFCA/2025/CIR/007"
    assert latest["inforce"]["answer"] == "INR 75,000"
    assert latest["plain"]["status"] == "replaced"


def test_ask_live_not_found() -> None:
    res = ask_live("What is the Martian spaceport docking tariff for cargo ships?")
    assert res["inforce"]["not_found"] is True
    assert res["plain"]["not_found"] is True


@pytest.mark.parametrize(
    ("question", "as_of"),
    [
        ("", None),
        ("  ", None),
        ("ab", None),
        ("x" * 301, None),
        ("What is the digital wallet limit?", "2024/01/01"),
        ("What is the digital wallet limit?", "not-a-date"),
        ("What is the digital wallet limit?", "2024-02-30"),
    ],
)
def test_ask_live_bad_input_raises_value_error(question: str, as_of: str | None) -> None:
    with pytest.raises(ValueError):
        ask_live(question, as_of=as_of)


def test_api_ask_handler_validation_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    api_mod = _load_module("api_ask_test_mod", REPO_ROOT / "api" / "ask.py")
    handler_cls = api_mod.handler

    # Valid POST
    valid_body = json.dumps(
        {"question": "What is the digital wallet per-transaction limit for full-KYC accounts?", "as_of": ""}
    ).encode("utf-8")
    status, data = _invoke_handler_post(
        handler_cls,
        valid_body,
        {"Content-Length": str(len(valid_body)), "Content-Type": "application/json"},
    )
    assert status == 200
    assert data["inforce"]["answer"] == "INR 75,000"

    # Missing Content-Length
    status, data = _invoke_handler_post(handler_cls, valid_body, {})
    assert status == 400
    assert "error" in data

    # Empty body
    status, data = _invoke_handler_post(handler_cls, b"", {"Content-Length": "0"})
    assert status == 400
    assert "error" in data

    # Oversized body (> 4 KB)
    big_body = json.dumps({"question": "a" * 5000}).encode("utf-8")
    status, data = _invoke_handler_post(
        handler_cls,
        big_body,
        {"Content-Length": str(len(big_body))},
    )
    assert status == 400
    assert "error" in data

    # Invalid JSON
    bad_json = b"{not-json"
    status, data = _invoke_handler_post(
        handler_cls,
        bad_json,
        {"Content-Length": str(len(bad_json))},
    )
    assert status == 400
    assert "error" in data

    # Bad question -> 400
    short_q = json.dumps({"question": "hi"}).encode("utf-8")
    status, data = _invoke_handler_post(
        handler_cls,
        short_q,
        {"Content-Length": str(len(short_q))},
    )
    assert status == 400
    assert "error" in data

    # Unexpected internal error -> 500 without stack trace
    def _boom(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("secret internal failure")

    monkeypatch.setattr(api_mod, "ask_live", _boom)
    status, data = _invoke_handler_post(
        handler_cls,
        valid_body,
        {"Content-Length": str(len(valid_body))},
    )
    assert status == 500
    assert data == {"error": "Something went wrong. Please try again."}


def test_build_site_bundles_expected_files_without_leaks(tmp_path: Path) -> None:
    build_mod = _load_module("build_site_test_mod", REPO_ROOT / "scripts" / "build_site.py")
    site_dir = build_mod.build_site(out_dir=tmp_path / "site", repo_root=REPO_ROOT)

    top_names = {p.name for p in site_dir.iterdir()}
    expected_top = {
        "index.html",
        "data.js",
        "rbi.js", "third.js", "third_view.js",
        "assets",
        "api",
        "src",
        "cache",
        "synth_corpus",
        "requirements.txt",
        "vercel.json",
    }
    assert top_names == expected_top

    # No leaked extra cache or corpus files
    assert {p.name for p in (site_dir / "cache").iterdir()} == {"recorded_cache.json"}
    assert {p.name for p in (site_dir / "synth_corpus").iterdir()} == {"corpus.json", "questions.json"}
    assert {p.name for p in (site_dir / "api").iterdir()} == {"ask.py"}
    assert not list((site_dir / "src").rglob("__pycache__"))

    # Requirements: pillow only
    reqs = [
        line.strip()
        for line in (site_dir / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert reqs == ["pillow"]

    # vercel.json checks
    vcfg = json.loads((site_dir / "vercel.json").read_text(encoding="utf-8"))
    assert vcfg["functions"]["api/ask.py"]["includeFiles"] == "{src,cache,synth_corpus}/**"
    hdr_map = {h["key"]: h["value"] for h in vcfg["headers"][0]["headers"]}
    assert "Content-Security-Policy" in hdr_map
    assert "'self'" in hdr_map["Content-Security-Policy"]
    assert hdr_map["X-Content-Type-Options"] == "nosniff"
    assert "Referrer-Policy" in hdr_map

    # All 68 corpus pages rendered into site/assets/
    pngs = list((site_dir / "assets").glob("*.png"))
    assert len(pngs) == 68


def test_what_changed_shows_old_and_new_value() -> None:
    result = ask_live("what changed in the wallet limit")
    assert result["plain"]["answer"] == "INR 35,000 (replaced INR 20,000)"
    assert result["inforce"]["answer"] == "INR 75,000 (replaced INR 50,000)"


@pytest.mark.parametrize(
    ("question", "missing"),
    [
        ("What is the interest rate on wallet balances?", "balances"),
        ("Maximum wallet limit for minors?", "minors"),
        ("What is the penalty for late GST filing?", "gst"),
    ],
)
def test_question_about_something_the_page_never_mentions_is_refused(question: str, missing: str) -> None:
    result = ask_live(question, repo_root=REPO_ROOT)
    assert result["inforce"]["not_found"] is True
    assert result["inforce"]["document"] is None
    assert missing in result["missing_words"]


def test_boilerplate_without_a_value_is_not_an_answer() -> None:
    # This once quoted a standard sentence with no value. It now finds the wallet rule and its value.
    assert ask_live("What is the KYC limit for wallets?", repo_root=REPO_ROOT)["inforce"]["answer"] == "INR 75,000"


def test_plain_wallet_question_is_still_answered() -> None:
    result = ask_live("What is the wallet limit?", repo_root=REPO_ROOT)
    assert result["inforce"]["answer"] == "INR 75,000"
    assert result["missing_words"] == []


def test_the_answers_spoken_in_the_video_still_match_the_demo() -> None:
    question = "What is the digital wallet per-transaction limit for full-KYC accounts?"
    now, then = ask_live(question), ask_live(question, "2024-01-01")
    assert (now["plain"]["answer"], now["inforce"]["answer"]) == ("INR 20,000", "INR 75,000")
    assert then["inforce"]["answer"] == "INR 35,000"
