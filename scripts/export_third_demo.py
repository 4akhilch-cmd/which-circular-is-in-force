"""Write every answer from the third test, right or wrong, to the demo (`demo/third.js`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from score_steps import run  # noqa: E402
from score_third import CACHE, CORPUS  # noqa: E402

from inforce.eval.metrics import is_answer_correct  # noqa: E402


def side(question, answer) -> dict:
    """What one search led Patram to answer."""
    cite = answer.citations[0] if answer.citations else None
    return {
        "answer": answer.answer,
        "cite": f"{cite.circular_no}, p. {cite.page_num}" if cite else "",
        "page": cite.page_id if cite else "",
        "right": bool(is_answer_correct(question, answer)),
    }


def main() -> None:
    ours, plain = [], []
    run(CORPUS, CACHE, True, keep=ours)
    run(CORPUS, CACHE, False, keep=plain)
    rows = []
    for (question, answer), (_, other) in zip(ours, plain, strict=True):
        expected = question.gold_answer
        if question.gold_replaced_value:
            expected += f" (earlier: {question.gold_replaced_value})"
        rows.append({"question": question.question, "expected": expected, "ours": side(question, answer), "plain": side(question, other)})
    out = ROOT / "demo" / "assets" / "third"
    out.mkdir(parents=True, exist_ok=True)
    for page in {row[key]["page"] for row in rows for key in ("ours", "plain")} - {""}:
        image = Image.open(CORPUS / "pages" / f"{page}.png").convert("RGB")
        image.thumbnail((1000, 1500))
        image.save(out / f"{page}.webp", quality=60)
    text = json.dumps(rows, ensure_ascii=False, indent=0)
    (ROOT / "demo" / "third.js").write_text(f"window.THIRD_TEST = {text};\n", encoding="utf-8")
    print(len(rows), "answers;", sum(r["ours"]["right"] for r in rows), "right with the filter,", sum(r["plain"]["right"] for r in rows), "without")


if __name__ == "__main__":
    main()
