"""Turn the separately written unseen questions into page images and test files.

    python scripts/build_unseen_set.py hidden_test/unseen/unseen.json unseen_corpus

The circulars and questions were written after the answer code was frozen, by an AI tool that
was told not to open the code or the first test set.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inforce.synth.render import render_page_image  # noqa: E402

SEED = 2812
TIERS = ("clean", "medium", "hard")


def build(source: Path, out: Path) -> None:
    raw = json.loads(source.read_text(encoding="utf-8"))
    rng = random.Random(SEED)
    circulars, pages = [], []
    for index, circ in enumerate(raw["circulars"]):
        tier = TIERS[(index + rng.randint(0, 2)) % 3]
        stem = circ["circular_no"].replace("/", "_")
        ids = [f"{stem}_p{n}" for n in range(1, len(circ["pages"]) + 1)]
        shared = {"circular_no": circ["circular_no"], "chain_id": circ["topic_id"], "issue_date": circ["issue_date"]}
        for number, (page_id, text) in enumerate(zip(ids, circ["pages"]), start=1):
            image = f"pages/{page_id}.png"
            render_page_image(text, out / image, tier=tier, seed=SEED * 1000 + len(pages) + 1,
                              page_num=number, total_pages=len(ids))
            pages.append({"page_id": page_id, **shared, "page_num": number, "total_pages": len(ids),
                          "degradation_tier": tier, "image_path": image, "markdown": text})
        circulars.append({**shared, "subject": circ["subject"], "relation": circ["relation"],
                          "target_circular": circ["target_circular"], "degradation_tier": tier, "page_ids": ids})
    tier_of = {c["circular_no"]: c["degradation_tier"] for c in circulars}
    questions = [
        {**{k: v for k, v in q.items() if k != "topic_id"}, "chain_id": q.get("topic_id") or "none",
         "degradation_tier": tier_of.get(q["gold_circular"], "clean")}
        for q in raw["questions"]
    ]
    meta = {"synthetic": True, "seed": SEED, "num_circulars": len(circulars), "num_pages": len(pages),
            "num_questions": len(questions)}
    for name, data in (("corpus", {"meta": meta, "circulars": circulars, "pages": pages}), ("questions", questions)):
        (out / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
