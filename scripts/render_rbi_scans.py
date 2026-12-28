"""Print RBI web-page text onto pages and add scanner wear, so readers face images, not text.

The words are RBI's, unaltered. The page layout and the scanner wear are ours.

    python scripts/render_rbi_scans.py data/rbi_probe/rbi_13803.html --out pages/
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image

from inforce.loaders.rbi import extract_rbi_notification, render_document_pages
from inforce.synth.render import _apply_degradation

FOOTER = "Source: Reserve Bank of India (rbi.org.in), words unaltered"


def render_scans(html_path: Path, out_dir: Path, tier: str) -> list[Path]:
    """Return one JPEG per page, the same on every run (seeded by page name)."""
    notice = extract_rbi_notification(html_path)
    clean = render_document_pages(notice.body_text, out_dir=out_dir, doc_id=html_path.stem, attribution=FOOTER)
    saved: list[Path] = []
    for png in clean:
        with Image.open(png) as page:
            scan = _apply_degradation(page.convert("RGB"), tier, random.Random(png.stem))
        target = png.with_suffix(".jpg")
        scan.convert("L").save(target, quality=62)
        png.unlink()
        saved.append(target)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tier", default="medium")
    args = parser.parse_args()
    for path in args.html:
        print(path.name, len(render_scans(path, args.out / path.stem, args.tier)), "pages")


if __name__ == "__main__":
    main()
