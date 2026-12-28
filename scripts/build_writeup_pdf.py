"""Render docs/WRITEUP.md to docs/WRITEUP.pdf (A4). Needs: markdown, playwright."""

from __future__ import annotations

from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

DOCS = Path(__file__).resolve().parent.parent / "docs"
CSS = """
@page { size: A4; margin: 13mm 16mm 12mm; }
body { font: 9.8pt/1.38 'Segoe UI', Arial, sans-serif; color: #14202b; margin: 0; }
h1 { font-size: 21pt; line-height: 1.15; color: #05539c; margin: 0 0 1mm; }
h1 + p { color: #44525f; margin: 0 0 3mm; padding-bottom: 2.4mm; border-bottom: 2pt solid #f59222; }
h2 { font-size: 12pt; color: #05539c; margin: 3mm 0 1mm; break-after: avoid; }
p:has(+ table) { break-after: avoid; }
p, ul, ol { margin: 0 0 1.9mm; } ul, ol { padding-left: 5mm; } li { margin-bottom: .7mm; }
table { width: 100%; border-collapse: collapse; margin: 1.2mm 0 2.2mm; break-inside: avoid; }
th { background: #dfecf8; color: #053f76; text-align: left; } th, td { padding: .75mm 2mm; border-bottom: .5pt solid #c5d6e6; }
td[align=right], td[style*=right] { white-space: nowrap; }
code { font: 9pt Consolas, monospace; background: #eef4fa; padding: 0 1mm; }
"""


def main() -> None:
    body = markdown.markdown((DOCS / "WRITEUP.md").read_text(encoding="utf-8"), extensions=["tables"])
    html = f"<!doctype html><html lang='en'><meta charset='utf-8'><title>Which Circular Is In Force?</title><style>{CSS}</style><body>{body}</body></html>"
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content(html)
        page.pdf(path=str(DOCS / "WRITEUP.pdf"), prefer_css_page_size=True, print_background=True, tagged=True)
        browser.close()


if __name__ == "__main__":
    main()
