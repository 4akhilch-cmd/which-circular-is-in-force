"""Build the self-contained Vercel deployment folder `site/` and optionally serve it locally."""

from __future__ import annotations

import argparse
import functools
import json
import shutil
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from inforce.eval.demo_export import _ensure_page_image  # noqa: E402
from inforce.live_ask import ask_live  # noqa: E402
from inforce.models import Citation  # noqa: E402

MAX_BODY_BYTES = 4096
GENERIC_ERROR = "Something went wrong. Please try again."

VERCEL_CONFIG: dict[str, Any] = {
    "framework": None,
    "functions": {
        "api/ask.py": {
            "includeFiles": "{src,cache,synth_corpus}/**",
        }
    },
    "headers": [
        {
            "source": "/(.*)",
            "headers": [
                {
                    "key": "Content-Security-Policy",
                    "value": (
                        "default-src 'self'; "
                        "script-src 'self' 'unsafe-inline'; "
                        "style-src 'self' 'unsafe-inline'; "
                        "img-src 'self' data:; "
                        "connect-src 'self'; "
                        "font-src 'self'; "
                        "object-src 'none'; "
                        "base-uri 'self'; "
                        "frame-ancestors 'none'"
                    ),
                },
                {
                    "key": "X-Content-Type-Options",
                    "value": "nosniff",
                },
                {
                    "key": "Referrer-Policy",
                    "value": "strict-origin-when-cross-origin",
                },
            ],
        }
    ],
}


def _copy_demo_root(demo_dir: Path, out_dir: Path) -> None:
    if not demo_dir.is_dir():
        raise FileNotFoundError(f"Demo directory not found: {demo_dir}")
    for entry in sorted(demo_dir.iterdir()):
        if entry.name.startswith(".") or entry.name == "__pycache__":
            continue
        dst = out_dir / entry.name
        if entry.is_dir():
            shutil.copytree(
                entry,
                dst,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".*"),
            )
        elif entry.is_file():
            shutil.copy2(entry, dst)


def _render_all_corpus_assets(
    corpus_path: Path,
    corpus_dir: Path,
    assets_dir: Path,
) -> int:
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    pages = corpus.get("pages") or []
    corpus_pages = {p["page_id"]: p for p in pages}
    corpus_seed = int(corpus.get("meta", {}).get("seed", 42))
    assets_dir.mkdir(parents=True, exist_ok=True)

    rendered = 0
    for page in pages:
        page_id = str(page["page_id"])
        img_rel_src = page.get("image_path") or ""
        cit = Citation(
            circular_no=str(page.get("circular_no", "")),
            page_num=int(page.get("page_num", 1)),
            page_id=page_id,
            image_path=str(corpus_dir / img_rel_src) if img_rel_src else "",
        )
        rel = _ensure_page_image(cit, assets_dir, corpus_pages, corpus_seed)
        if rel:
            rendered += 1
    return rendered


def _copy_optional_rbi_demo(demo_dir: Path, out_dir: Path) -> None:
    """Explicitly copy demo/rbi.js and demo/assets/rbi/ when present."""
    rbi_js = demo_dir / "rbi.js"
    if rbi_js.is_file():
        shutil.copy2(rbi_js, out_dir / "rbi.js")
    rbi_assets = demo_dir / "assets" / "rbi"
    if rbi_assets.is_dir():
        shutil.copytree(
            rbi_assets,
            out_dir / "assets" / "rbi",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".*"),
        )


def build_site(
    out_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> Path:
    """Assemble the Vercel-ready `site/` directory without leaking extra repo files."""
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    target = Path(out_dir).resolve() if out_dir is not None else (root / "site")

    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    # 1. demo/* at site root
    _copy_demo_root(root / "demo", target)

    # 2. api/ask.py
    api_dst = target / "api" / "ask.py"
    api_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "api" / "ask.py", api_dst)

    # 3. src/inforce/
    shutil.copytree(
        root / "src" / "inforce",
        target / "src" / "inforce",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".*"),
    )

    # 4. cache/recorded_cache.json
    cache_dst = target / "cache" / "recorded_cache.json"
    cache_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "cache" / "recorded_cache.json", cache_dst)

    # 5. synth_corpus: the circular list, and the questions Patram's recorded answers belong to
    corpus_dst = target / "synth_corpus"
    corpus_dst.mkdir(parents=True, exist_ok=True)
    for name in ("corpus.json", "questions.json"):
        shutil.copy2(root / "synth_corpus" / name, corpus_dst / name)

    # 6. requirements.txt (pillow only)
    (target / "requirements.txt").write_text("pillow\n", encoding="utf-8")

    # 7. vercel.json
    (target / "vercel.json").write_text(
        json.dumps(VERCEL_CONFIG, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 8. Render/copy every corpus page image into site/assets/
    _render_all_corpus_assets(
        corpus_path=corpus_dst / "corpus.json",
        corpus_dir=root / "synth_corpus",
        assets_dir=target / "assets",
    )

    # 9. Copy optional real RBI demo bundle and scan assets when present
    _copy_optional_rbi_demo(root / "demo", target)

    return target


def _make_local_handler(site_dir: Path):
    class LocalSiteHandler(SimpleHTTPRequestHandler):
        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(encoded)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            if path != "/api/ask":
                self._send_json(404, {"error": "Not found."})
                return

            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                self._send_json(400, {"error": "Content-Length header is required."})
                return
            try:
                content_length = int(raw_len)
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header."})
                return

            if content_length <= 0:
                self._send_json(400, {"error": "Request body is required."})
                return
            if content_length > MAX_BODY_BYTES:
                self._send_json(400, {"error": "Request body is too large (limit 4 KB)."})
                return

            raw_body = self.rfile.read(content_length)
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "Request body must be valid JSON."})
                return

            if not isinstance(payload, dict):
                self._send_json(400, {"error": "Request body must be a JSON object."})
                return

            question = payload.get("question")
            as_of = payload.get("as_of")
            if not isinstance(question, str):
                self._send_json(400, {"error": "Field 'question' must be a string."})
                return
            if as_of is not None and not isinstance(as_of, str):
                self._send_json(400, {"error": "Field 'as_of' must be a string or null."})
                return

            try:
                result = ask_live(question, as_of=as_of, repo_root=site_dir)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except Exception:
                self._send_json(500, {"error": GENERIC_ERROR})
                return

            self._send_json(200, result)

    return functools.partial(LocalSiteHandler, directory=str(site_dir))


def serve_site(site_dir: Path, port: int, host: str = "127.0.0.1") -> None:
    """Serve `site_dir` and `/api/ask` locally over HTTP."""
    handler_cls = _make_local_handler(site_dir)
    server = ThreadingHTTPServer((host, port), handler_cls)
    print(f"Serving {site_dir} at http://{host}:{port}/ (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the Vercel site/ folder and optionally serve it locally."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "site",
        help="Destination folder for the built site (default: site/).",
    )
    parser.add_argument(
        "--serve",
        type=int,
        default=None,
        metavar="PORT",
        help="Build and serve the site locally on 127.0.0.1:PORT with /api/ask.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    site_dir = build_site(out_dir=args.out_dir, repo_root=REPO_ROOT)
    print(f"Built site in {site_dir}")
    if args.serve is not None:
        serve_site(site_dir, port=args.serve)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
