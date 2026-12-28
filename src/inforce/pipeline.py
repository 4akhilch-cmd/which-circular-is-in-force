"""General document ingestion and question-answering pipeline for user folders."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from inforce.answer.base import Answerer, extract_as_of_date
from inforce.answer.stepped import MAX_PAGES, SteppedPatramAnswerer
from inforce.hindi import to_english_query
from inforce.links.chain import SupersessionChain, build_chain_from_pages
from inforce.models import CircularMeta, PageText, RetrievalHit, SupersessionLink, UnresolvedReference
from inforce.readers.base import Reader
from inforce.retrieve.chunkers import PageInput, get_chunker
from inforce.retrieve.retriever import CircularRetriever

DEFAULT_INDEX_PATH = Path(".inforce_index.json")
MAX_PAGE_PIXELS = 2200  # longest side of a page picture, so a poster-sized scan still fits on the GPU
IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"})
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]{3}")
_PAGE_SUFFIX_RE = re.compile(r"^(?P<stem>.+?)[_\-\s]p(?:age)?[_\-\s]?(?P<num>\d+)$", re.IGNORECASE)


def _natural_key(text: str) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def _render_pdf_pages(pdf_path: Path, out_dir: Path, doc_id: str) -> list[dict[str, Any]]:
    """Render PDF pages to PNG if a PDF renderer is installed, else return PDF specs for pypdf."""
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]

        doc = pdfium.PdfDocument(str(pdf_path))
        pages: list[dict[str, Any]] = []
        for idx in range(len(doc)):
            page = doc[idx]
            pil_img = page.render(scale=min(2.0, MAX_PAGE_PIXELS / max(page.get_size()))).to_pil()
            img_path = out_dir / f"{doc_id}_p{idx + 1:02d}.png"
            pil_img.save(img_path, format="PNG")
            pages.append({
                "page_id": f"{doc_id}_p{idx + 1:02d}",
                "page_num": idx + 1,
                "image_path": str(img_path),
                "pdf_path": str(pdf_path),
                "page_index": idx,
                "source_file": str(pdf_path),
            })
        return pages
    except ImportError:
        pass

    try:
        import fitz  # type: ignore[import-not-found]

        doc = fitz.open(str(pdf_path))
        pages = []
        for idx, page in enumerate(doc):
            pix = page.get_pixmap(dpi=150)
            img_path = out_dir / f"{doc_id}_p{idx + 1:02d}.png"
            pix.save(str(img_path))
            pages.append({
                "page_id": f"{doc_id}_p{idx + 1:02d}",
                "page_num": idx + 1,
                "image_path": str(img_path),
                "pdf_path": str(pdf_path),
                "page_index": idx,
                "source_file": str(pdf_path),
            })
        return pages
    except ImportError:
        pass

    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        return [
            {
                "page_id": f"{doc_id}_p{idx + 1:02d}",
                "page_num": idx + 1,
                "image_path": "",
                "pdf_path": str(pdf_path),
                "page_index": idx,
                "source_file": str(pdf_path),
            }
            for idx in range(len(reader.pages))
        ]
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot read PDF '{pdf_path.name}': install pypdfium2/pymupdf for page rendering "
            "or `pip install -e .[pdf]` for embedded text extraction."
        ) from exc


def discover_documents(
    folder: str | Path,
    rendered_dir: Path,
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Discover PDFs and page images in `folder`, grouping multi-page images into documents."""
    root = Path(folder)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Input folder not found: {root}")

    docs: list[tuple[str, list[dict[str, Any]]]] = []
    img_groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)

    all_files = sorted(
        (p for p in root.rglob("*") if p.is_file()),
        key=lambda p: _natural_key(str(p.relative_to(root))),
    )
    for path in all_files:
        ext = path.suffix.lower()
        rel = path.relative_to(root)
        if ext == ".pdf":
            doc_id = rel.with_suffix("").as_posix().replace("/", "__")
            try:
                docs.append((doc_id, _render_pdf_pages(path, rendered_dir, doc_id)))
            except Exception as exc:  # one unreadable file should not stop the rest
                print(f"[SKIPPED] Could not open {rel}: {exc}")
        elif ext in IMAGE_EXTS:
            if len(rel.parts) > 1:
                group_id = "__".join(rel.parts[:-1])
                m = _PAGE_SUFFIX_RE.match(path.stem)
                pnum = int(m.group("num")) if m else len(img_groups[group_id]) + 1
                img_groups[group_id].append((pnum, path))
            else:
                m = _PAGE_SUFFIX_RE.match(path.stem)
                if m:
                    img_groups[m.group("stem")].append((int(m.group("num")), path))
                else:
                    img_groups[path.stem].append((1, path))

    for group_id in sorted(img_groups.keys(), key=_natural_key):
        items = sorted(img_groups[group_id], key=lambda pair: (pair[0], _natural_key(pair[1].name)))
        page_specs = [
            {
                "page_id": f"{group_id}_p{idx:02d}",
                "page_num": idx,
                "image_path": str(img_path.resolve()),
                "source_file": str(img_path.resolve()),
            }
            for idx, (_, img_path) in enumerate(items, start=1)
        ]
        docs.append((group_id, page_specs))

    if not docs:
        raise ValueError(f"No readable PDF or image files found in {root}")
    return docs


def _serialize_chain(chain: SupersessionChain) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for cno, meta in sorted(chain.circulars.items()):
        out.append({
            "circular_no": cno,
            "issue_date": meta.issue_date.isoformat() if meta.issue_date else None,
            "title": meta.title,
            "pages": list(meta.pages),
            "links": [
                {
                    "source_circular": l.source_circular,
                    "target_circular": l.target_circular,
                    "relation": l.relation,
                    "raw_reference": l.raw_reference,
                }
                for l in meta.links
            ],
            "unresolved_refs": [
                {
                    "source_circular": u.source_circular,
                    "relation": u.relation,
                    "raw_reference": u.raw_reference,
                }
                for u in meta.unresolved_refs
            ],
        })
    return out


def _deserialize_chain(raw_list: list[dict[str, Any]]) -> SupersessionChain:
    metas: list[CircularMeta] = []
    for item in raw_list:
        d = date.fromisoformat(item["issue_date"]) if item.get("issue_date") else None
        links = tuple(SupersessionLink(**l) for l in item.get("links", []))
        urefs = tuple(UnresolvedReference(**u) for u in item.get("unresolved_refs", []))
        metas.append(
            CircularMeta(
                circular_no=item["circular_no"],
                issue_date=d,
                title=item.get("title", ""),
                pages=tuple(item.get("pages", ())),
                links=links,
                unresolved_refs=urefs,
            )
        )
    return SupersessionChain(metas)


def ingest_folder(
    folder: str | Path,
    reader: Reader,
    index_path: str | Path = DEFAULT_INDEX_PATH,
) -> dict[str, Any]:
    """Read a folder of PDFs/page images, build supersession links, and persist the index."""
    idx_file = Path(index_path)
    rendered_dir = idx_file.parent / f"{idx_file.stem}_pages"
    docs = discover_documents(folder, rendered_dir=rendered_dir)

    pages_by_doc: dict[str, list[PageText]] = {}
    spec_by_pid: dict[str, dict[str, Any]] = {}
    for doc_id, page_specs in docs:
        pt_list: list[PageText] = []
        for spec in page_specs:
            kwargs: dict[str, Any] = {"page_id": spec["page_id"]}
            if "pdf_path" in spec:
                kwargs["pdf_path"] = spec["pdf_path"]
                kwargs["page_index"] = spec["page_index"]
            source = spec["image_path"] or spec.get("pdf_path", "")
            pt = reader.read(source, **kwargs)
            pt_list.append(pt)
            spec_by_pid[spec["page_id"]] = spec
        pages_by_doc[doc_id] = pt_list

    chain, doc_to_cno = build_chain_from_pages(pages_by_doc)
    page_records: list[dict[str, Any]] = []
    for doc_id, pt_list in pages_by_doc.items():
        cno = doc_to_cno[doc_id]
        title = chain.circulars[cno].title if cno in chain.circulars else ""
        for pt in pt_list:
            spec = spec_by_pid[pt.page_id]
            page_records.append({
                "doc_id": doc_id,
                "circular_no": cno,
                "page_id": pt.page_id,
                "page_num": spec["page_num"],
                "text": pt.text,
                "image_path": spec["image_path"],
                "source_file": spec["source_file"],
                "title": title,
            })

    payload = {
        "meta": {
            "source_folder": str(Path(folder).resolve()),
            "reader": reader.name,
            "num_documents": len(docs),
            "num_pages": len(page_records),
        },
        "pages": page_records,
        "chain": _serialize_chain(chain),
    }
    idx_file.parent.mkdir(parents=True, exist_ok=True)
    idx_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def load_index(
    index_path: str | Path = DEFAULT_INDEX_PATH,
) -> tuple[SupersessionChain, dict[str, list[PageInput]], list[PageInput], dict[str, Any]]:
    """Load a persisted ingest index JSON file."""
    raw = json.loads(Path(index_path).read_text(encoding="utf-8"))
    chain = _deserialize_chain(raw.get("chain", []))
    pages_by_cno: dict[str, list[PageInput]] = defaultdict(list)
    all_pages: list[PageInput] = []
    for rec in raw.get("pages", []):
        inp = PageInput(
            circular_no=rec["circular_no"],
            page_id=rec["page_id"],
            page_num=int(rec["page_num"]),
            text=rec["text"],
            image_path=rec.get("image_path", ""),
            title=rec.get("title", ""),
        )
        pages_by_cno[inp.circular_no].append(inp)
        all_pages.append(inp)
    return chain, pages_by_cno, all_pages, raw.get("meta", {})


def ask_index(
    question: str,
    index_path: str | Path = DEFAULT_INDEX_PATH,
    answerer: Answerer | None = None,
    as_of: date | None = None,
    chunker_name: str = "page",
    top_k: int = 5,
    filter_superseded: bool = True,
) -> dict[str, Any]:
    """Answer a question over an ingested folder index, reporting replacement status."""
    chain, pages_by_cno, all_pages, _ = load_index(index_path)
    files = {r["page_id"]: Path(r.get("source_file", "")).name for r in json.loads(Path(index_path).read_text(encoding="utf-8"))["pages"]}
    chunks = get_chunker(chunker_name).chunk(all_pages)
    retriever = CircularRetriever(chunks=chunks, chain=chain)
    ans_engine = answerer if answerer is not None else SteppedPatramAnswerer()

    english, language = to_english_query(question)
    effective_as_of = as_of or extract_as_of_date(english) or extract_as_of_date(question)
    # Keep the original words too, so a Hindi question also finds Hindi pages.
    hits = retriever.search(
        query=question if language == "en" else f"{english} {question}",
        top_k=top_k,
        as_of=effective_as_of,
        filter_superseded=filter_superseded,
    )
    if not hits:
        # Keyword search cannot match across languages, so show Patram the first pages in the other one.
        other = [c for c in chunks if bool(_DEVANAGARI_RE.search(c.text)) == (language == "en")]
        hits = [RetrievalHit(chunk=c, score=0.0) for c in other[:MAX_PAGES]]
    hindi_pages = bool(hits) and _DEVANAGARI_RE.search(hits[0].chunk.text) is not None
    res = ans_engine.answer(
        question=question if hindi_pages else english,
        hits=hits,
        chain=chain,
        as_of=effective_as_of,
        pages_by_circular=pages_by_cno,
    )

    cited_doc = res.citations[0].circular_no if res.citations else None
    cited_page = res.citations[0].page_num if res.citations else None
    cited_image = res.citations[0].image_path if res.citations else ""
    newer_docs: list[dict[str, str]] = []
    replaced_by_newer = False
    if cited_doc:
        for link in chain.successors(cited_doc, as_of=None):
            meta = chain.circulars.get(link.source_circular)
            newer_docs.append({
                "circular_no": link.source_circular,
                "relation": link.relation,
                "issue_date": meta.issue_date.isoformat() if (meta and meta.issue_date) else "",
            })
            if link.relation in {"supersedes", "repeals"}:
                replaced_by_newer = True

    return {
        "question": question,
        "answer": res.answer,
        "is_not_found": res.is_not_found,
        "cited_document": cited_doc,
        "cited_page": cited_page,
        "cited_image": cited_image,
        "cited_file": files.get(res.citations[0].page_id, "") if res.citations else "",
        "citations": [c.format() for c in res.citations],
        "status": chain.status(cited_doc, as_of=effective_as_of) if cited_doc else "not_found",
        "replaced_by_newer": replaced_by_newer,
        "newer_documents": newer_docs,
        "replaced_value": res.replaced_value,
        "chain_uncertain": res.chain_uncertain,
        "uncertainty_note": res.uncertainty_note,
        "answerer": ans_engine.name,
    }
