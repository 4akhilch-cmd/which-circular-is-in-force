"""Tests for DoclingReader, FixedSize/ElementAware chunkers, and BM25 + bge-m3 RRF."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from inforce.links.chain import SupersessionChain
from inforce.models import CircularMeta
from inforce.readers.base import ModelLoadError
from inforce.readers.cached import CachedReader, CacheStore
from inforce.readers.docling import DoclingReader
from inforce.retrieve.chunkers import PageInput, get_chunker
from inforce.retrieve.dense import DEFAULT_DENSE_MODEL, DenseIndex
from inforce.retrieve.element_chunker import ElementAwareChunker, FixedSizeChunker
from inforce.retrieve.retriever import CircularRetriever, reciprocal_rank_fusion


class _StubDoclingConverter:
    def __init__(self, markdown_out: str) -> None:
        self.markdown_out = markdown_out
        self.calls: list[str] = []

    def convert(self, path: str):
        self.calls.append(path)
        return SimpleNamespace(document=SimpleNamespace(export_to_markdown=lambda: self.markdown_out))


def test_docling_reader_stub_caching_and_missing_dependency(tmp_path: Path) -> None:
    img_path = tmp_path / "page1.png"
    Image.new("RGB", (100, 120), color=(255, 255, 255)).save(img_path)

    stub = _StubDoclingConverter("# Heading\n| Item | Limit |\n| --- | --- |\n| Cash | 50,000 |")
    reader = DoclingReader(converter=stub)
    pt = reader.read(img_path, page_id="doc1_p01")
    assert pt.reader_name == "docling" and pt.mode == "markdown"
    assert "50,000" in pt.text and len(stub.calls) == 1

    # Also handles in-memory PIL image
    pt_pil = reader.read(Image.new("RGB", (60, 60)), page_id="doc1_p02")
    assert pt_pil.page_id == "doc1_p02" and len(stub.calls) == 2

    # Cached per page via CacheStore
    store = CacheStore()
    store.put(pt)
    cached = CachedReader(store, "docling").read(img_path, page_id="doc1_p01")
    assert cached.text == pt.text

    # Missing optional docling raises ModelLoadError (never silently simulates)
    missing_reader = DoclingReader()
    with pytest.raises(ModelLoadError, match="docling"):
        missing_reader.load()


def test_fixed_and_element_aware_chunkers_carry_table_title_and_headers() -> None:
    big_table = "\n".join([
        "# Fee Circular",
        "Table 1: Transaction Fee Schedule",
        "| Tier | Channel | Fee |",
        "| --- | --- | --- |",
        "| T1 | UPI | INR 0 |",
        "| T2 | IMPS | INR 5 |",
        "| T3 | NEFT | INR 10 |",
        "| T4 | RTGS | INR 25 |",
    ])
    page = PageInput("DOC/1", "doc1_p1", 1, big_table, title="Payment Fees")

    # Fixed chunker with overlap
    fix_chunks = FixedSizeChunker(chunk_chars=90, overlap_chars=20).chunk([page])
    assert len(fix_chunks) >= 2
    assert all(c.chunk_type == "fixed" for c in fix_chunks)
    assert isinstance(get_chunker("fixed"), FixedSizeChunker)
    assert isinstance(get_chunker("element"), ElementAwareChunker)

    # Element-aware chunker splits large table while repeating title & headers on every chunk
    el_chunks = ElementAwareChunker(max_table_rows=2).chunk([page])
    tbl_chunks = [c for c in el_chunks if c.chunk_type == "table"]
    assert len(tbl_chunks) == 2
    for chunk in tbl_chunks:
        assert "Table 1: Transaction Fee Schedule" in chunk.text
        assert "Table Headers: Tier, Channel, Fee" in chunk.text
        assert "| Tier | Channel | Fee |" in chunk.text

    # HTML table normalization
    html_page = PageInput("DOC/2", "doc2_p1", 1, "<h2>Limits</h2><table><tr><th>Type</th><th>Cap</th></tr><tr><td>Gold</td><td>90%</td></tr></table>", title="Gold Loans")
    html_tbls = [c for c in ElementAwareChunker().chunk([html_page]) if c.chunk_type == "table"]
    assert len(html_tbls) == 1
    assert "Table Headers: Type, Cap" in html_tbls[0].text and "90%" in html_tbls[0].text


def test_bm25_plus_dense_bge_m3_rrf_cross_lingual() -> None:
    assert DEFAULT_DENSE_MODEL == "BAAI/bge-m3"
    fused = reciprocal_rank_fusion([[5.0, 1.0, 0.0], [0.1, 0.9, 0.2]], k=60)
    assert fused[0] > fused[2] and fused[1] > fused[2]

    # Cross-lingual Hindi query over English pages: BM25 scores 0.0, dense RRF retrieves right doc!
    pages = [
        PageInput("doc_wallet", "w_p1", 1, "Digital wallet transaction limit is INR 75,000."),
        PageInput("doc_rural", "r_p1", 1, "Rural branch overnight cash limit is INR 24 lakh."),
    ]
    chunks = get_chunker("page").chunk(pages)
    chain = SupersessionChain([CircularMeta("doc_wallet", None, "", ("w_p1",)), CircularMeta("doc_rural", None, "", ("r_p1",))])

    def toy_multilingual_encoder(texts: list[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for t in texts:
            low = t.lower()
            is_wallet = float("wallet" in low or "वॉलेट" in low)
            is_rural = float("rural" in low or "ग्रामीण" in low)
            vecs.append([is_wallet, is_rural, 0.05])
        return vecs

    d_idx = DenseIndex([c.text for c in chunks], encoder=toy_multilingual_encoder)
    retriever = CircularRetriever(chunks=chunks, chain=chain, use_dense=True, dense_index=d_idx)
    hits = retriever.search("डिजिटल वॉलेट सीमा क्या है?", top_k=2, filter_superseded=False)
    assert hits and hits[0].chunk.circular_no == "doc_wallet"
