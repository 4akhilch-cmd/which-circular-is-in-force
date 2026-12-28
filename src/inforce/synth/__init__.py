"""Deterministic synthetic regulatory corpus generator."""

from inforce.synth.generator import generate_synthetic_corpus
from inforce.synth.questions import build_questions
from inforce.synth.render import render_page_image
from inforce.synth.templates import CHAIN_SPECS

__all__ = [
    "CHAIN_SPECS",
    "build_questions",
    "generate_synthetic_corpus",
    "render_page_image",
]
