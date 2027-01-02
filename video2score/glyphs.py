"""Frozen glyph templates and font widths: templates used for measure numbers, frets, time signatures, tuplet digits, tuning letters, and the capo label are pre-rendered into resources/glyphs.npz.

These templates were originally rendered at runtime from local system fonts (Times, Cambria, Segoe UI, ...), causing recognition accuracy to vary across machines (especially macOS) when fonts are missing.
Pre-storing them ensures every machine uses the exact same template set for consistent results. Run `python -m video2score glyphs` on a Windows machine with all required fonts installed to regenerate it;
if the file is missing, callers fall back to rendering from local fonts as before.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from video2score.paths import RESOURCES

GLYPHS = RESOURCES / "glyphs.npz"


@lru_cache(maxsize=1)
def _frozen() -> dict[str, np.ndarray] | None:
    if not GLYPHS.is_file():
        return None
    with np.load(GLYPHS, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def frozen_bank(name: str, numeric: bool = False) -> tuple | None:
    """Load a saved template bank as ((label, image), ...); return None if the file or bank is missing."""
    data = _frozen()
    if data is None or f"{name}_labels" not in data:
        return None
    labels = data[f"{name}_labels"]
    glyphs = data[f"{name}_glyphs"]
    return tuple((int(label) if numeric else str(label), glyphs[index].copy()) for index, label in enumerate(labels))


def build() -> dict[str, int]:
    """Render every template bank using local system fonts and write them to glyphs.npz; return the count per bank."""
    from video2score.marks import _capo_bank_from_fonts, _letter_bank_from_fonts
    from video2score.ocr import _generic_bank_from_fonts
    from video2score.rhythm import _tuplet_bank_from_fonts
    from video2score.tab import _tab_bank_from_fonts
    from video2score.tabrhythm import _signature_bank_from_fonts

    banks = {
        "generic": _generic_bank_from_fonts(),
        "tab": _tab_bank_from_fonts(),
        "tuplet": _tuplet_bank_from_fonts(),
        "signature": _signature_bank_from_fonts(),
        "letters": _letter_bank_from_fonts(),
        "capo": _capo_bank_from_fonts(),
    }
    arrays: dict[str, np.ndarray] = {}
    for name, bank in banks.items():
        arrays[f"{name}_labels"] = np.array([str(label) for label, _glyph in bank])
        arrays[f"{name}_glyphs"] = np.stack([glyph for _label, glyph in bank])
    RESOURCES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(GLYPHS, **arrays)
    _frozen.cache_clear()
    # Also persist font widths used for PDF engraving (measured from local fonts by engrave.font_widths).
    from video2score.engrave import FONT_WIDTHS, font_widths

    FONT_WIDTHS.write_text(json.dumps(font_widths(), indent=1) + "\n", encoding="utf-8")
    return {name: len(bank) for name, bank in banks.items()}
