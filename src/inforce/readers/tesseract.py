"""Tesseract OCR page reader with fair preprocessing and lazy pytesseract import."""

from __future__ import annotations

from typing import Any

from PIL import Image, ImageOps

from inforce.models import PageText
from inforce.readers.base import PageImageInput, Reader, load_pil_image, resolve_page_id


def _otsu_threshold(gray: Image.Image) -> int:
    """Compute a global Otsu binarization threshold from a grayscale histogram."""
    hist = gray.histogram()
    total = sum(hist)
    if total == 0:
        return 128

    sum_all = sum(i * h for i, h in enumerate(hist))
    sum_bg = 0
    weight_bg = 0
    best_var = -1.0
    best_thresh = 128

    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_all - sum_bg) / weight_fg
        var_between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var_between > best_var:
            best_var = var_between
            best_thresh = t
    return best_thresh


def _projection_energy(mask: Image.Image, angle: float) -> float:
    """Score horizontal text-line sharpness after rotating a binary mask by `angle`."""
    rot = mask.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
    w, h = rot.size
    data = rot.tobytes()
    energy = 0.0
    for r in range(h):
        row_sum = sum(data[r * w : (r + 1) * w])
        energy += float(row_sum) * float(row_sum)
    return energy


def estimate_skew_angle(gray: Image.Image, max_angle: float = 4.0) -> float:
    """Estimate the deskew rotation angle (degrees) via horizontal projection variance."""
    if max_angle <= 0.0:
        return 0.0

    # Downsample for fast CPU projection-profile search and crop edge borders
    w, h = gray.size
    scale = min(1.0, 320.0 / max(w, 1))
    small = (
        gray.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.Resampling.BILINEAR)
        if scale < 1.0
        else gray
    )
    sw, sh = small.size
    mx, my = int(sw * 0.05), int(sh * 0.05)
    if sw - 2 * mx >= 24 and sh - 2 * my >= 24:
        small = small.crop((mx, my, sw - mx, sh - my))

    thresh = _otsu_threshold(small)
    mask = small.point(lambda p: 255 if p < thresh else 0, mode="L")
    if mask.getbbox() is None:
        return 0.0

    # Coarse search (0.5 deg steps)
    best_angle = 0.0
    best_energy = _projection_energy(mask, 0.0)
    steps = int(round(max_angle / 0.5))
    for k in range(-steps, steps + 1):
        if k == 0:
            continue
        ang = k * 0.5
        energy = _projection_energy(mask, ang)
        if energy > best_energy:
            best_energy = energy
            best_angle = ang

    # Fine refinement around best coarse angle (0.15 deg steps)
    center = best_angle
    for k in range(-4, 5):
        ang = max(-max_angle, min(max_angle, round(center + k * 0.15, 2)))
        energy = _projection_energy(mask, ang)
        if energy > best_energy:
            best_energy = energy
            best_angle = ang

    return round(best_angle, 2)


def preprocess_image(
    image: Image.Image,
    upscale: float = 2.0,
    deskew: bool = True,
    max_skew_angle: float = 4.0,
) -> tuple[Image.Image, float]:
    """Preprocess a page image for fair Tesseract OCR: grayscale, autocontrast, upscale, deskew."""
    gray = ImageOps.grayscale(image)
    gray = ImageOps.autocontrast(gray, cutoff=1)

    angle = estimate_skew_angle(gray, max_angle=max_skew_angle) if deskew else 0.0

    if upscale > 1.0:
        new_size = (int(round(gray.width * upscale)), int(round(gray.height * upscale)))
        gray = gray.resize(new_size, Image.Resampling.LANCZOS)

    if deskew and abs(angle) >= 0.2:
        gray = gray.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
        gray = ImageOps.autocontrast(gray, cutoff=0)

    return gray, angle


class TesseractReader(Reader):
    """Reads page images using local Tesseract OCR with image preprocessing."""

    def __init__(
        self,
        lang: str = "eng",
        config: str = "--psm 6",
        preprocess: bool = True,
        upscale: float = 2.0,
        deskew: bool = True,
        max_skew_angle: float = 4.0,
    ) -> None:
        self.lang = lang
        self.config = config
        self.preprocess = preprocess
        self.upscale = upscale
        self.deskew = deskew
        self.max_skew_angle = max_skew_angle
        self.name = "tesseract"
        self.mode = "ocr"

    def read(self, page_image: PageImageInput, **kwargs: Any) -> PageText:
        try:
            import pytesseract
        except ImportError as exc:
            raise RuntimeError(
                "TesseractReader requires pytesseract: pip install -e .[tesseract]"
            ) from exc

        image = load_pil_image(page_image)
        page_id = resolve_page_id(page_image, kwargs.get("page_id"))
        deskew_angle = 0.0
        if self.preprocess:
            image, deskew_angle = preprocess_image(
                image,
                upscale=self.upscale,
                deskew=self.deskew,
                max_skew_angle=self.max_skew_angle,
            )

        text = pytesseract.image_to_string(image, lang=self.lang, config=self.config)
        return PageText(
            page_id=page_id,
            text=text.strip(),
            reader_name=self.name,
            mode=self.mode,
            metadata={
                "lang": self.lang,
                "config": self.config,
                "preprocessed": self.preprocess,
                "upscale": self.upscale if self.preprocess else 1.0,
                "deskew_angle": deskew_angle,
            },
        )
