"""Strict validation for user-uploaded T1/T2 image pairs.

Never trusts MIME types or file extensions, never uses client filenames as disk paths,
never writes uploaded images permanently, and rejects corrupt, animated, oversized,
out-of-bounds, non-RGB, or mismatched pairs before any model runs.
"""

from __future__ import annotations

from io import BytesIO
import re

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import tinycd_demo as td


ALLOWED_FORMATS = frozenset({"PNG", "JPEG"})
MAX_UPLOAD_FILE_BYTES = 16 * 1024 * 1024
MAX_UPLOAD_TOTAL_BYTES = 32 * 1024 * 1024
MAX_IMAGE_PIXELS = td.MAX_SCENE_SIZE * td.MAX_SCENE_SIZE
_TITLE_CLEAN_RE = re.compile(r"[\r\n\t\x00-\x1f]+")


class UploadValidationError(ValueError):
    """Structured client-facing upload validation error carrying HTTP status code."""

    def __init__(self, code: str, message_tr: str, *, status_code: int = 400):
        super().__init__(message_tr)
        self.code = code
        self.message_tr = message_tr
        self.status_code = status_code


def sanitize_upload_title(raw_title: str | None) -> str:
    if not raw_title:
        return "Yüklenen görüntü çifti"
    cleaned = _TITLE_CLEAN_RE.sub(" ", str(raw_title)).strip()
    if not cleaned:
        return "Yüklenen görüntü çifti"
    return cleaned[:80]


def decode_uploaded_rgb_image(payload: bytes, *, field_name: str) -> np.ndarray:
    """Validate and decode a single PNG or JPEG upload into a contiguous uint8 (H, W, 3) RGB array."""
    if not isinstance(payload, (bytes, bytearray)) or len(payload) == 0:
        raise UploadValidationError(
            "upload_empty",
            f"{field_name} görüntüsü boş.",
            status_code=400,
        )
    if len(payload) > MAX_UPLOAD_FILE_BYTES:
        raise UploadValidationError(
            "upload_too_large",
            f"{field_name} dosyası tek dosya boyut sınırını ({MAX_UPLOAD_FILE_BYTES // (1024 * 1024)} MB) aşıyor.",
            status_code=413,
        )

    buf = BytesIO(payload)
    try:
        with Image.open(buf) as raw:
            fmt = (raw.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise UploadValidationError(
                    "upload_invalid_format",
                    f"{field_name} yalnızca gerçek PNG veya JPEG biçiminde olmalıdır.",
                    status_code=400,
                )
            if bool(getattr(raw, "is_animated", False)) or int(getattr(raw, "n_frames", 1)) > 1:
                raise UploadValidationError(
                    "upload_animated_not_supported",
                    f"{field_name} animasyonlu veya çok kareli görüntü olamaz.",
                    status_code=400,
                )
            raw_w, raw_h = raw.size
            if raw_w <= 0 or raw_h <= 0 or (raw_w * raw_h) > MAX_IMAGE_PIXELS:
                raise UploadValidationError(
                    "upload_dimensions_out_of_range",
                    f"{field_name} piksel boyutu desteklenen [{td.MIN_SCENE_SIZE}, {td.MAX_SCENE_SIZE}] aralığını aşıyor.",
                    status_code=400,
                )
            if not (td.MIN_SCENE_SIZE <= raw_w <= td.MAX_SCENE_SIZE and td.MIN_SCENE_SIZE <= raw_h <= td.MAX_SCENE_SIZE):
                raise UploadValidationError(
                    "upload_dimensions_out_of_range",
                    f"{field_name} boyutları ({raw_w}x{raw_h}) [{td.MIN_SCENE_SIZE}, {td.MAX_SCENE_SIZE}] piksel aralığında olmalıdır.",
                    status_code=400,
                )

            raw.load()
            oriented = ImageOps.exif_transpose(raw)
            try:
                w, h = oriented.size
                if not (td.MIN_SCENE_SIZE <= w <= td.MAX_SCENE_SIZE and td.MIN_SCENE_SIZE <= h <= td.MAX_SCENE_SIZE):
                    raise UploadValidationError(
                        "upload_dimensions_out_of_range",
                        f"{field_name} boyutları ({w}x{h}) [{td.MIN_SCENE_SIZE}, {td.MAX_SCENE_SIZE}] piksel aralığında olmalıdır.",
                        status_code=400,
                    )
                if oriented.mode == "RGB":
                    arr = np.asarray(oriented, dtype=np.uint8)
                elif oriented.mode == "RGBA":
                    rgba = np.asarray(oriented, dtype=np.uint8)
                    if int(rgba[:, :, 3].min()) < 255:
                        raise UploadValidationError(
                            "upload_invalid_channels",
                            f"{field_name} şeffaf alfa kanalı içeriyor; düz 3 kanallı RGB PNG/JPEG yükleyin.",
                            status_code=400,
                        )
                    arr = rgba[:, :, :3]
                else:
                    raise UploadValidationError(
                        "upload_invalid_channels",
                        f"{field_name} 3 kanallı RGB olmalıdır (algılanan mod: {oriented.mode}).",
                        status_code=400,
                    )
                return np.ascontiguousarray(arr, dtype=np.uint8)
            finally:
                if oriented is not raw:
                    oriented.close()
    except UploadValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise UploadValidationError(
            "upload_corrupt_image",
            f"{field_name} geçerli bir PNG veya JPEG görüntüsü olarak açılamadı.",
            status_code=400,
        ) from exc
    finally:
        buf.close()


def validate_uploaded_pair(
    t1_bytes: bytes,
    t2_bytes: bytes,
    *,
    title: str | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Validate two uploaded PNG/JPEG images as a same-size aligned RGB pair."""
    total_bytes = len(t1_bytes or b"") + len(t2_bytes or b"")
    if total_bytes > MAX_UPLOAD_TOTAL_BYTES:
        raise UploadValidationError(
            "upload_payload_too_large",
            f"Toplam yükleme boyutu sınırı ({MAX_UPLOAD_TOTAL_BYTES // (1024 * 1024)} MB) aşıldı.",
            status_code=413,
        )
    before = decode_uploaded_rgb_image(t1_bytes, field_name="T1 (önce)")
    after = decode_uploaded_rgb_image(t2_bytes, field_name="T2 (sonra)")
    if before.shape != after.shape:
        raise UploadValidationError(
            "upload_size_mismatch",
            f"T1 ({before.shape[1]}x{before.shape[0]}) ve T2 ({after.shape[1]}x{after.shape[0]}) boyutları birebir eşleşmelidir.",
            status_code=400,
        )
    return before, after, sanitize_upload_title(title)
