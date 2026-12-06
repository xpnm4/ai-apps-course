"""Перевірка й підготовка зображення перед надсиланням моделі.

Про модель модуль не знає: повертає байти, mime і розміри до/після.
Що вирішив:
* порожній файл - 400, більший за UPLOAD_MAX_MB - 413, завеликий у
  пікселях (IMAGE_MAX_MEGAPIXELS) - 413, не зображення - 415;
* приймаю тільки PNG, JPEG, WEBP;
* орієнтацію з EXIF враховую (фото з телефона часто "лежить на боці");
* коротка сторона менша за IMAGE_MIN_SIDE - 422, просимо перезняти:
  на такому знімку цифр не розібрати, а токени все одно витратяться;
* зменшую до IMAGE_MAX_SIDE за довшою стороною, надсилаю PNG (без втрат,
  дрібні цифри не "пливуть") або JPEG - IMAGE_FORMAT;
* рахую різкість (дисперсія після виділення країв) - щоб було видно,
  наскільки знімок розмитий; чи відправляти через неї на перевірку,
  вирішує extraction.py.
"""

import io
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from PIL import Image, ImageFilter, ImageOps, ImageStat, UnidentifiedImageError

load_dotenv()

UPLOAD_MAX_BYTES = int(float(os.getenv("UPLOAD_MAX_MB", "10")) * 1024 * 1024)
IMAGE_MAX_SIDE = int(os.getenv("IMAGE_MAX_SIDE", "1600"))
IMAGE_MIN_SIDE = int(os.getenv("IMAGE_MIN_SIDE", "300"))
IMAGE_MAX_MEGAPIXELS = float(os.getenv("IMAGE_MAX_MEGAPIXELS", "40"))
IMAGE_FORMAT = os.getenv("IMAGE_FORMAT", "png").lower()
IMAGE_JPEG_QUALITY = int(os.getenv("IMAGE_JPEG_QUALITY", "90"))

ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}

# Pillow сам кидає DecompressionBombError на зображеннях, удвічі більших
# за цю межу; ще більші я відсікаю нижче своєю перевіркою
Image.MAX_IMAGE_PIXELS = int(IMAGE_MAX_MEGAPIXELS * 1_000_000)


class ImageError(Exception):
    """Файл не можна віддати моделі. Повідомлення - для користувача."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message = message
        self.status = status


@dataclass
class PreparedImage:
    data: bytes
    mime: str
    original: dict
    sent: dict
    sharpness: float | None = None


def _sharpness(img: Image.Image) -> float:
    gray = img.convert("L")
    gray.thumbnail((800, 800))
    edges = gray.filter(ImageFilter.FIND_EDGES)
    return round(ImageStat.Stat(edges).var[0], 1)


def _to_rgb(img: Image.Image) -> Image.Image:
    # прозорий фон PNG при convert("RGB") став би чорним - кладу на білий
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, "white")
        bg.paste(img, mask=img.split()[-1])
        return bg
    if img.mode not in ("RGB", "L"):
        return img.convert("RGB")
    return img


def prepare(content: bytes) -> PreparedImage:
    if not content:
        raise ImageError("Файл порожній — виберіть зображення рахунку.", 400)
    if len(content) > UPLOAD_MAX_BYTES:
        raise ImageError(f"Файл завеликий: більше {UPLOAD_MAX_BYTES // (1024 * 1024)} МБ.", 413)

    try:
        with Image.open(io.BytesIO(content)) as probe:
            fmt = probe.format
            probe.verify()
        img = Image.open(io.BytesIO(content))
        if img.width * img.height > Image.MAX_IMAGE_PIXELS:
            raise Image.DecompressionBombError("забагато пікселів")
        img.load()
    except Image.DecompressionBombError as e:
        raise ImageError(f"Зображення завелике: більше {IMAGE_MAX_MEGAPIXELS:g} мегапікселів.", 413) from e
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as e:
        raise ImageError("Файл не є зображенням або пошкоджений. Підходять PNG, JPEG, WEBP.", 415) from e

    if fmt not in ALLOWED_FORMATS:
        raise ImageError(f"Формат {fmt} не підтримується. Підходять PNG, JPEG, WEBP.", 415)

    original = {"width": img.width, "height": img.height, "bytes": len(content), "format": fmt}
    img = ImageOps.exif_transpose(img)
    if min(img.size) < IMAGE_MIN_SIDE:
        raise ImageError(
            f"Знімок замалий ({img.width}×{img.height}): цифр не розібрати. "
            f"Перезніміть ближче, щоб коротка сторона була від {IMAGE_MIN_SIDE} пікселів.", 422)

    img = _to_rgb(img)
    sharpness = _sharpness(img)
    img.thumbnail((IMAGE_MAX_SIDE, IMAGE_MAX_SIDE), Image.LANCZOS)

    buf = io.BytesIO()
    if IMAGE_FORMAT == "jpeg":
        img.convert("RGB").save(buf, "JPEG", quality=IMAGE_JPEG_QUALITY)
        mime, out_fmt = "image/jpeg", "JPEG"
    else:
        img.save(buf, "PNG", optimize=True)
        mime, out_fmt = "image/png", "PNG"
    data = buf.getvalue()
    sent = {"width": img.width, "height": img.height, "bytes": len(data), "format": out_fmt}
    return PreparedImage(data=data, mime=mime, original=original, sent=sent, sharpness=sharpness)
