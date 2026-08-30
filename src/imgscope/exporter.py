"""書き出し（仕様書 §2.6）。

非破壊の原則をここで担保する:
  - 既存ファイルを上書きしない。衝突したら自動で連番を付ける。
  - 元ファイルと同じパスへは絶対に書かない。
  - ファイル名は最も厳しい Windows の制約に合わせてサニタイズする。
"""

from __future__ import annotations

import contextlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

# 拡張子 -> Pillow の形式名
FORMAT_BY_SUFFIX: dict[str, str] = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".webp": "WEBP",
}

# 書き出しで選べる形式（表示名 -> 既定の拡張子）
EXPORT_FORMATS: dict[str, str] = {
    "PNG": ".png",
    "JPEG": ".jpg",
    "BMP": ".bmp",
    "TIFF": ".tif",
    "WEBP": ".webp",
}

QUALITY_FORMATS = frozenset({"JPEG", "WEBP"})
DEFAULT_QUALITY = 95

# Windows の予約デバイス名
_WINDOWS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_INVALID_CHARS_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


class ExportError(Exception):
    """書き出しできない。ユーザーに理由をそのまま見せる。"""


def sanitize_filename(name: str) -> str:
    """ファイル名を安全な形に整える。

    全プラットフォームで Windows の制約に合わせる。WSL2 で作ったファイルを
    Windows 側から開けない、という事故を防ぐため（仕様書 §5.3）。
    """
    cleaned = _INVALID_CHARS_RE.sub("_", name).strip()
    # 末尾のドット・空白は Windows で扱えない
    cleaned = cleaned.rstrip(". ")
    if not cleaned:
        return "_"
    stem, dot, ext = cleaned.partition(".")
    if stem.upper() in _WINDOWS_RESERVED:
        stem = f"{stem}_"
    return f"{stem}{dot}{ext}"


def sanitize_suffix_tag(tag: str) -> str:
    """`_crop` のようなサフィックス指定を安全にする。"""
    return _INVALID_CHARS_RE.sub("_", tag).strip().rstrip(". ")


def _existing_names_lower(directory: Path) -> set[str]:
    try:
        return {p.name.lower() for p in directory.iterdir()}
    except OSError:
        return set()


def resolve_output_path(directory: Path, stem: str, suffix_tag: str, ext: str) -> Path:
    """衝突しない出力パスを決める。

    既存ファイルは上書きせず `_2`, `_3` … と連番を付ける。判定は大文字小文字を
    区別せず行う（Windows/WSL2 と Linux の差を吸収するため / 仕様書 §2.6）。
    """
    if not ext.startswith("."):
        ext = "." + ext
    base = sanitize_filename(f"{stem}{sanitize_suffix_tag(suffix_tag)}")
    taken = _existing_names_lower(directory)

    candidate = f"{base}{ext}"
    if candidate.lower() not in taken:
        return directory / candidate

    n = 2
    while True:
        candidate = f"{base}_{n}{ext}"
        if candidate.lower() not in taken:
            return directory / candidate
        n += 1


def is_same_file(a: Path, b: Path) -> bool:
    """同じファイルを指しているか。大文字小文字を区別しないFSも考慮する。"""
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        pass
    return str(a.resolve()).lower() == str(b.resolve()).lower()


@dataclass(frozen=True)
class ExportWarning:
    """書き出しで情報が失われる場合の警告。ダイアログに出す。"""

    message: str


def export_warnings(image: Image.Image, fmt: str) -> list[ExportWarning]:
    """この形式で書き出すと何が失われるかを事前に伝える（仕様書 §2.6）。"""
    warnings: list[ExportWarning] = []
    if fmt == "JPEG":
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            warnings.append(ExportWarning("アルファチャンネルは失われます（白背景で合成されます）"))
        if image.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            warnings.append(ExportWarning("16bit の階調は 8bit に落とされます"))
        if image.mode == "CMYK":
            warnings.append(ExportWarning("CMYK は RGB に変換されます"))
    if fmt == "BMP" and image.mode in ("RGBA", "LA", "PA"):
        warnings.append(ExportWarning("アルファチャンネルは失われる場合があります"))
    return warnings


def _flatten_alpha(image: Image.Image) -> Image.Image:
    """アルファを白背景で合成する（仕様書 §2.6）。"""
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(background, rgba).convert("RGB")


def _to_8bit_rgb(image: Image.Image) -> Image.Image:
    if image.mode in ("I;16", "I;16B", "I;16L"):
        return image.point(lambda v: v >> 8, mode="L").convert("RGB")
    if image.mode in ("I", "F"):
        return image.convert("L").convert("RGB")
    return image.convert("RGB")


def prepare_for_format(image: Image.Image, fmt: str) -> Image.Image:
    """形式に合わせてモードを整える。元の Image は変更しない。"""
    if fmt == "JPEG":
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            return _flatten_alpha(image)
        if image.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            return _to_8bit_rgb(image)
        if image.mode in ("P", "1"):
            return image.convert("RGB")
        if image.mode in ("RGB", "L", "CMYK", "YCbCr"):
            return image
        return image.convert("RGB")

    if fmt == "WEBP":
        if image.mode in ("RGB", "RGBA"):
            return image
        if image.mode in ("LA", "PA") or (image.mode == "P" and "transparency" in image.info):
            return image.convert("RGBA")
        return image.convert("RGB")

    if fmt == "BMP" and image.mode in ("RGBA", "LA", "PA"):
        return _flatten_alpha(image)

    return image


def prepare_exif(exif_bytes: bytes | None, new_size: tuple[int, int]) -> bytes | None:
    """EXIF を引き継ぐ。ただし Orientation は削除し、サイズ系タグは更新する。

    表示・書き出しとも正立で焼き込んでいるため、Orientation を残すと
    ビューアが二重に回転してしまう（仕様書 §3.1）。
    """
    if not exif_bytes:
        return None
    try:
        exif = Image.Exif()
        exif.load(exif_bytes)
        exif.pop(0x0112, None)  # Orientation
        exif.pop(0x0100, None)  # ImageWidth
        exif.pop(0x0101, None)  # ImageLength
        try:
            ifd = exif.get_ifd(0x8769)  # Exif IFD
            if ifd is not None:
                ifd[0xA002] = new_size[0]  # PixelXDimension
                ifd[0xA003] = new_size[1]  # PixelYDimension
        except Exception:  # noqa: BLE001 — EXIF の構造は千差万別。落とさない
            pass
        return exif.tobytes()
    except Exception:  # noqa: BLE001
        return None


def save_image(
    image: Image.Image,
    dest: Path,
    *,
    fmt: str | None = None,
    quality: int = DEFAULT_QUALITY,
    exif: bytes | None = None,
    icc_profile: bytes | None = None,
    source_path: Path | None = None,
) -> Path:
    """新規ファイルとして書き出す。元ファイルは絶対に触らない。"""
    dest = Path(dest)
    fmt = fmt or FORMAT_BY_SUFFIX.get(dest.suffix.lower())
    if fmt is None:
        raise ExportError(f"対応していない拡張子です: {dest.suffix}")

    if source_path is not None and is_same_file(dest, Path(source_path)):
        raise ExportError(
            "元ファイルと同じ場所には書き出せません。サフィックスか出力先を変えてください。"
        )

    if dest.exists():
        raise ExportError(f"すでに存在するファイルです: {dest.name}")

    if not dest.parent.is_dir():
        raise ExportError(f"出力先フォルダがありません: {dest.parent}")

    prepared = prepare_for_format(image, fmt)

    params: dict = {}
    if fmt in QUALITY_FORMATS:
        params["quality"] = int(quality)
    if fmt == "JPEG":
        params["subsampling"] = "keep" if image.format == "JPEG" else 0
        params["optimize"] = True
    if icc_profile:
        params["icc_profile"] = icc_profile

    exif_out = prepare_exif(exif, prepared.size)
    if exif_out and fmt in ("JPEG", "TIFF", "WEBP", "PNG"):
        params["exif"] = exif_out

    tmp = dest.with_name(dest.name + ".part")
    try:
        prepared.save(tmp, format=fmt, **params)
        os.replace(tmp, dest)
    except Exception as e:  # noqa: BLE001 — Pillow は多様な例外を投げる
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise ExportError(f"書き出しに失敗しました: {type(e).__name__}: {e}") from e

    return dest
