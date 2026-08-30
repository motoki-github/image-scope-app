"""画像の読み込みと保持（仕様書 §3）。

要点:
  - EXIF Orientation は読み込み時に適用し、常に正立で扱う（§3.1）。
    座標系はすべて「正立後の画像」が基準になる。
  - bit深度は元のまま保持する。表示用にだけ 8bit へ落とす（§3.2）。
  - 読み込んだら即座にファイルハンドルを閉じる（§3.6）。開いたままだと
    Windows / WSL2 で元ファイルをリネーム・削除できなくなる。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .geometry import Rect

SUPPORTED_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})

# 補間方法（仕様書 §2.5）
RESAMPLE_FILTERS: dict[str, int] = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}
DEFAULT_RESAMPLE = "lanczos"

_BIT_DEPTH = {
    "1": 1,
    "L": 8,
    "LA": 8,
    "P": 8,
    "PA": 8,
    "RGB": 8,
    "RGBA": 8,
    "CMYK": 8,
    "YCbCr": 8,
    "I;16": 16,
    "I;16B": 16,
    "I;16L": 16,
    "I": 32,
    "F": 32,
}

_CHANNEL_NAMES = {
    "1": ("V",),
    "L": ("Gray",),
    "LA": ("Gray", "A"),
    "P": ("Index",),
    "PA": ("Index", "A"),
    "RGB": ("R", "G", "B"),
    "RGBA": ("R", "G", "B", "A"),
    "CMYK": ("C", "M", "Y", "K"),
    "I;16": ("Gray",),
    "I;16B": ("Gray",),
    "I;16L": ("Gray",),
    "I": ("Gray",),
    "F": ("Gray",),
}


class ImageLoadError(Exception):
    """画像を読み込めなかった。一覧からは消さず、その位置でこの理由を表示する。"""


def _fmt_value(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


@dataclass(frozen=True)
class PixelInfo:
    """カーソル位置の画素情報（仕様書 §2.3）。"""

    x: int
    y: int
    channels: tuple[str, ...]
    raw: tuple[float, ...]
    rgb8: tuple[int, ...]
    luminance: float

    def raw_text(self) -> str:
        """生値の表示文字列。生値と 8bit 表示値が違うときだけ換算値を併記する。"""
        parts = [f"{n}={_fmt_value(v)}" for n, v in zip(self.channels, self.raw, strict=False)]
        text = "  ".join(parts)
        raw_as_int = tuple(int(v) for v in self.raw)
        if raw_as_int != tuple(self.rgb8[: len(raw_as_int)]):
            rgb = ",".join(str(v) for v in self.rgb8[:3])
            text += f"  → 8bit({rgb})"
        return text


class LoadedImage:
    """1枚の画像。読み込み済みで、元ファイルのハンドルは閉じてある。"""

    def __init__(
        self,
        path: Path,
        image: Image.Image,
        *,
        original_mode: str,
        original_size: tuple[int, int],
        orientation: int | None,
        n_pages: int,
        file_format: str | None,
        file_size: int,
        exif: bytes | None,
        icc_profile: bytes | None,
    ) -> None:
        self.path = path
        self.image = image  # 正立済み・ロード済みの PIL Image
        self.original_mode = original_mode
        self.original_size = original_size
        self.orientation = orientation
        self.n_pages = n_pages
        self.file_format = file_format
        self.file_size = file_size
        self.exif = exif
        self.icc_profile = icc_profile

        # 生の画素データ。PIL のバッファを共有するのでコピーは発生しない。
        self.data = np.asarray(image)
        # 描画用の uint8 RGB(A)。RGB/RGBA なら data と同一オブジェクト。
        self.display = _to_display_rgb(image, self.data)

    # -------------------------------------------------------------- 基本情報

    @property
    def width(self) -> int:
        return self.image.width

    @property
    def height(self) -> int:
        return self.image.height

    @property
    def size(self) -> tuple[int, int]:
        return (self.image.width, self.image.height)

    @property
    def mode(self) -> str:
        return self.image.mode

    @property
    def bit_depth(self) -> int:
        return _BIT_DEPTH.get(self.mode, 8)

    @property
    def max_value(self) -> int:
        """プロファイルのY軸レンジ。画像を送っても変わらないよう固定する（§2.3）。"""
        if self.bit_depth == 16:
            return 65535
        if self.bit_depth == 1:
            return 1
        return 255

    @property
    def channel_names(self) -> tuple[str, ...]:
        return _CHANNEL_NAMES.get(self.mode, ("R", "G", "B"))

    @property
    def n_channels(self) -> int:
        return len(self.channel_names)

    @property
    def orientation_applied(self) -> bool:
        return self.orientation is not None and self.orientation != 1

    @property
    def has_alpha(self) -> bool:
        return self.display.ndim == 3 and self.display.shape[2] == 4

    @property
    def is_rgb_like(self) -> bool:
        """R/G/B の3系列としてプロファイルを描けるか。"""
        return all(c in self.channel_names for c in ("R", "G", "B"))

    # -------------------------------------------------------------- 画素の読み取り

    def pixel(self, x: int, y: int) -> PixelInfo | None:
        """(x, y) の画素情報。範囲外なら None。"""
        if not (0 <= x < self.width and 0 <= y < self.height):
            return None

        raw = tuple(float(v) for v in np.atleast_1d(self.data[y, x]))
        rgb8 = tuple(int(v) for v in np.atleast_1d(self.display[y, x]))

        r = rgb8[0]
        g = rgb8[1] if len(rgb8) > 1 else r
        b = rgb8[2] if len(rgb8) > 2 else r
        luminance = 0.299 * r + 0.587 * g + 0.114 * b

        return PixelInfo(
            x=x, y=y, channels=self.channel_names, raw=raw, rgb8=rgb8, luminance=luminance
        )

    def row_profile(self, y: int) -> dict[str, np.ndarray]:
        """y 行の画素値（横方向）。チャンネル名 -> 1次元配列。"""
        if not (0 <= y < self.height):
            return {}
        return self._split_channels(self.data[y, :])

    def column_profile(self, x: int) -> dict[str, np.ndarray]:
        """x 列の画素値（縦方向）。チャンネル名 -> 1次元配列。"""
        if not (0 <= x < self.width):
            return {}
        return self._split_channels(self.data[:, x])

    def _split_channels(self, line: np.ndarray) -> dict[str, np.ndarray]:
        names = self.channel_names
        if line.ndim == 1:
            return {names[0]: line.astype(np.float64, copy=False)}
        out: dict[str, np.ndarray] = {}
        for i, name in enumerate(names):
            if i < line.shape[1]:
                out[name] = line[:, i].astype(np.float64, copy=False)
        return out

    @staticmethod
    def luminance_of(line: dict[str, np.ndarray]) -> np.ndarray | None:
        """RGB の各chから輝度を計算する。RGB でなければ None。"""
        if not all(k in line for k in ("R", "G", "B")):
            return None
        return 0.299 * line["R"] + 0.587 * line["G"] + 0.114 * line["B"]

    # -------------------------------------------------------------- 加工

    def cropped(self, rect: Rect) -> Image.Image:
        """選択範囲を切り出す。元画像は変更しない。"""
        clamped = rect.clamped(self.width, self.height)
        if clamped is None:
            raise ValueError("選択範囲が画像の外にあります")
        return self.image.crop(clamped.as_pil_box())

    def resized(
        self,
        size: tuple[int, int],
        resample: str = DEFAULT_RESAMPLE,
        source: Image.Image | None = None,
    ) -> Image.Image:
        """リサイズする。元画像は変更しない。"""
        src = source if source is not None else self.image
        filt = RESAMPLE_FILTERS.get(resample, RESAMPLE_FILTERS[DEFAULT_RESAMPLE])
        return src.resize((max(1, int(size[0])), max(1, int(size[1]))), filt)

    # -------------------------------------------------------------- メタ情報

    def meta_rows(self) -> list[tuple[str, str]]:
        """情報パネルに出す静的メタ情報（仕様書 §2.3）。"""
        return [
            ("ファイル名", self.path.name),
            ("フォルダ", self.path.parent.name),
            ("解像度", f"{self.width} x {self.height}"),
            ("モード", self._mode_text()),
            ("チャンネル", str(self.n_channels)),
            ("bit深度", f"{self.bit_depth} bit"),
            ("形式", self.file_format or "不明"),
            ("ファイルサイズ", human_size(self.file_size)),
        ]

    def badges(self) -> list[str]:
        """情報パネルに出す注意バッジ。"""
        out: list[str] = []
        if self.orientation_applied:
            ow, oh = self.original_size
            out.append(f"EXIF回転 適用中 (Orientation={self.orientation} / 元 {ow}x{oh})")
        if self.n_pages > 1:
            out.append(f"{self.n_pages} ページ中 1ページ目を表示")
        if self.original_mode != self.mode:
            out.append(f"元モード: {self.original_mode}（{self.mode} として表示）")
        return out

    def _mode_text(self) -> str:
        if self.original_mode != self.mode:
            return f"{self.original_mode} → {self.mode}"
        return self.mode

    def memory_bytes(self) -> int:
        """LRUキャッシュの予算計算に使う概算サイズ。"""
        total = int(self.data.nbytes)
        if self.display is not self.data:
            total += int(self.display.nbytes)
        return total


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} GB"


def _to_display_rgb(image: Image.Image, data: np.ndarray) -> np.ndarray:
    """描画用の uint8 RGB / RGBA 配列を作る。

    RGB / RGBA はコピーせずそのまま使う（メモリを二重に持たないため）。
    """
    mode = image.mode

    if mode in ("RGB", "RGBA"):
        return data

    if mode in ("I;16", "I;16B", "I;16L"):
        gray = (data >> 8).astype(np.uint8)
        return np.repeat(gray[:, :, None], 3, axis=2)

    if mode == "I":
        gray = (np.clip(data, 0, 65535).astype(np.uint16) >> 8).astype(np.uint8)
        return np.repeat(gray[:, :, None], 3, axis=2)

    if mode == "F":
        finite = data[np.isfinite(data)]
        lo = float(finite.min()) if finite.size else 0.0
        hi = float(finite.max()) if finite.size else 1.0
        span = hi - lo if hi > lo else 1.0
        gray = np.clip((data - lo) / span * 255.0, 0, 255).astype(np.uint8)
        return np.repeat(gray[:, :, None], 3, axis=2)

    if mode == "L":
        return np.repeat(data[:, :, None], 3, axis=2)

    if mode == "1":
        gray = data.astype(np.uint8) * 255
        return np.repeat(gray[:, :, None], 3, axis=2)

    # LA / P / PA / CMYK / YCbCr など: PIL に変換させる
    needs_alpha = mode in ("LA", "PA") or (mode == "P" and "transparency" in image.info)
    return np.asarray(image.convert("RGBA" if needs_alpha else "RGB"))


def _read_orientation(image: Image.Image) -> int | None:
    try:
        value = image.getexif().get(0x0112)
    except Exception:  # noqa: BLE001 — 壊れた EXIF でも読み込みは続行する
        return None
    return int(value) if isinstance(value, int) else None


def load_image(path: Path | str) -> LoadedImage:
    """画像を読み込む。読み込み後すぐにファイルハンドルを閉じる（§3.6）。"""
    path = Path(path)
    try:
        file_size = path.stat().st_size
    except OSError as e:
        raise ImageLoadError(f"ファイルにアクセスできません: {e}") from e

    try:
        with Image.open(path) as opened:
            original_mode = opened.mode
            original_size = opened.size
            file_format = opened.format
            n_pages = int(getattr(opened, "n_frames", 1) or 1)
            orientation = _read_orientation(opened)
            exif = opened.info.get("exif")
            icc_profile = opened.info.get("icc_profile")

            # EXIF Orientation を適用して正立させる。以降の座標系はすべてこれが基準。
            upright = ImageOps.exif_transpose(opened) or opened
            upright.load()
            # with を抜けてファイルを閉じても壊れないよう、独立したコピーにする
            image = upright.copy()
            if upright is not opened:
                upright.close()
    except ImageLoadError:
        raise
    except Exception as e:  # noqa: BLE001 — Pillow は多様な例外を投げる
        raise ImageLoadError(f"{type(e).__name__}: {e}") from e

    return LoadedImage(
        path=path,
        image=image,
        original_mode=original_mode,
        original_size=original_size,
        orientation=orientation,
        n_pages=n_pages,
        file_format=file_format,
        file_size=file_size,
        exif=exif,
        icc_profile=icc_profile,
    )
