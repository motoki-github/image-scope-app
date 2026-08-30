"""輝度・チャンネルのヒストグラムと統計量（仕様書 §2.7）。

Qt に依存しないので単体テストからそのまま使える。

設計上のポイント:
  - **内部は値の全解像度で数える。** 8bit なら 256、16bit なら 65536 ビン。
    表示用に 256 ビンへ畳むのは最後だけ。こうすると中央値やパーセンタイルが
    近似ではなく厳密に出せる（16bit 画像の観察でここが効く）。
  - **行チャンクで処理する。** 4000x3000 の輝度配列を丸ごと float で作ると
    100MB 級の一時領域が要る。Jetson でスワップに落とさないため、
    一定画素数ずつ数え上げて積算する。
  - 統計量は元のスケール（16bit なら 0–65535）で返す。表示側で 8bit 換算を併記する。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Rect
from .image_model import LoadedImage

LUMINANCE_KEY = "輝度"
_LUM_R, _LUM_G, _LUM_B = 0.299, 0.587, 0.114

# 1チャンクで扱う最大画素数。メモリ使用量の上限を決める
_CHUNK_PIXELS = 2_000_000

# 表示用のビン数
DISPLAY_BINS = 256


@dataclass(frozen=True)
class ChannelStats:
    """1系列の分布と統計量。値はすべて元のスケール。"""

    name: str
    counts: np.ndarray  # 表示用に畳んだビンごとの度数
    edges: np.ndarray  # counts より1つ多い境界値
    total: int  # 画素数
    mean: float
    median: float
    std: float
    minimum: float
    maximum: float

    def summary_rows(self, to_8bit: float | None = None) -> list[tuple[str, str]]:
        """統計テーブルに出す行。to_8bit が与えられたら 8bit 換算を併記する。"""

        def fmt(value: float) -> str:
            text = f"{value:.1f}" if value % 1 else f"{int(value)}"
            if to_8bit is not None:
                text += f" ({value * to_8bit:.0f})"
            return text

        return [
            ("平均", fmt(self.mean)),
            ("中央値", fmt(self.median)),
            ("標準偏差", f"{self.std:.1f}"),
            ("最小", fmt(self.minimum)),
            ("最大", fmt(self.maximum)),
            ("画素数", f"{self.total:,}"),
        ]


@dataclass(frozen=True)
class HistogramResult:
    """ある領域のヒストグラム一式。"""

    region_label: str  # "全体" | "選択範囲"
    rect: Rect | None
    value_max: int  # 元スケールの上限（255 / 65535 など）
    channels: dict[str, ChannelStats]
    from_display: bool  # 表示用RGBから算出したか（CMYK / パレット等）

    @property
    def luminance(self) -> ChannelStats | None:
        return self.channels.get(LUMINANCE_KEY)

    @property
    def to_8bit_factor(self) -> float | None:
        """16bit のとき、8bit 換算に使う係数。8bit なら None。"""
        if self.value_max == 255:
            return None
        return 255.0 / self.value_max


def _channel_sources(image: LoadedImage) -> tuple[np.ndarray, list[str], int, bool]:
    """ヒストグラムの元になる配列・チャンネル名・値の上限を決める。

    生値で数えられるなら生値を使う。パレットや CMYK のように生値が
    「明るさ」を表さないモードだけ、表示用 RGB から算出する。
    """
    if image.is_rgb_like:
        return image.data, list(image.channel_names), image.max_value, False

    if image.mode in ("L", "LA", "I;16", "I;16B", "I;16L", "1"):
        return image.data, list(image.channel_names), image.max_value, False

    # P / CMYK / F など: 生値は明るさではないので表示用 RGB を使う
    return image.display, ["R", "G", "B"], 255, True


def _luminance(block: np.ndarray, names: list[str]) -> np.ndarray | None:
    """ブロックから輝度を計算する（ITU-R BT.601）。"""
    if block.ndim == 2:
        return block  # 単チャンネルはそれ自体が輝度
    try:
        r = names.index("R")
        g = names.index("G")
        b = names.index("B")
    except ValueError:
        return None
    return (
        _LUM_R * block[:, :, r].astype(np.float32)
        + _LUM_G * block[:, :, g].astype(np.float32)
        + _LUM_B * block[:, :, b].astype(np.float32)
    )


@dataclass
class _ExactMoments:
    """整数ビンに丸める前の厳密な積率。

    輝度は 0.299R+0.587G+0.114B で小数になるため、ビンに丸めてから平均を取ると
    最大 0.5 の系統誤差が乗る（一様な画像だと誤差が相殺されず、そのまま出る）。
    平均・標準偏差・最小・最大は丸める前の値から積算する。
    """

    n: int = 0
    total: float = 0.0
    total_sq: float = 0.0
    minimum: float = float("inf")
    maximum: float = float("-inf")

    def update(self, values: np.ndarray) -> None:
        flat = values.astype(np.float64, copy=False).reshape(-1)
        self.n += flat.size
        self.total += float(flat.sum())
        self.total_sq += float(np.square(flat).sum())
        self.minimum = min(self.minimum, float(flat.min()))
        self.maximum = max(self.maximum, float(flat.max()))


def _stats_from_counts(
    name: str,
    full_counts: np.ndarray,
    value_max: int,
    exact: _ExactMoments | None = None,
) -> ChannelStats:
    """全解像度の度数分布から統計量を求め、表示用に畳んだ counts を返す。

    中央値は順位統計なので度数分布から厳密に出せる。平均・標準偏差は
    exact が与えられていればそちらを使う（輝度の丸め誤差対策）。
    """
    total = int(full_counts.sum())
    values = np.arange(full_counts.size, dtype=np.float64)

    if total == 0:
        edges = np.linspace(0, value_max, DISPLAY_BINS + 1)
        return ChannelStats(
            name=name,
            counts=np.zeros(DISPLAY_BINS, dtype=np.int64),
            edges=edges,
            total=0,
            mean=0.0,
            median=0.0,
            std=0.0,
            minimum=0.0,
            maximum=0.0,
        )

    nonzero = np.flatnonzero(full_counts)
    if exact is not None and exact.n > 0:
        mean = exact.total / exact.n
        variance = exact.total_sq / exact.n - mean * mean
        std = float(np.sqrt(max(0.0, variance)))
        minimum = exact.minimum
        maximum = exact.maximum
    else:
        mean = float((values * full_counts).sum() / total)
        variance = float((full_counts * (values - mean) ** 2).sum() / total)
        std = float(np.sqrt(max(0.0, variance)))
        minimum = float(nonzero[0])
        maximum = float(nonzero[-1])

    cumulative = np.cumsum(full_counts)
    median = float(np.searchsorted(cumulative, (total + 1) // 2))

    # 表示用に DISPLAY_BINS へ畳む
    size = full_counts.size
    bins = min(DISPLAY_BINS, size)
    if size % bins == 0:
        counts = full_counts.reshape(bins, size // bins).sum(axis=1)
    else:
        index = np.minimum((np.arange(size) * bins) // size, bins - 1)
        counts = np.bincount(index, weights=full_counts, minlength=bins).astype(np.int64)
    edges = np.linspace(0, value_max + 1, bins + 1)

    return ChannelStats(
        name=name,
        counts=counts,
        edges=edges,
        total=total,
        mean=mean,
        median=median,
        std=std,
        minimum=minimum,
        maximum=maximum,
    )


def compute_histogram(
    image: LoadedImage,
    rect: Rect | None = None,
    *,
    region_label: str | None = None,
) -> HistogramResult:
    """指定領域のヒストグラムと統計量を求める。rect が None なら画像全体。"""
    source, names, value_max, from_display = _channel_sources(image)

    if rect is not None:
        clamped = rect.clamped(image.width, image.height)
        if clamped is None:
            raise ValueError("選択範囲が画像の外にあります")
        region = source[clamped.y : clamped.y + clamped.h, clamped.x : clamped.x + clamped.w]
    else:
        clamped = None
        region = source

    if region.size == 0:
        raise ValueError("領域に画素がありません")

    channel_names = [n for n in names if n != "A"]
    bin_count = value_max + 1

    accumulators: dict[str, np.ndarray] = {
        name: np.zeros(bin_count, dtype=np.int64) for name in channel_names
    }
    accumulators[LUMINANCE_KEY] = np.zeros(bin_count, dtype=np.int64)
    luminance_moments = _ExactMoments()

    width = region.shape[1]
    rows_per_chunk = max(1, _CHUNK_PIXELS // max(1, width))

    for start in range(0, region.shape[0], rows_per_chunk):
        block = region[start : start + rows_per_chunk]

        for i, name in enumerate(names):
            if name not in accumulators:
                continue
            values = block if block.ndim == 2 else block[:, :, i]
            accumulators[name] += np.bincount(values.reshape(-1), minlength=bin_count)[:bin_count]

        lum = _luminance(block, names)
        if lum is not None:
            luminance_moments.update(lum)
            indices = np.clip(np.rint(lum), 0, value_max).astype(np.int64).reshape(-1)
            accumulators[LUMINANCE_KEY] += np.bincount(indices, minlength=bin_count)[:bin_count]

    channels: dict[str, ChannelStats] = {}
    if accumulators[LUMINANCE_KEY].sum() > 0:
        channels[LUMINANCE_KEY] = _stats_from_counts(
            LUMINANCE_KEY, accumulators[LUMINANCE_KEY], value_max, luminance_moments
        )
    for name in channel_names:
        if len(channel_names) == 1 and LUMINANCE_KEY in channels:
            # 単チャンネル画像では輝度と同一なので重複させない
            continue
        channels[name] = _stats_from_counts(name, accumulators[name], value_max)

    return HistogramResult(
        region_label=region_label or ("全体" if rect is None else "選択範囲"),
        rect=clamped,
        value_max=value_max,
        channels=channels,
        from_display=from_display,
    )


def cached_full_histogram(image: LoadedImage) -> HistogramResult:
    """画像全体のヒストグラム。1枚につき一度だけ計算して画像に持たせる。

    画像送りで戻ってきたときに再計算しないようにする。キャッシュは
    LoadedImage と寿命を共にするので、LRU から落ちれば一緒に消える。
    """
    cached = getattr(image, "_full_histogram", None)
    if cached is None:
        cached = compute_histogram(image, None)
        image._full_histogram = cached  # noqa: SLF001 — 画像に紐づく遅延キャッシュ
    return cached
