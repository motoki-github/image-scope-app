"""画面座標と画像座標の変換を一手に引き受けるモジュール。

仕様書 §2.4「座標規約」の実装。この規約をあちこちに書くと必ず1pxズレる
バグを踏むため、変換はすべてここに集約し、テストで固める。

規約:
  - 画素 (x, y) は左上原点で領域 [x, x+1) x [y, y+1) を占める。
  - 画面座標 -> 画像座標の変換は floor（画素の中心ではなくセルに属させる）。
  - 矩形 (x, y, w, h) は x..x+w-1 / y..y+h-1 の両端を含む。
  - w, h の最小値は 1。
  - HiDPI 環境では devicePixelRatio を考慮する。マウス座標は Qt から
    「論理px」で来るので変換自体は scale だけで足りるが、描画バッファの
    確保や「1画像px が物理何pxか」の判定には dpr が要る。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

# ズーム倍率の下限・上限（仕様書 §2.3）
ZOOM_MIN = 0.01
ZOOM_MAX = 64.0

# これ以上拡大したらピクセルグリッドを描く / 画素値を数値表示する（物理px基準）
PIXEL_GRID_SCALE = 8.0
PIXEL_VALUE_SCALE = 16.0


@dataclass(frozen=True)
class Rect:
    """画像座標系の整数矩形。x..x+w-1, y..y+h-1 の両端を含む。"""

    x: int
    y: int
    w: int
    h: int

    def __post_init__(self) -> None:
        if self.w < 1 or self.h < 1:
            raise ValueError(f"矩形の幅・高さは1以上である必要があります: {self.w}x{self.h}")

    @property
    def right(self) -> int:
        """最終列の x（含む）。"""
        return self.x + self.w - 1

    @property
    def bottom(self) -> int:
        """最終行の y（含む）。"""
        return self.y + self.h - 1

    def clamped(self, image_w: int, image_h: int) -> Rect | None:
        """画像内に収まるようクランプする。完全に範囲外なら None。"""
        x0 = max(0, self.x)
        y0 = max(0, self.y)
        x1 = min(image_w - 1, self.right)
        y1 = min(image_h - 1, self.bottom)
        if x1 < x0 or y1 < y0:
            return None
        return Rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1)

    def contains_point(self, x: int, y: int) -> bool:
        return self.x <= x <= self.right and self.y <= y <= self.bottom

    def as_pil_box(self) -> tuple[int, int, int, int]:
        """Pillow の crop() に渡す (left, upper, right, lower)。right/lower は排他。"""
        return (self.x, self.y, self.x + self.w, self.y + self.h)


@dataclass(frozen=True)
class ViewTransform:
    """画像座標 <-> 論理ビュー座標の変換。

    scale:  画像1px が論理ビュー上で何px を占めるか（1.0 = 100%表示）
    ox, oy: 画像の原点 (0, 0) が論理ビュー上のどこに来るか
    dpr:    devicePixelRatio（Retina なら 2.0）
    """

    scale: float = 1.0
    ox: float = 0.0
    oy: float = 0.0
    dpr: float = 1.0

    @property
    def physical_scale(self) -> float:
        """画像1px が物理px で何px になるか。グリッド表示や補間の判定に使う。"""
        return self.scale * self.dpr

    def with_scale(self, scale: float) -> ViewTransform:
        return replace(self, scale=clamp_zoom(scale))

    def translated(self, dx: float, dy: float) -> ViewTransform:
        return replace(self, ox=self.ox + dx, oy=self.oy + dy)


def clamp_zoom(scale: float) -> float:
    return min(ZOOM_MAX, max(ZOOM_MIN, scale))


def image_to_view(vt: ViewTransform, ix: float, iy: float) -> tuple[float, float]:
    """画像座標 -> 論理ビュー座標。"""
    return (ix * vt.scale + vt.ox, iy * vt.scale + vt.oy)


def view_to_image_f(vt: ViewTransform, vx: float, vy: float) -> tuple[float, float]:
    """論理ビュー座標 -> 画像座標（実数のまま）。"""
    return ((vx - vt.ox) / vt.scale, (vy - vt.oy) / vt.scale)


def view_to_image(vt: ViewTransform, vx: float, vy: float) -> tuple[int, int]:
    """論理ビュー座標 -> 画像座標（floor して整数の画素インデックスに）。"""
    fx, fy = view_to_image_f(vt, vx, vy)
    return (math.floor(fx), math.floor(fy))


def fit_scale(image_w: int, image_h: int, view_w: int, view_h: int) -> float:
    """画像全体がビューに収まる倍率。"""
    if image_w <= 0 or image_h <= 0 or view_w <= 0 or view_h <= 0:
        return 1.0
    return clamp_zoom(min(view_w / image_w, view_h / image_h))


def fit_transform(
    image_w: int, image_h: int, view_w: int, view_h: int, dpr: float = 1.0
) -> ViewTransform:
    """画像全体をビュー中央に収める変換。"""
    scale = fit_scale(image_w, image_h, view_w, view_h)
    ox = (view_w - image_w * scale) / 2.0
    oy = (view_h - image_h * scale) / 2.0
    return ViewTransform(scale=scale, ox=ox, oy=oy, dpr=dpr)


def centered_transform(
    image_w: int, image_h: int, view_w: int, view_h: int, scale: float, dpr: float = 1.0
) -> ViewTransform:
    """倍率を指定して画像をビュー中央に置く変換。"""
    scale = clamp_zoom(scale)
    ox = (view_w - image_w * scale) / 2.0
    oy = (view_h - image_h * scale) / 2.0
    return ViewTransform(scale=scale, ox=ox, oy=oy, dpr=dpr)


def zoom_at(
    vt: ViewTransform, new_scale: float, anchor_vx: float, anchor_vy: float
) -> ViewTransform:
    """アンカー（カーソル）位置の画像点を固定したままズームする。"""
    new_scale = clamp_zoom(new_scale)
    ix, iy = view_to_image_f(vt, anchor_vx, anchor_vy)
    # 新しい倍率で ix, iy が同じ論理ビュー座標に来るようオフセットを決める
    return replace(
        vt, scale=new_scale, ox=anchor_vx - ix * new_scale, oy=anchor_vy - iy * new_scale
    )


def rect_from_drag(
    p0: tuple[float, float], p1: tuple[float, float], image_w: int, image_h: int
) -> Rect | None:
    """ドラッグの始点・終点（画像座標・実数）から整数矩形を作る。

    両端の画素を含み、幅・高さは最低1。画像外はクランプする。
    """
    x0 = math.floor(min(p0[0], p1[0]))
    x1 = math.floor(max(p0[0], p1[0]))
    y0 = math.floor(min(p0[1], p1[1]))
    y1 = math.floor(max(p0[1], p1[1]))
    raw = Rect(x0, y0, max(1, x1 - x0 + 1), max(1, y1 - y0 + 1))
    return raw.clamped(image_w, image_h)


def visible_image_rect(
    vt: ViewTransform, view_w: int, view_h: int, image_w: int, image_h: int
) -> Rect | None:
    """いまビューに見えている画像領域。

    描画時はこの領域だけを切り出してスケールする（画像全体をスケールしない）。
    低スペック環境での拡大表示の性能はこれで決まる（仕様書 §2.2）。
    """
    fx0, fy0 = view_to_image_f(vt, 0.0, 0.0)
    fx1, fy1 = view_to_image_f(vt, float(view_w), float(view_h))
    # 端が欠けないよう外側に1px余裕を持たせる
    x0 = math.floor(fx0) - 1
    y0 = math.floor(fy0) - 1
    x1 = math.ceil(fx1) + 1
    y1 = math.ceil(fy1) + 1
    try:
        raw = Rect(x0, y0, max(1, x1 - x0), max(1, y1 - y0))
    except ValueError:
        return None
    return raw.clamped(image_w, image_h)


def resize_dimensions(
    src_w: int,
    src_h: int,
    *,
    target_w: int | None = None,
    target_h: int | None = None,
    percent: float | None = None,
    long_side: int | None = None,
    short_side: int | None = None,
    keep_aspect: bool = True,
) -> tuple[int, int]:
    """リサイズ後のサイズを求める。丸めは四捨五入、最小1px（仕様書 §2.5）。

    指定は percent / long_side / short_side / target_w,target_h のいずれか。
    """
    if src_w <= 0 or src_h <= 0:
        raise ValueError("元画像のサイズが不正です")

    def _round(v: float) -> int:
        # Python の round は偶数丸めなので、素直な四捨五入を使う
        return max(1, math.floor(v + 0.5))

    if percent is not None:
        f = percent / 100.0
        return (_round(src_w * f), _round(src_h * f))

    if long_side is not None:
        if src_w >= src_h:
            return (max(1, long_side), _round(long_side * src_h / src_w))
        return (_round(long_side * src_w / src_h), max(1, long_side))

    if short_side is not None:
        if src_w <= src_h:
            return (max(1, short_side), _round(short_side * src_h / src_w))
        return (_round(short_side * src_w / src_h), max(1, short_side))

    if target_w is not None and target_h is not None:
        return (max(1, target_w), max(1, target_h))

    if target_w is not None:
        if keep_aspect:
            return (max(1, target_w), _round(target_w * src_h / src_w))
        return (max(1, target_w), src_h)

    if target_h is not None:
        if keep_aspect:
            return (_round(target_h * src_w / src_h), max(1, target_h))
        return (src_w, max(1, target_h))

    return (src_w, src_h)
