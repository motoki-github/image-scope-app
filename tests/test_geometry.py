"""座標変換のテスト（仕様書 §2.4）。

1pxズレはこのアプリで最も起きやすく、最も気づきにくいバグなので、
規約をここで固定する。
"""

from __future__ import annotations

import pytest

from imgscope.geometry import (
    Rect,
    ViewTransform,
    clamp_zoom,
    fit_transform,
    image_to_view,
    rect_from_drag,
    resize_dimensions,
    view_to_image,
    view_to_image_f,
    visible_image_rect,
    zoom_at,
)


class TestViewToImage:
    def test_floor_ではなく_四捨五入_にならないこと(self):
        vt = ViewTransform(scale=1.0)
        assert view_to_image(vt, 0.0, 0.0) == (0, 0)
        assert view_to_image(vt, 0.9, 0.9) == (0, 0)
        assert view_to_image(vt, 1.0, 1.0) == (1, 1)
        assert view_to_image(vt, 1.999, 1.999) == (1, 1)

    def test_負の座標も_floor_になる(self):
        vt = ViewTransform(scale=1.0)
        assert view_to_image(vt, -0.1, -0.1) == (-1, -1)
        assert view_to_image(vt, -1.0, -1.0) == (-1, -1)

    def test_拡大時は1画像画素が複数の画面座標に対応する(self):
        vt = ViewTransform(scale=4.0)
        for offset in (0.0, 1.0, 2.0, 3.9):
            assert view_to_image(vt, offset, offset) == (0, 0)
        assert view_to_image(vt, 4.0, 4.0) == (1, 1)

    def test_オフセットが効く(self):
        vt = ViewTransform(scale=2.0, ox=10.0, oy=20.0)
        assert view_to_image(vt, 10.0, 20.0) == (0, 0)
        assert view_to_image(vt, 12.0, 22.0) == (1, 1)

    def test_image_to_view_と往復する(self):
        vt = ViewTransform(scale=3.0, ox=7.0, oy=-4.0)
        vx, vy = image_to_view(vt, 12, 34)
        assert view_to_image(vt, vx, vy) == (12, 34)
        assert view_to_image_f(vt, vx, vy) == pytest.approx((12.0, 34.0))


class TestHiDPI:
    """Retina で座標が半分になる/倍になるバグを防ぐ（受け入れ条件 8.1-10）。"""

    def test_dpr_はマウス座標の変換に影響しない(self):
        # Qt はマウス座標を論理pxで渡すので、変換自体に dpr は入らない
        logical = ViewTransform(scale=2.0, ox=10.0, oy=10.0, dpr=1.0)
        retina = ViewTransform(scale=2.0, ox=10.0, oy=10.0, dpr=2.0)
        assert view_to_image(logical, 50.0, 60.0) == view_to_image(retina, 50.0, 60.0)

    def test_physical_scale_は_dpr_を掛けた値(self):
        assert ViewTransform(scale=2.0, dpr=1.0).physical_scale == 2.0
        assert ViewTransform(scale=2.0, dpr=2.0).physical_scale == 4.0

    def test_retina_では低い倍率でピクセルグリッドが出る(self):
        from imgscope.geometry import PIXEL_GRID_SCALE

        # 論理倍率4倍でも Retina なら物理8倍なのでグリッド対象になる
        assert ViewTransform(scale=4.0, dpr=2.0).physical_scale >= PIXEL_GRID_SCALE
        assert ViewTransform(scale=4.0, dpr=1.0).physical_scale < PIXEL_GRID_SCALE


class TestRect:
    def test_両端を含む(self):
        r = Rect(3, 4, 5, 6)
        assert r.right == 7
        assert r.bottom == 9

    def test_pil_の_box_は右下が排他(self):
        assert Rect(3, 4, 5, 6).as_pil_box() == (3, 4, 8, 10)

    def test_幅ゼロは作れない(self):
        with pytest.raises(ValueError):
            Rect(0, 0, 0, 5)

    def test_クランプ(self):
        r = Rect(-5, -5, 20, 20)
        assert r.clamped(10, 10) == Rect(0, 0, 10, 10)

    def test_完全に範囲外なら_none(self):
        assert Rect(100, 100, 10, 10).clamped(50, 50) is None


class TestRectFromDrag:
    def test_両端の画素を含む(self):
        r = rect_from_drag((3.2, 4.7), (7.9, 9.1), 100, 100)
        assert r == Rect(3, 4, 5, 6)

    def test_ドラッグ量ゼロでも_1x1_になる(self):
        r = rect_from_drag((5.5, 5.5), (5.5, 5.5), 100, 100)
        assert r == Rect(5, 5, 1, 1)

    def test_逆向きのドラッグでも同じ矩形(self):
        a = rect_from_drag((10.0, 20.0), (2.0, 4.0), 100, 100)
        b = rect_from_drag((2.0, 4.0), (10.0, 20.0), 100, 100)
        assert a == b

    def test_画像外へのはみ出しはクランプされる(self):
        r = rect_from_drag((-10.0, -10.0), (50.0, 50.0), 20, 20)
        assert r == Rect(0, 0, 20, 20)


class TestZoom:
    def test_アンカー位置の画像点が動かない(self):
        vt = ViewTransform(scale=1.0, ox=0.0, oy=0.0)
        anchor = (300.0, 200.0)
        before = view_to_image_f(vt, *anchor)
        after_vt = zoom_at(vt, 8.0, *anchor)
        after = view_to_image_f(after_vt, *anchor)
        assert after == pytest.approx(before)

    def test_倍率はクランプされる(self):
        assert clamp_zoom(1e9) == pytest.approx(64.0)
        assert clamp_zoom(1e-9) == pytest.approx(0.01)

    def test_フィットは画像全体が収まる(self):
        vt = fit_transform(4000, 3000, 800, 600)
        assert 4000 * vt.scale <= 800 + 1e-6
        assert 3000 * vt.scale <= 600 + 1e-6


class TestVisibleImageRect:
    def test_見えている範囲だけを返す(self):
        vt = ViewTransform(scale=10.0, ox=0.0, oy=0.0)
        r = visible_image_rect(vt, 100, 100, 1000, 1000)
        # 100px / 10倍 = 画像10px ぶん（端の余裕1pxを含む）
        assert r.x == 0 and r.y == 0
        assert r.w <= 13 and r.h <= 13

    def test_画像より広いビューなら画像全体(self):
        vt = ViewTransform(scale=1.0, ox=0.0, oy=0.0)
        r = visible_image_rect(vt, 5000, 5000, 100, 80)
        assert r == Rect(0, 0, 100, 80)


class TestResizeDimensions:
    def test_パーセント指定は四捨五入(self):
        assert resize_dimensions(4000, 3000, percent=33.3) == (1332, 999)

    def test_偶数丸めではなく素直な四捨五入(self):
        # round(0.5) は Python では 0 になる（偶数丸め）。それを使っていないこと
        assert resize_dimensions(1, 1, percent=250.0) == (3, 3)

    def test_最小1px(self):
        assert resize_dimensions(4000, 3000, percent=0.001) == (1, 1)

    def test_長辺指定(self):
        assert resize_dimensions(4000, 3000, long_side=800) == (800, 600)

    def test_短辺指定(self):
        assert resize_dimensions(4000, 3000, short_side=600) == (800, 600)

    def test_縦長でも長辺短辺が正しい(self):
        assert resize_dimensions(3000, 4000, long_side=800) == (600, 800)
        assert resize_dimensions(3000, 4000, short_side=600) == (600, 800)

    def test_アスペクト比ロック(self):
        assert resize_dimensions(4000, 3000, target_w=2000) == (2000, 1500)

    def test_アスペクト比ロック解除(self):
        assert resize_dimensions(4000, 3000, target_w=2000, keep_aspect=False) == (2000, 3000)

    def test_wh両方指定はそのまま(self):
        assert resize_dimensions(4000, 3000, target_w=123, target_h=45) == (123, 45)
