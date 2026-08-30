"""ヒストグラムと統計量のテスト（仕様書 §2.7）。"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from imgscope.geometry import Rect
from imgscope.histogram import (
    DISPLAY_BINS,
    LUMINANCE_KEY,
    cached_full_histogram,
    compute_histogram,
)
from imgscope.image_model import load_image


@pytest.fixture
def half_black_white(tmp_path):
    """左半分が0、右半分が255のグレー画像。統計量の期待値が手計算できる。"""
    arr = np.zeros((100, 200), np.uint8)
    arr[:, 100:] = 255
    path = tmp_path / "half.png"
    Image.fromarray(arr).save(path)
    return load_image(path)


@pytest.fixture
def flat_rgb(tmp_path):
    """全画素が (10, 100, 200) の単色RGB。輝度の期待値が一意に決まる。"""
    arr = np.zeros((50, 60, 3), np.uint8)
    arr[:, :, 0] = 10
    arr[:, :, 1] = 100
    arr[:, :, 2] = 200
    path = tmp_path / "flat.png"
    Image.fromarray(arr).save(path)
    return load_image(path)


class TestStatistics:
    def test_平均(self, half_black_white):
        assert compute_histogram(half_black_white).luminance.mean == pytest.approx(127.5)

    def test_標準偏差(self, half_black_white):
        assert compute_histogram(half_black_white).luminance.std == pytest.approx(127.5)

    def test_最小最大(self, half_black_white):
        stats = compute_histogram(half_black_white).luminance
        assert stats.minimum == 0
        assert stats.maximum == 255

    def test_画素数(self, half_black_white):
        assert compute_histogram(half_black_white).luminance.total == 200 * 100

    def test_中央値(self, tmp_path):
        arr = np.array([[0, 10, 20, 30, 200]], np.uint8)
        path = tmp_path / "median.png"
        Image.fromarray(arr).save(path)
        assert compute_histogram(load_image(path)).luminance.median == 20


class TestLuminanceAccuracy:
    """輝度は小数になる。ビンに丸めてから平均すると系統誤差が乗るので、
    丸める前の値から積算していることを確認する。"""

    def test_平均輝度に丸め誤差が乗らない(self, flat_rgb):
        expected = 0.299 * 10 + 0.587 * 100 + 0.114 * 200  # = 84.49
        assert compute_histogram(flat_rgb).luminance.mean == pytest.approx(expected)

    def test_単色なら標準偏差はゼロ(self, flat_rgb):
        assert compute_histogram(flat_rgb).luminance.std == pytest.approx(0.0, abs=1e-6)

    def test_bt601の重み(self, tmp_path):
        arr = np.zeros((4, 4, 3), np.uint8)
        arr[:, :, 1] = 255  # 緑だけ
        path = tmp_path / "green.png"
        Image.fromarray(arr).save(path)
        assert compute_histogram(load_image(path)).luminance.mean == pytest.approx(0.587 * 255)


class TestChannels:
    def test_rgbの各チャンネルが出る(self, flat_rgb):
        result = compute_histogram(flat_rgb)
        assert set(result.channels) == {LUMINANCE_KEY, "R", "G", "B"}
        assert result.channels["R"].mean == pytest.approx(10)
        assert result.channels["G"].mean == pytest.approx(100)
        assert result.channels["B"].mean == pytest.approx(200)

    def test_グレースケールは輝度だけで重複しない(self, half_black_white):
        assert set(compute_histogram(half_black_white).channels) == {LUMINANCE_KEY}

    def test_アルファは集計しない(self, rgba_png):
        result = compute_histogram(load_image(rgba_png))
        assert "A" not in result.channels


class TestRegion:
    def test_選択範囲だけを集計する(self, half_black_white):
        result = compute_histogram(half_black_white, Rect(100, 0, 100, 100))
        assert result.luminance.mean == pytest.approx(255.0)
        assert result.luminance.total == 100 * 100

    def test_領域ラベルが付く(self, half_black_white):
        assert compute_histogram(half_black_white).region_label == "全体"
        assert compute_histogram(half_black_white, Rect(0, 0, 10, 10)).region_label == "選択範囲"

    def test_はみ出した矩形はクランプされる(self, half_black_white):
        result = compute_histogram(half_black_white, Rect(190, 0, 100, 100))
        assert result.rect == Rect(190, 0, 10, 100)
        assert result.luminance.total == 10 * 100

    def test_完全に範囲外はエラー(self, half_black_white):
        with pytest.raises(ValueError):
            compute_histogram(half_black_white, Rect(9999, 9999, 5, 5))

    def test_1画素でも計算できる(self, half_black_white):
        result = compute_histogram(half_black_white, Rect(0, 0, 1, 1))
        assert result.luminance.total == 1
        assert result.luminance.mean == 0


class TestBitDepth:
    """16bit を 8bit に丸めて集計していないこと（§3.2 の原則をヒストグラムでも守る）。"""

    def test_16bitの統計量は元スケール(self, tmp_path):
        arr = np.array([[1000, 2000], [60000, 65535]], np.uint16)
        path = tmp_path / "g16.tif"
        Image.fromarray(arr).save(path)
        result = compute_histogram(load_image(path))
        assert result.value_max == 65535
        assert result.luminance.mean == pytest.approx((1000 + 2000 + 60000 + 65535) / 4)
        assert result.luminance.minimum == 1000
        assert result.luminance.maximum == 65535

    def test_16bitでも表示ビンは256に畳まれる(self, gray16_tif):
        result = compute_histogram(load_image(gray16_tif))
        assert result.luminance.counts.size == DISPLAY_BINS
        assert result.luminance.edges.size == DISPLAY_BINS + 1

    def test_8bit換算係数(self, gray16_tif, rgb_png):
        assert compute_histogram(load_image(gray16_tif)).to_8bit_factor == pytest.approx(
            255 / 65535
        )
        assert compute_histogram(load_image(rgb_png)).to_8bit_factor is None

    def test_度数の合計は画素数と一致する(self, gray16_tif):
        result = compute_histogram(load_image(gray16_tif))
        image = load_image(gray16_tif)
        assert int(result.luminance.counts.sum()) == image.width * image.height

    def test_1bit画像でも壊れない(self, tmp_path):
        arr = np.array([[True, False], [False, True]])
        path = tmp_path / "bw.png"
        Image.fromarray(arr).save(path)
        result = compute_histogram(load_image(path))
        assert result.luminance.total == 4
        assert result.luminance.counts.size <= DISPLAY_BINS


class TestFallback:
    def test_cmykは表示用rgbから算出しフラグが立つ(self, tmp_path, rgb_array):
        path = tmp_path / "cmyk.tif"
        Image.fromarray(rgb_array).convert("CMYK").save(path)
        result = compute_histogram(load_image(path))
        assert result.from_display
        assert result.value_max == 255
        assert LUMINANCE_KEY in result.channels

    def test_パレット画像はインデックスではなく色から算出する(self, tmp_path, rgb_array):
        path = tmp_path / "pal.png"
        Image.fromarray(rgb_array).convert("P", palette=Image.Palette.ADAPTIVE).save(path)
        result = compute_histogram(load_image(path))
        assert result.from_display

    def test_通常のrgbはフラグが立たない(self, rgb_png):
        assert not compute_histogram(load_image(rgb_png)).from_display


class TestCache:
    def test_全体ヒストグラムは1度だけ計算される(self, rgb_png):
        image = load_image(rgb_png)
        first = cached_full_histogram(image)
        second = cached_full_histogram(image)
        assert first is second

    def test_画像ごとに独立している(self, rgb_png, gray16_tif):
        a = cached_full_histogram(load_image(rgb_png))
        b = cached_full_histogram(load_image(gray16_tif))
        assert a is not b


class TestSummaryRows:
    def test_統計行が揃っている(self, half_black_white):
        rows = dict(compute_histogram(half_black_white).luminance.summary_rows())
        assert set(rows) == {"平均", "中央値", "標準偏差", "最小", "最大", "画素数"}

    def test_16bitは8bit換算を併記する(self, gray16_tif):
        result = compute_histogram(load_image(gray16_tif))
        rows = dict(result.luminance.summary_rows(result.to_8bit_factor))
        assert "(" in rows["平均"]
