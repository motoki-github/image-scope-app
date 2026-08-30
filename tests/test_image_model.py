"""画像モデルのテスト（仕様書 §3）。"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from imgscope.geometry import Rect
from imgscope.image_model import ImageLoadError, load_image


class TestExifOrientation:
    """見えているものと切り出せるものが一致すること（§3.1 / 受け入れ条件 8.1-7）。"""

    def test_orientation6_で縦横が入れ替わる(self, rotated_jpeg):
        img = load_image(rotated_jpeg)
        assert img.original_size == (200, 120)
        assert img.size == (120, 200)  # 正立後
        assert img.orientation == 6
        assert img.orientation_applied

    def test_正立後の座標で切り出せる(self, rotated_jpeg):
        img = load_image(rotated_jpeg)
        # 正立後の幅は 120。その範囲の矩形が有効であること
        cropped = img.cropped(Rect(0, 0, 120, 50))
        assert cropped.size == (120, 50)

    def test_メタ情報のwhは正立後の値(self, rotated_jpeg):
        img = load_image(rotated_jpeg)
        rows = dict(img.meta_rows())
        assert rows["解像度"] == "120 x 200"

    def test_回転を適用したらバッジが出る(self, rotated_jpeg):
        img = load_image(rotated_jpeg)
        assert any("EXIF回転" in b for b in img.badges())

    def test_回転なしならバッジは出ない(self, rgb_png):
        assert not any("EXIF回転" in b for b in load_image(rgb_png).badges())


class TestBitDepth:
    """16bit を 8bit に丸めてしまわないこと（§3.2 / 受け入れ条件 8.1-8）。"""

    def test_16bit_は生値のまま読める(self, gray16_tif):
        img = load_image(gray16_tif)
        assert img.bit_depth == 16
        assert img.max_value == 65535
        assert img.data.dtype == np.uint16

    def test_16bit_の画素値は0_65535のレンジ(self, gray16_tif):
        img = load_image(gray16_tif)
        px = img.pixel(100, 60)
        assert px.raw[0] > 255  # 8bit に丸められていない

    def test_表示用は8bitに落ちる(self, gray16_tif):
        img = load_image(gray16_tif)
        assert img.display.dtype == np.uint8

    def test_プロファイルも生値(self, gray16_tif):
        img = load_image(gray16_tif)
        profile = img.row_profile(60)
        assert profile["Gray"].max() > 255

    def test_8bit_rgb_は表示用配列を共有してメモリを二重に持たない(self, rgb_png):
        img = load_image(rgb_png)
        assert img.display is img.data


class TestFileHandle:
    """表示中でも元ファイルを操作できること（§3.6 / 受け入れ条件 8.1-9）。"""

    def test_読み込み後にリネームできる(self, rgb_png):
        img = load_image(rgb_png)  # アプリが表示中の状態を模す
        renamed = rgb_png.with_name("renamed.png")
        rgb_png.rename(renamed)  # ハンドルが残っていると Windows/WSL2 で失敗する
        assert renamed.exists()
        assert img.pixel(0, 0) is not None  # 画像はメモリ上で健在

    def test_読み込み後に削除できる(self, rgb_png):
        img = load_image(rgb_png)
        rgb_png.unlink()
        assert not rgb_png.exists()
        # 画像はメモリ上に残っていて使える
        assert img.pixel(0, 0) is not None

    def test_ファイルを消しても切り出せる(self, rgb_png):
        img = load_image(rgb_png)
        rgb_png.unlink()
        assert img.cropped(Rect(0, 0, 10, 10)).size == (10, 10)


class TestPixelAndProfile:
    def test_画素値が正しい(self, rgb_png, rgb_array):
        img = load_image(rgb_png)
        px = img.pixel(50, 30)
        assert tuple(int(v) for v in px.raw) == tuple(int(v) for v in rgb_array[30, 50])

    def test_範囲外はnone(self, rgb_png):
        img = load_image(rgb_png)
        assert img.pixel(-1, 0) is None
        assert img.pixel(0, img.height) is None

    def test_輝度はbt601(self, rgb_png):
        img = load_image(rgb_png)
        px = img.pixel(10, 10)
        r, g, b = px.rgb8[:3]
        assert px.luminance == pytest.approx(0.299 * r + 0.587 * g + 0.114 * b)

    def test_行プロファイルの長さは画像幅(self, rgb_png):
        img = load_image(rgb_png)
        profile = img.row_profile(10)
        assert set(profile) == {"R", "G", "B"}
        assert profile["R"].size == img.width

    def test_列プロファイルの長さは画像高さ(self, rgb_png):
        img = load_image(rgb_png)
        assert img.column_profile(10)["G"].size == img.height

    def test_輝度系列を作れる(self, rgb_png):
        img = load_image(rgb_png)
        lum = img.luminance_of(img.row_profile(10))
        assert lum is not None and lum.size == img.width


class TestModes:
    def test_rgba_はアルファを保つ(self, rgba_png):
        img = load_image(rgba_png)
        assert img.has_alpha
        assert img.channel_names == ("R", "G", "B", "A")

    def test_グレースケール(self, tmp_path):
        path = tmp_path / "gray.png"
        Image.fromarray(np.arange(256, dtype=np.uint8).reshape(16, 16)).save(path)
        img = load_image(path)
        assert img.mode == "L"
        assert img.channel_names == ("Gray",)
        assert img.display.shape[2] == 3  # 表示用にはRGB化される

    def test_パレット画像(self, tmp_path, rgb_array):
        path = tmp_path / "pal.png"
        Image.fromarray(rgb_array).convert("P", palette=Image.Palette.ADAPTIVE).save(path)
        img = load_image(path)
        assert img.mode == "P"
        assert img.channel_names == ("Index",)
        assert img.display.shape[2] in (3, 4)

    def test_cmyk(self, tmp_path, rgb_array):
        path = tmp_path / "cmyk.tif"
        Image.fromarray(rgb_array).convert("CMYK").save(path)
        img = load_image(path)
        assert img.mode == "CMYK"
        assert img.channel_names == ("C", "M", "Y", "K")


class TestMultiPage:
    def test_複数ページなら1ページ目だけを扱いバッジを出す(self, tmp_path, rgb_array):
        path = tmp_path / "multi.tif"
        first = Image.fromarray(rgb_array)
        second = Image.fromarray(rgb_array[::-1])
        first.save(path, save_all=True, append_images=[second])
        img = load_image(path)
        assert img.n_pages == 2
        assert any("ページ" in b for b in img.badges())


class TestCropResize:
    def test_切り出しサイズ(self, rgb_png):
        img = load_image(rgb_png)
        assert img.cropped(Rect(10, 20, 30, 40)).size == (30, 40)

    def test_1px切り出し(self, rgb_png):
        assert load_image(rgb_png).cropped(Rect(0, 0, 1, 1)).size == (1, 1)

    def test_右下端まで切り出せる(self, rgb_png):
        img = load_image(rgb_png)
        rect = Rect(img.width - 1, img.height - 1, 1, 1)
        assert img.cropped(rect).size == (1, 1)

    def test_はみ出した矩形はクランプされる(self, rgb_png):
        img = load_image(rgb_png)
        cropped = img.cropped(Rect(img.width - 5, 0, 50, 10))
        assert cropped.size == (5, 10)

    def test_完全に範囲外はエラー(self, rgb_png):
        img = load_image(rgb_png)
        with pytest.raises(ValueError):
            img.cropped(Rect(9999, 9999, 10, 10))

    def test_リサイズ(self, rgb_png):
        assert load_image(rgb_png).resized((50, 30)).size == (50, 30)

    def test_16bitのままリサイズできる(self, gray16_tif):
        img = load_image(gray16_tif)
        assert img.resized((50, 30)).mode == "I;16"

    def test_元画像は変更されない(self, rgb_png):
        img = load_image(rgb_png)
        before = img.size
        img.cropped(Rect(0, 0, 5, 5))
        img.resized((10, 10))
        assert img.size == before


class TestErrors:
    def test_壊れたファイルはimageloaderror(self, tmp_path):
        broken = tmp_path / "broken.png"
        broken.write_bytes(b"not an image at all")
        with pytest.raises(ImageLoadError):
            load_image(broken)

    def test_存在しないファイル(self, tmp_path):
        with pytest.raises(ImageLoadError):
            load_image(tmp_path / "nope.png")
