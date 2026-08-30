"""書き出しのテスト（仕様書 §2.6）。

非破壊の原則が守られていることをここで担保する。
"""

from __future__ import annotations

import hashlib

import pytest
from PIL import Image

from imgscope.exporter import (
    ExportError,
    export_warnings,
    prepare_exif,
    prepare_for_format,
    resolve_output_path,
    sanitize_filename,
    save_image,
)
from imgscope.geometry import Rect
from imgscope.image_model import load_image


class TestSanitize:
    """WSL2 で作ったファイルを Windows 側から開けない事故を防ぐ（§5.3）。"""

    @pytest.mark.parametrize("char", list('\\/:*?"<>|'))
    def test_windows禁止文字は置換される(self, char):
        assert char not in sanitize_filename(f"a{char}b")

    def test_予約名は避ける(self):
        assert sanitize_filename("CON.png") != "CON.png"
        assert sanitize_filename("com1.txt").lower() != "com1.txt"

    def test_予約名に似ているだけなら変えない(self):
        assert sanitize_filename("console.png") == "console.png"

    def test_末尾のドットと空白を落とす(self):
        assert sanitize_filename("name. ") == "name"
        assert not sanitize_filename("x ").endswith(" ")

    def test_空になったら潰れない(self):
        assert sanitize_filename("...") != ""

    def test_日本語は通す(self):
        assert sanitize_filename("画像_crop.png") == "画像_crop.png"


class TestResolveOutputPath:
    def test_衝突しなければそのまま(self, tmp_path):
        assert resolve_output_path(tmp_path, "a", "_crop", ".png").name == "a_crop.png"

    def test_衝突したら連番(self, tmp_path):
        (tmp_path / "a_crop.png").touch()
        assert resolve_output_path(tmp_path, "a", "_crop", ".png").name == "a_crop_2.png"

    def test_連番も衝突したら次へ(self, tmp_path):
        (tmp_path / "a_crop.png").touch()
        (tmp_path / "a_crop_2.png").touch()
        assert resolve_output_path(tmp_path, "a", "_crop", ".png").name == "a_crop_3.png"

    def test_大文字小文字を区別せず衝突判定する(self, tmp_path):
        """Windows/WSL2 と Linux の差を吸収する。最も厳しい側に合わせる。"""
        (tmp_path / "A_CROP.PNG").touch()
        assert resolve_output_path(tmp_path, "a", "_crop", ".png").name == "a_crop_2.png"

    def test_サフィックスもサニタイズされる(self, tmp_path):
        path = resolve_output_path(tmp_path, "a", "_cr:op", ".png")
        assert ":" not in path.name


class TestNonDestructive:
    """受け入れ条件 8.1-6: 元ファイルは一切変更されない。"""

    def test_元ファイルと同じパスへは書けない(self, rgb_png):
        img = load_image(rgb_png)
        with pytest.raises(ExportError):
            save_image(img.image, rgb_png, source_path=rgb_png)

    def test_既存ファイルは上書きしない(self, rgb_png, tmp_path):
        img = load_image(rgb_png)
        dest = tmp_path / "out.png"
        dest.write_bytes(b"existing")
        with pytest.raises(ExportError):
            save_image(img.image, dest, source_path=rgb_png)
        assert dest.read_bytes() == b"existing"

    def test_切り出しても元ファイルのハッシュが変わらない(self, rgb_png, tmp_path):
        before = hashlib.sha256(rgb_png.read_bytes()).hexdigest()
        img = load_image(rgb_png)
        save_image(img.cropped(Rect(0, 0, 10, 10)), tmp_path / "c.png", source_path=rgb_png)
        save_image(img.resized((20, 20)), tmp_path / "r.png", source_path=rgb_png)
        assert hashlib.sha256(rgb_png.read_bytes()).hexdigest() == before

    def test_書き出し失敗時に中間ファイルを残さない(self, rgb_png, tmp_path):
        img = load_image(rgb_png)
        missing_dir = tmp_path / "nope"
        with pytest.raises(ExportError):
            save_image(img.image, missing_dir / "x.png", source_path=rgb_png)
        assert not list(tmp_path.glob("*.part"))


class TestFormatConversion:
    def test_rgba_をjpegにすると警告が出る(self, rgba_png):
        img = load_image(rgba_png)
        messages = [w.message for w in export_warnings(img.image, "JPEG")]
        assert any("アルファ" in m for m in messages)

    def test_rgba_をjpegにすると白背景で合成される(self, rgba_png):
        img = load_image(rgba_png)
        prepared = prepare_for_format(img.image, "JPEG")
        assert prepared.mode == "RGB"

    def test_16bit_をjpegにすると警告が出る(self, gray16_tif):
        img = load_image(gray16_tif)
        messages = [w.message for w in export_warnings(img.image, "JPEG")]
        assert any("16bit" in m for m in messages)

    def test_16bit_をtiffで書くと16bitのまま(self, gray16_tif, tmp_path):
        img = load_image(gray16_tif)
        dest = save_image(
            img.cropped(Rect(0, 0, 40, 30)), tmp_path / "o.tif", source_path=gray16_tif
        )
        assert load_image(dest).bit_depth == 16

    def test_png_なら警告なし(self, rgba_png):
        img = load_image(rgba_png)
        assert export_warnings(img.image, "PNG") == []


class TestExifHandling:
    """正立で焼き込む以上、Orientation を残すと二重回転になる（§3.1）。"""

    def test_orientationは除去される(self, rotated_jpeg, tmp_path):
        img = load_image(rotated_jpeg)
        dest = save_image(
            img.cropped(Rect(0, 0, 50, 50)),
            tmp_path / "out.jpg",
            exif=img.exif,
            source_path=rotated_jpeg,
        )
        written = load_image(dest)
        assert written.orientation in (None, 1)
        assert not written.orientation_applied

    def test_prepare_exifはnoneを素通しする(self):
        assert prepare_exif(None, (10, 10)) is None

    def test_サイズタグが更新される(self, rotated_jpeg):
        img = load_image(rotated_jpeg)
        out = prepare_exif(img.exif, (321, 123))
        assert out is not None
        exif = Image.Exif()
        exif.load(out)
        assert exif.get(0x0112) is None
        ifd = exif.get_ifd(0x8769)
        assert ifd.get(0xA002) == 321
        assert ifd.get(0xA003) == 123


class TestIccProfile:
    def test_iccプロファイルが引き継がれる(self, tmp_path, rgb_array):
        from PIL import ImageCms

        src = tmp_path / "with_icc.png"
        profile = ImageCms.createProfile("sRGB")
        icc = ImageCms.ImageCmsProfile(profile).tobytes()
        Image.fromarray(rgb_array).save(src, icc_profile=icc)

        img = load_image(src)
        assert img.icc_profile
        dest = save_image(
            img.cropped(Rect(0, 0, 20, 20)),
            tmp_path / "out.png",
            icc_profile=img.icc_profile,
            source_path=src,
        )
        assert load_image(dest).icc_profile
