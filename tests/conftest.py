"""テスト共通のフィクスチャ。"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def rgb_array() -> np.ndarray:
    """横方向にRの階調、縦方向にGの階調を持つ 200x120 の画像。"""
    arr = np.zeros((120, 200, 3), np.uint8)
    arr[:, :, 0] = (np.arange(200) % 256).astype(np.uint8)[None, :]
    arr[:, :, 1] = (np.arange(120) % 256).astype(np.uint8)[:, None]
    arr[:, :, 2] = 64
    return arr


@pytest.fixture
def rgb_png(tmp_path, rgb_array):
    path = tmp_path / "sample.png"
    Image.fromarray(rgb_array).save(path)
    return path


@pytest.fixture
def gray16_tif(tmp_path):
    data = (np.arange(120 * 200, dtype=np.uint32).reshape(120, 200) * 3).astype(np.uint16)
    path = tmp_path / "gray16.tif"
    Image.fromarray(data).save(path)
    return path


@pytest.fixture
def rotated_jpeg(tmp_path, rgb_array):
    """EXIF Orientation=6（時計回り90度が必要）を持つ横長のJPEG。"""
    path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.fromarray(rgb_array).save(path, exif=exif.tobytes(), quality=95)
    return path


@pytest.fixture
def rgba_png(tmp_path, rgb_array):
    path = tmp_path / "alpha.png"
    rgba = np.dstack([rgb_array, np.full(rgb_array.shape[:2], 128, np.uint8)])
    Image.fromarray(rgba, "RGBA").save(path)
    return path


@pytest.fixture(scope="session")
def qt_app():
    """QApplication。Qt が使えない環境ではテストをスキップする。

    Linux では Qt の system 依存（scripts/setup-linux.sh）が未導入だと import に
    失敗する。その場合でも純ロジックのテストは動かしたいので、ここで握る。
    """
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as e:  # pragma: no cover - 環境依存
        pytest.skip(f"Qt を import できません（scripts/setup-linux.sh 未実行？）: {e}")

    app = QApplication.instance() or QApplication([])
    yield app
