"""GUI の受け入れ条件を offscreen で確認する（仕様書 §8.1）。

Qt が使えない環境では qt_app フィクスチャがスキップする。
"""

from __future__ import annotations

import hashlib

import pytest
from PIL import Image

from imgscope.geometry import Rect


@pytest.fixture
def app_settings(qt_app, tmp_path):
    """実際のユーザー設定を汚さないよう、テスト専用のファイルに書かせる。

    QSettings.setPath による分離は効かないことがある（既定フォーマットの解決や
    キャッシュの絡みで実パスに落ちる）。保存先そのものを注入して確実に分ける。
    """
    from imgscope.settings import AppSettings

    return AppSettings.for_file(tmp_path / "imgscope-test.ini")


@pytest.fixture
def sample_dir(tmp_path, rgb_array):
    directory = tmp_path / "images"
    directory.mkdir()
    for n in (1, 2, 10):
        Image.fromarray(rgb_array).save(directory / f"img{n}.png")
    return directory


@pytest.fixture
def window(qt_app, app_settings, sample_dir):
    from imgscope.main import MainWindow

    win = MainWindow(app_settings)
    win.resize(1000, 700)
    win.open_path(sample_dir)
    qt_app.processEvents()
    yield win
    win.close()


class TestNavigation:
    """受け入れ条件 8.1-2。"""

    def test_位置インジケータが出る(self, window):
        assert window.lbl_position.text() == "1 / 3"

    def test_自然順で並ぶ(self, window):
        assert [p.name for p in window.navigator.files] == [
            "img1.png",
            "img2.png",
            "img10.png",
        ]

    def test_次へ進める(self, window, qt_app):
        window._navigate(1)
        qt_app.processEvents()
        assert window.lbl_position.text() == "2 / 3"
        assert window.navigator.current_path.name == "img2.png"

    def test_先頭で前へは動かない(self, window):
        window._navigate(-1)
        assert window.lbl_position.text() == "1 / 3"


class TestCursorAndProfiles:
    """受け入れ条件 8.1-3。"""

    def test_カーソル位置と画素値が更新される(self, window):
        window._on_cursor_moved(50, 30)
        assert window.lbl_cursor.text() == "(50, 30)"
        assert "R=" in window.lbl_value.text()

    def test_プロファイルが描かれる(self, window, qt_app):
        window._on_cursor_moved(50, 30)
        window._flush_profile_update()
        qt_app.processEvents()
        assert set(window.profiles.x_view._curves) >= {"R", "G", "B"}
        assert set(window.profiles.y_view._curves) >= {"R", "G", "B"}

    def test_カーソルが外れたら表示を戻す(self, window):
        window._on_cursor_moved(50, 30)
        window._on_cursor_left()
        assert window.lbl_cursor.text() == "—"


class TestZoomAndRender:
    def test_フィットと等倍(self, window):
        window.canvas.zoom_to_actual_size()
        assert window.lbl_zoom.text() == "100%"
        window.canvas.fit_to_window()
        assert window.lbl_zoom.text() != "100%"

    def test_描画が例外なく通る(self, window):
        from PySide6.QtGui import QPixmap

        for scale in (0.25, 1.0, 8.0, 20.0):
            window.canvas.set_zoom(scale)
            pixmap = QPixmap(window.canvas.size())
            window.canvas.render(pixmap)  # ピクセルグリッド・画素値の経路も通る
            assert not pixmap.isNull()

    def test_アルファ画像も描画できる(self, window, rgba_png, qt_app):
        window.open_path(rgba_png)
        qt_app.processEvents()
        from PySide6.QtGui import QPixmap

        pixmap = QPixmap(window.canvas.size())
        window.canvas.render(pixmap)
        assert window.current_image.has_alpha


class TestSelection:
    def test_選択するとクロップが有効になる(self, window):
        assert not window.act_crop.isEnabled()
        window.canvas.set_selection(Rect(10, 20, 60, 40))
        assert window.act_crop.isEnabled()
        assert "60x40" in window.lbl_selection.text()

    def test_情報パネルの数値入力に反映される(self, window):
        window.canvas.set_selection(Rect(10, 20, 60, 40))
        assert {k: s.value() for k, s in window.info._spins.items()} == {
            "x": 10,
            "y": 20,
            "w": 60,
            "h": 40,
        }

    def test_数値入力から選択範囲を変えられる(self, window):
        window.canvas.set_selection(Rect(0, 0, 10, 10))
        window.info._spins["w"].setValue(33)
        assert window.canvas.selection.w == 33

    def test_解除できる(self, window):
        window.canvas.set_selection(Rect(0, 0, 10, 10))
        window.canvas.clear_selection()
        assert window.canvas.selection is None
        assert not window.act_crop.isEnabled()


class TestKeepView:
    """本アプリの肝: 同じ位置・同じ倍率のまま次の画像へ（§2.2）。"""

    def test_保持onなら倍率と選択範囲が引き継がれる(self, window, qt_app):
        window.settings.keep_view_on_navigate = True
        window.canvas.set_zoom(4.0)
        window.canvas.set_selection(Rect(10, 20, 60, 40))
        before_scale = window.canvas.vt.scale
        window._navigate(1)
        qt_app.processEvents()
        assert window.canvas.vt.scale == pytest.approx(before_scale)
        assert window.canvas.selection == Rect(10, 20, 60, 40)

    def test_保持offならフィットに戻る(self, window, qt_app):
        window.settings.keep_view_on_navigate = False
        window.canvas.set_zoom(4.0)
        window._navigate(1)
        qt_app.processEvents()
        assert window.canvas.vt.scale != pytest.approx(4.0)


class TestExport:
    """受け入れ条件 8.1-4 / 8.1-5 / 8.1-6。"""

    def test_クロップ書き出し(self, window, sample_dir):
        from imgscope.export_dialog import CropExportDialog

        dialog = CropExportDialog(window.current_image, Rect(5, 5, 50, 30), window.settings)
        dialog._on_accept()
        assert dialog.result_path is not None
        assert dialog.result_path.name == "img1_crop.png"
        assert Image.open(dialog.result_path).size == (50, 30)

    def test_同じ操作を繰り返すと連番になる(self, window):
        from imgscope.export_dialog import CropExportDialog

        for expected in ("img1_crop.png", "img1_crop_2.png"):
            dialog = CropExportDialog(window.current_image, Rect(5, 5, 50, 30), window.settings)
            dialog._on_accept()
            assert dialog.result_path.name == expected

    def test_リサイズ書き出し(self, window):
        from imgscope.export_dialog import ResizeExportDialog

        dialog = ResizeExportDialog(window.current_image, window.settings, None)
        dialog.mode_percent.setChecked(True)
        dialog.percent_spin.setValue(50)
        assert "100 x 60" in dialog.preview_label.text()
        dialog._on_accept()
        assert Image.open(dialog.result_path).size == (100, 60)

    def test_選択範囲があればcropしてからresizeされる(self, window):
        from imgscope.export_dialog import ResizeExportDialog

        dialog = ResizeExportDialog(window.current_image, window.settings, Rect(0, 0, 100, 60))
        dialog.mode_wh.setChecked(True)
        dialog.width_spin.setValue(50)
        dialog._on_accept()
        assert Image.open(dialog.result_path).size == (50, 30)

    def test_書き出しても元ファイルは変わらない(self, window, sample_dir):
        from imgscope.export_dialog import CropExportDialog, ResizeExportDialog

        originals = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(sample_dir.glob("img*.png"))
        }
        crop = CropExportDialog(window.current_image, Rect(0, 0, 20, 20), window.settings)
        crop._on_accept()
        resize = ResizeExportDialog(window.current_image, window.settings, None)
        resize._on_accept()

        for name, digest in originals.items():
            assert hashlib.sha256((sample_dir / name).read_bytes()).hexdigest() == digest


class TestHistogramPanel:
    """§2.7。全体と選択範囲を並べて比べられること。"""

    def test_画像を開くとヒストグラムが描かれる(self, window):
        from imgscope.histogram import LUMINANCE_KEY

        panel = window.histogram
        assert panel.image is not None
        assert panel._whole is not None
        assert LUMINANCE_KEY in panel._whole.channels

    def test_既定は輝度のみ表示(self, window):
        from imgscope.histogram import LUMINANCE_KEY

        assert window.histogram._visible_channels() == [LUMINANCE_KEY]

    def test_rgb画像ならチャンネルを選べる(self, window):
        assert set(window.histogram._channel_boxes) >= {"R", "G", "B"}

    def test_選択すると選択範囲の分布が出る(self, window, qt_app):
        panel = window.histogram
        window.canvas.set_selection(Rect(0, 0, 50, 50))
        panel._recompute()
        qt_app.processEvents()
        assert panel._selected is not None
        assert panel._selected.luminance.total == 50 * 50

    def test_全体と選択範囲で平均が変わる(self, window, qt_app, tmp_path):
        """左半分が暗く右半分が明るい画像で、選択範囲の平均が全体と違うこと。"""
        import numpy as np
        from PIL import Image as PILImage

        directory = tmp_path / "contrast"
        directory.mkdir()
        arr = np.zeros((100, 200), np.uint8)
        arr[:, 100:] = 255
        PILImage.fromarray(arr).save(directory / "half.png")

        window.open_path(directory)
        qt_app.processEvents()
        window.canvas.set_selection(Rect(100, 0, 100, 100))
        window.histogram._recompute()
        qt_app.processEvents()

        panel = window.histogram
        assert panel._whole.luminance.mean == pytest.approx(127.5)
        assert panel._selected.luminance.mean == pytest.approx(255.0)

    def test_選択解除で選択範囲の分布が消える(self, window, qt_app):
        panel = window.histogram
        window.canvas.set_selection(Rect(0, 0, 50, 50))
        panel._recompute()
        window.canvas.clear_selection()
        panel._recompute()
        qt_app.processEvents()
        assert panel._selected is None

    def test_対数表示に切り替えられる(self, window, qt_app):
        window.histogram.log_check.setChecked(True)
        qt_app.processEvents()
        assert window.histogram.plot.getViewBox().state["logMode"][1]

    def test_表示対象を切り替えられる(self, window, qt_app):
        from imgscope.histogram_panel import MODE_SELECTION, MODE_WHOLE

        for mode in (MODE_WHOLE, MODE_SELECTION):
            window.histogram.mode_combo.setCurrentText(mode)
            window.histogram._recompute()
            qt_app.processEvents()
        assert window.histogram.mode_combo.currentText() == MODE_SELECTION

    def test_選択が無い状態で選択範囲モードにしても落ちない(self, window, qt_app):
        from imgscope.histogram_panel import MODE_SELECTION

        window.canvas.clear_selection()
        window.histogram.mode_combo.setCurrentText(MODE_SELECTION)
        window.histogram._recompute()
        qt_app.processEvents()
        assert "選択範囲がありません" in window.histogram.note_label.text()

    def test_hキーで表示を切り替えられる(self, window):
        assert window.act_toggle_histogram.isChecked()
        assert window.histogram.isVisibleTo(window)
        window.act_toggle_histogram.setChecked(False)
        assert not window.histogram.isVisibleTo(window)
        assert not window.settings.show_histogram

    def test_画像送りで再計算される(self, window, qt_app):
        first = window.histogram._whole
        window._navigate(1)
        qt_app.processEvents()
        window.histogram._recompute()
        assert window.histogram._whole is not first


class TestErrorHandling:
    def test_壊れた画像でも落ちない(self, qt_app, app_settings, tmp_path, rgb_array):
        from imgscope.main import MainWindow

        directory = tmp_path / "mixed"
        directory.mkdir()
        Image.fromarray(rgb_array).save(directory / "a.png")
        (directory / "b.png").write_bytes(b"broken")

        window = MainWindow(app_settings)
        window.open_path(directory)
        qt_app.processEvents()
        window._navigate(1)
        qt_app.processEvents()
        assert window.current_image is None
        assert window.lbl_position.text() == "2 / 2"  # 一覧からは消さない
        window.close()
