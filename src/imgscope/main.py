"""エントリポイントとメインウィンドウ（仕様書 §4）。"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QDragEnterEvent, QDropEvent, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from .canvas import ImageCanvas
from .export_dialog import CropExportDialog, ResizeExportDialog
from .geometry import Rect, view_to_image_f
from .histogram import cached_full_histogram
from .histogram_panel import HistogramPanel
from .image_model import LoadedImage
from .info_panel import InfoPanel
from .navigator import ImageNavigator
from .platform_support import reveal_in_file_manager
from .profiles import ProfilePanel
from .settings import AppSettings

APP_NAME = "imgscope"


class Toast(QFrame):
    """書き出し完了などを知らせる小さな通知（§2.6）。"""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            "QFrame { background:#2f4f34; border:1px solid #5c8a63; border-radius:5px; }"
            "QLabel { color:#dff5e1; }"
        )
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.button = QPushButton("フォルダを開く")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 7, 10, 7)
        layout.addWidget(self.label, 1)
        layout.addWidget(self.button)
        self.hide()

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        self._path: Path | None = None
        self.button.clicked.connect(self._reveal)

    def show_message(self, text: str, path: Path | None = None, msec: int = 7000) -> None:
        self.label.setText(text)
        self._path = path
        self.button.setVisible(path is not None)
        self.adjustSize()
        self._reposition()
        self.show()
        self.raise_()
        self._timer.start(msec)

    def _reveal(self) -> None:
        if self._path is not None and not reveal_in_file_manager(self._path):
            self.label.setText(f"フォルダを開けませんでした: {self._path.parent}")

    def _reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        self.move(
            max(10, parent.width() - self.width() - 20),
            max(10, parent.height() - self.height() - 20),
        )


class MainWindow(QMainWindow):
    def __init__(self, settings: AppSettings) -> None:
        super().__init__()
        self.settings = settings
        self.navigator = ImageNavigator(
            prefetch_radius=settings.prefetch_radius,
            prefetch_hook=self._warm_histogram,
        )
        self.current_image: LoadedImage | None = None

        self.setWindowTitle(APP_NAME)
        self.setAcceptDrops(True)
        self.resize(1280, 860)

        self.canvas = ImageCanvas()
        self.canvas.show_pixel_values = settings.show_pixel_values
        self.canvas.force_pixel_grid = settings.force_pixel_grid
        self.profiles = ProfilePanel()
        self.info = InfoPanel()
        self.histogram = HistogramPanel(settings.histogram_interval_ms)
        self.toast = Toast(self)

        self._build_layout()
        self._build_toolbar()
        self._build_statusbar()
        self._connect()

        # プロファイル更新のスロットル（§2.3）
        self._profile_timer = QTimer(self)
        self._profile_timer.setSingleShot(True)
        self._profile_timer.setInterval(settings.profile_interval_ms)
        self._profile_timer.timeout.connect(self._flush_profile_update)
        self._pending_cursor: tuple[int, int] | None = None
        self._last_cursor: tuple[int, int] | None = None

        self._restore_window_state()
        self._update_actions()

    # ------------------------------------------------------------ 構築

    def _build_layout(self) -> None:
        left = QWidget()
        grid = QGridLayout(left)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(2)
        grid.addWidget(self.canvas, 0, 0)
        grid.addWidget(self.profiles.y_view, 0, 1)
        grid.addWidget(self.profiles, 1, 0)
        grid.setColumnStretch(0, 1)
        grid.setRowStretch(0, 1)

        # 右列は情報パネルとヒストグラムを縦に並べ、境界をドラッグで動かせるようにする
        self.right_splitter = QSplitter(Qt.Orientation.Vertical)
        self.right_splitter.addWidget(self.info)
        self.right_splitter.addWidget(self.histogram)
        self.right_splitter.setStretchFactor(0, 1)
        self.right_splitter.setStretchFactor(1, 0)
        self.right_splitter.setSizes([520, 300])

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(left)
        self.splitter.addWidget(self.right_splitter)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self.splitter.setSizes([950, 330])

        container = QWidget()
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.splitter)
        self.setCentralWidget(container)

        self.profiles.setVisible(self.settings.show_profiles)
        self.profiles.y_view.setVisible(self.settings.show_profiles)
        self.info.setVisible(self.settings.show_info)
        self.histogram.setVisible(self.settings.show_histogram)

    def _build_toolbar(self) -> None:
        bar = QToolBar("メイン")
        bar.setObjectName("main_toolbar")  # saveState() が要求する
        bar.setMovable(False)
        self.addToolBar(bar)

        self.act_open_files = QAction("ファイルを開く…", self)
        self.act_open_files.setShortcut(QKeySequence.StandardKey.Open)
        self.act_open_files.triggered.connect(self._open_file_dialog)

        self.act_open_dir = QAction("フォルダを開く…", self)
        self.act_open_dir.triggered.connect(self._open_dir_dialog)

        self.act_prev = QAction("◀ 前", self)
        self.act_prev.setShortcut(Qt.Key.Key_Left)
        self.act_prev.triggered.connect(lambda: self._navigate(-1))

        self.act_next = QAction("次 ▶", self)
        self.act_next.setShortcut(Qt.Key.Key_Right)
        self.act_next.triggered.connect(lambda: self._navigate(1))

        self.act_first = QAction("先頭", self)
        self.act_first.setShortcut(Qt.Key.Key_Home)
        self.act_first.triggered.connect(lambda: self._goto(0))

        self.act_last = QAction("末尾", self)
        self.act_last.setShortcut(Qt.Key.Key_End)
        self.act_last.triggered.connect(lambda: self._goto(self.navigator.count - 1))

        self.act_crop = QAction("クロップ書出", self)
        self.act_crop.setShortcut(QKeySequence("Ctrl+E"))
        self.act_crop.triggered.connect(self._export_crop)

        self.act_resize = QAction("リサイズ", self)
        self.act_resize.setShortcut(QKeySequence("Ctrl+R"))
        self.act_resize.triggered.connect(self._export_resize)

        self.act_select_all = QAction("全体を選択", self)
        self.act_select_all.setShortcut(QKeySequence.StandardKey.SelectAll)
        self.act_select_all.triggered.connect(self.canvas.select_all)

        self.act_clear_selection = QAction("選択解除", self)
        self.act_clear_selection.setShortcut(Qt.Key.Key_Escape)
        self.act_clear_selection.triggered.connect(self.canvas.clear_selection)

        self.act_keep_view = QAction("同倍率・同範囲を保持", self)
        self.act_keep_view.setCheckable(True)
        self.act_keep_view.setChecked(self.settings.keep_view_on_navigate)
        self.act_keep_view.setShortcut(QKeySequence("L"))
        self.act_keep_view.toggled.connect(self._on_keep_view_toggled)

        self.act_fit = QAction("フィット", self)
        self.act_fit.setShortcut(QKeySequence("0"))
        self.act_fit.triggered.connect(self.canvas.fit_to_window)

        self.act_actual = QAction("100%", self)
        self.act_actual.setShortcut(QKeySequence("1"))
        self.act_actual.triggered.connect(self.canvas.zoom_to_actual_size)

        self.act_zoom_in = QAction("拡大", self)
        self.act_zoom_in.setShortcuts([QKeySequence("+"), QKeySequence("=")])
        self.act_zoom_in.triggered.connect(lambda: self.canvas.zoom_by(1.25))

        self.act_zoom_out = QAction("縮小", self)
        self.act_zoom_out.setShortcut(QKeySequence("-"))
        self.act_zoom_out.triggered.connect(lambda: self.canvas.zoom_by(1 / 1.25))

        self.act_toggle_profiles = QAction("プロファイル表示", self)
        self.act_toggle_profiles.setCheckable(True)
        self.act_toggle_profiles.setChecked(self.settings.show_profiles)
        self.act_toggle_profiles.setShortcut(QKeySequence("P"))
        self.act_toggle_profiles.toggled.connect(self._on_toggle_profiles)

        self.act_toggle_info = QAction("情報パネル表示", self)
        self.act_toggle_info.setCheckable(True)
        self.act_toggle_info.setChecked(self.settings.show_info)
        self.act_toggle_info.setShortcut(QKeySequence("I"))
        self.act_toggle_info.toggled.connect(self._on_toggle_info)

        self.act_toggle_histogram = QAction("ヒストグラム表示", self)
        self.act_toggle_histogram.setCheckable(True)
        self.act_toggle_histogram.setChecked(self.settings.show_histogram)
        self.act_toggle_histogram.setShortcut(QKeySequence("H"))
        self.act_toggle_histogram.toggled.connect(self._on_toggle_histogram)

        self.act_toggle_grid = QAction("ピクセルグリッド", self)
        self.act_toggle_grid.setCheckable(True)
        self.act_toggle_grid.setChecked(self.settings.force_pixel_grid)
        self.act_toggle_grid.setShortcut(QKeySequence("G"))
        self.act_toggle_grid.toggled.connect(self._on_toggle_grid)

        bar.addAction(self.act_open_files)
        bar.addAction(self.act_open_dir)
        bar.addSeparator()
        bar.addAction(self.act_prev)
        bar.addAction(self.act_next)
        bar.addSeparator()
        bar.addAction(self.act_crop)
        bar.addAction(self.act_resize)
        bar.addSeparator()
        bar.addAction(self.act_keep_view)
        bar.addAction(self.act_fit)
        bar.addAction(self.act_actual)

        for action in (
            self.act_first,
            self.act_last,
            self.act_select_all,
            self.act_clear_selection,
            self.act_zoom_in,
            self.act_zoom_out,
            self.act_toggle_profiles,
            self.act_toggle_info,
            self.act_toggle_histogram,
            self.act_toggle_grid,
        ):
            self.addAction(action)

    def _build_statusbar(self) -> None:
        status = QStatusBar()
        self.setStatusBar(status)
        mono = "font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;"

        self.lbl_position = QLabel("0 / 0")
        self.lbl_cursor = QLabel("—")
        self.lbl_value = QLabel("—")
        self.lbl_zoom = QLabel("—")
        self.lbl_selection = QLabel("選択なし")
        for lbl in (
            self.lbl_cursor,
            self.lbl_value,
            self.lbl_zoom,
            self.lbl_selection,
            self.lbl_position,
        ):
            lbl.setStyleSheet(mono)

        status.addWidget(self.lbl_cursor)
        status.addWidget(self.lbl_value, 1)
        status.addPermanentWidget(self.lbl_selection)
        status.addPermanentWidget(self.lbl_zoom)
        status.addPermanentWidget(self.lbl_position)

    def _connect(self) -> None:
        self.canvas.cursorMoved.connect(self._on_cursor_moved)
        self.canvas.cursorLeft.connect(self._on_cursor_left)
        self.canvas.selectionChanged.connect(self._on_selection_changed)
        self.canvas.viewChanged.connect(self._on_view_changed)
        self.info.selectionEdited.connect(self.canvas.set_selection)
        self.info.selectAllRequested.connect(self.canvas.select_all)
        self.info.clearSelectionRequested.connect(self.canvas.clear_selection)

    # ------------------------------------------------------------ 開く

    def _open_file_dialog(self) -> None:
        start = str(self.settings.last_open_dir or Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self,
            "画像を開く",
            start,
            "画像 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;すべて (*)",
        )
        if path:
            self.open_path(Path(path))

    def _open_dir_dialog(self) -> None:
        start = str(self.settings.last_open_dir or Path.home())
        path = QFileDialog.getExistingDirectory(self, "フォルダを開く", start)
        if path:
            self.open_path(Path(path))

    def open_path(self, path: Path) -> None:
        if not self.navigator.open_path(path):
            QMessageBox.information(self, APP_NAME, f"対応する画像が見つかりませんでした:\n{path}")
            return
        self.settings.last_open_dir = path if path.is_dir() else path.parent
        self._show_current(keep_view=False)
        self.navigator.prefetch()

    # ------------------------------------------------------------ 表示

    def _warm_histogram(self, image: LoadedImage) -> None:
        """先読みスレッドで全体ヒストグラムを計算しておく。

        画像を開いた瞬間に計算すると 4000x3000 で 70ms 前後かかり、先読みで
        稼いだ速さを打ち消してしまう。パネルを表示しているときだけ温める。
        NumPy の計算なので GIL を長く握らず、UI の応答を妨げない。
        """
        if self.settings.show_histogram:
            cached_full_histogram(image)

    def _navigate(self, delta: int) -> None:
        if not self.navigator.can_move(delta):
            self.statusBar().showMessage("先頭です" if delta < 0 else "末尾です", 1500)
            return
        self.navigator.move(delta)
        self._show_current(keep_view=self.settings.keep_view_on_navigate)

    def _goto(self, index: int) -> None:
        if self.navigator.goto(index):
            self._show_current(keep_view=self.settings.keep_view_on_navigate)

    def _show_current(self, keep_view: bool) -> None:
        image, error = self.navigator.load_current()
        self.current_image = image

        self.canvas.set_image(image, keep_view=keep_view)
        self.profiles.set_image(image)
        self.info.set_image(image, error)
        self.histogram.set_image(image)
        self.lbl_position.setText(self.navigator.position_text())

        path = self.navigator.current_path
        if image is not None:
            self.setWindowTitle(f"{path.name} — {APP_NAME}")
        elif path is not None:
            self.setWindowTitle(f"{path.name}（読み込めません） — {APP_NAME}")
            self.statusBar().showMessage(f"読み込めませんでした: {error}", 6000)

        self._on_view_changed()
        self._update_actions()
        if self._last_cursor is not None:
            self._queue_profile_update(*self._last_cursor)

    def _update_actions(self) -> None:
        has_image = self.current_image is not None
        self.act_prev.setEnabled(self.navigator.can_move(-1))
        self.act_next.setEnabled(self.navigator.can_move(1))
        self.act_resize.setEnabled(has_image)
        self.act_select_all.setEnabled(has_image)
        self.act_crop.setEnabled(has_image and self.canvas.selection is not None)

    # ------------------------------------------------------------ カーソル追従

    def _on_cursor_moved(self, x: int, y: int) -> None:
        if x < 0 or y < 0:
            self._on_cursor_left()
            return
        self._last_cursor = (x, y)
        self.lbl_cursor.setText(f"({x}, {y})")
        image = self.current_image
        if image is None:
            return
        pixel = image.pixel(x, y)
        if pixel is None:
            return
        self.lbl_value.setText(pixel.raw_text())
        self.info.set_cursor((f"({x}, {y})", pixel.raw_text(), f"{pixel.luminance:.1f}"))
        self._queue_profile_update(x, y)

    def _on_cursor_left(self) -> None:
        self.lbl_cursor.setText("—")
        self.lbl_value.setText("—")
        self.info.set_cursor(None)

    def _queue_profile_update(self, x: int, y: int) -> None:
        """スロットルしてプロファイルを更新する（§2.3）。"""
        self._pending_cursor = (x, y)
        if not self._profile_timer.isActive():
            self._profile_timer.start()

    def _flush_profile_update(self) -> None:
        if self._pending_cursor is None or self.current_image is None:
            return
        x, y = self._pending_cursor
        self._pending_cursor = None
        self.profiles.update_at(x, y)

    # ------------------------------------------------------------ 選択・ビュー

    def _on_selection_changed(self, rect: Rect | None) -> None:
        self.info.set_selection(rect)
        self.histogram.set_selection(rect)
        if rect is None:
            self.lbl_selection.setText("選択なし")
        else:
            self.lbl_selection.setText(f"選択 {rect.w}x{rect.h} @({rect.x},{rect.y})")
        self._update_actions()

    def _on_view_changed(self) -> None:
        self.lbl_zoom.setText(f"{self.canvas.zoom_percent:.0f}%")
        image = self.current_image
        if image is None:
            return
        vt = self.canvas.vt
        x0, y0 = view_to_image_f(vt, 0, 0)
        x1, y1 = view_to_image_f(vt, self.canvas.width(), self.canvas.height())
        self.profiles.set_index_ranges(
            max(0.0, x0),
            min(float(image.width - 1), x1),
            max(0.0, y0),
            min(float(image.height - 1), y1),
        )

    def _on_keep_view_toggled(self, checked: bool) -> None:
        self.settings.keep_view_on_navigate = checked

    def _on_toggle_profiles(self, checked: bool) -> None:
        self.settings.show_profiles = checked
        self.profiles.setVisible(checked)
        self.profiles.y_view.setVisible(checked)

    def _on_toggle_info(self, checked: bool) -> None:
        self.settings.show_info = checked
        self.info.setVisible(checked)

    def _on_toggle_histogram(self, checked: bool) -> None:
        self.settings.show_histogram = checked
        self.histogram.setVisible(checked)

    def _on_toggle_grid(self, checked: bool) -> None:
        self.settings.force_pixel_grid = checked
        self.canvas.force_pixel_grid = checked
        self.canvas.update()

    # ------------------------------------------------------------ 書き出し

    def _export_crop(self) -> None:
        image = self.current_image
        rect = self.canvas.selection
        if image is None or rect is None:
            self.statusBar().showMessage("先に範囲を選択してください", 2500)
            return
        dialog = CropExportDialog(image, rect, self.settings)
        if dialog.exec() and dialog.result_path is not None:
            self._after_export(dialog.result_path)

    def _export_resize(self) -> None:
        image = self.current_image
        if image is None:
            return
        dialog = ResizeExportDialog(image, self.settings, self.canvas.selection)
        if dialog.exec() and dialog.result_path is not None:
            self._after_export(dialog.result_path)

    def _after_export(self, path: Path) -> None:
        self.toast.show_message(f"書き出しました: {path.name}", path)
        self.statusBar().showMessage(f"書き出しました: {path}", 6000)
        # 出力先が現在のフォルダなら一覧に反映する
        if self.navigator.directory and path.parent == self.navigator.directory:
            current = self.navigator.current_path
            self.navigator.open_path(current or path)
            self.lbl_position.setText(self.navigator.position_text())
            self._update_actions()

    # ------------------------------------------------------------ D&D・終了

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if not urls:
            return
        self.open_path(Path(urls[0].toLocalFile()))
        event.acceptProposedAction()

    def resizeEvent(self, event) -> None:  # noqa: N802, ANN001
        super().resizeEvent(event)
        self.toast._reposition()

    def _restore_window_state(self) -> None:
        geometry = self.settings.window_geometry()
        if geometry:
            self.restoreGeometry(geometry)
        state = self.settings.window_state()
        if state:
            self.restoreState(state)

    def closeEvent(self, event) -> None:  # noqa: N802, ANN001
        self.settings.save_window_state(self.saveGeometry().data(), self.saveState().data())
        self.settings.sync()
        self.navigator.shutdown()
        super().closeEvent(event)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_NAME)

    settings = AppSettings()
    window = MainWindow(settings)
    window.show()

    for arg in argv[1:]:
        candidate = Path(arg)
        if candidate.exists():
            window.open_path(candidate)
            break

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
