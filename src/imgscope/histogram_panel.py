"""ヒストグラムパネル（仕様書 §2.7）。

全体と選択範囲の輝度分布を重ねて見られるようにしてある。
「この範囲は画像全体と比べて明るいのか」が一目で分かるのが狙い。
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from .geometry import Rect
from .histogram import (
    LUMINANCE_KEY,
    HistogramResult,
    cached_full_histogram,
    compute_histogram,
)
from .image_model import LoadedImage
from .profiles import CHANNEL_COLORS

MODE_WHOLE = "全体"
MODE_SELECTION = "選択範囲"
MODE_BOTH = "全体 + 選択範囲"

_MONO = "font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;"
_WHOLE_PEN = "#8a8a90"


class HistogramPanel(QWidget):
    """輝度・RGB の分布と統計量を表示する。"""

    def __init__(self, interval_ms: int = 120, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.image: LoadedImage | None = None
        self.selection: Rect | None = None
        self._whole: HistogramResult | None = None
        self._selected: HistogramResult | None = None

        # 選択範囲のドラッグ中に毎フレーム計算しないよう間引く
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self._recompute)

        # 画像送りの経路から再描画を外すためのタイマー。
        # 値の計算は先読みで温めてあるので速いが、pyqtgraph の再描画は
        # 4000x3000 の画像送りに 40ms 前後を上乗せしてしまう。画像を先に
        # 出して、ヒストグラムは次のイベントループで描く（§2.2 のサクサク感を守る）。
        self._redraw_timer = QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(0)
        self._redraw_timer.timeout.connect(self._redraw)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems([MODE_BOTH, MODE_WHOLE, MODE_SELECTION])
        self.mode_combo.currentTextChanged.connect(self._schedule)

        self.log_check = QCheckBox("対数")
        self.log_check.setToolTip("度数を対数目盛にする。暗部・明部の少数の画素を見るとき")
        self.log_check.toggled.connect(self._redraw)

        self.plot = pg.PlotWidget()
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        self.plot.getViewBox().setMouseEnabled(x=False, y=False)
        self.plot.setMinimumHeight(130)
        self.plot.setLabel("bottom", "値")

        self._channel_boxes: dict[str, QCheckBox] = {}
        self._channel_row = QHBoxLayout()
        self._channel_row.setContentsMargins(0, 0, 0, 0)
        self._channel_row.setSpacing(8)
        self._channel_row.addStretch(1)

        self.note_label = QLabel()
        self.note_label.setWordWrap(True)
        self.note_label.setStyleSheet("color:#ffd479; font-size:11px;")
        self.note_label.hide()

        self.stats_grid = QGridLayout()
        self.stats_grid.setContentsMargins(2, 2, 2, 2)
        self.stats_grid.setHorizontalSpacing(10)
        self.stats_grid.setVerticalSpacing(2)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(QLabel("対象"))
        top.addWidget(self.mode_combo, 1)
        top.addWidget(self.log_check)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 6)
        layout.setSpacing(4)
        layout.addLayout(top)
        layout.addLayout(self._channel_row)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.note_label)
        layout.addLayout(self.stats_grid)

    # ------------------------------------------------------------ 外部 API

    def set_image(self, image: LoadedImage | None) -> None:
        self.image = image
        self._whole = None
        self._selected = None
        self._rebuild_channel_boxes()
        # 値はすぐ確定させる（先読みで温まっていれば即座に返る）が、
        # 描画は画像が表示されたあとに回す
        self._timer.stop()
        self._compute()
        self._redraw_timer.start()

    def set_selection(self, rect: Rect | None) -> None:
        self.selection = rect
        self._selected = None
        self._schedule()

    def set_interval(self, interval_ms: int) -> None:
        self._timer.setInterval(interval_ms)

    # ------------------------------------------------------------ 内部

    def _rebuild_channel_boxes(self) -> None:
        for box in self._channel_boxes.values():
            self._channel_row.removeWidget(box)
            box.deleteLater()
        self._channel_boxes.clear()

        if self.image is None:
            return

        names = [LUMINANCE_KEY]
        if self.image.is_rgb_like:
            names += ["R", "G", "B"]

        for name in names:
            box = QCheckBox(name)
            # 既定は輝度のみ。RGBも全部出すと重なって読めない
            box.setChecked(name == LUMINANCE_KEY)
            box.setStyleSheet(f"QCheckBox {{ color: {CHANNEL_COLORS.get(name, '#ddd')}; }}")
            box.toggled.connect(self._redraw)
            self._channel_row.insertWidget(self._channel_row.count() - 1, box)
            self._channel_boxes[name] = box

    def _visible_channels(self) -> list[str]:
        return [name for name, box in self._channel_boxes.items() if box.isChecked()]

    def _schedule(self, immediate: bool = False) -> None:
        if immediate:
            self._timer.stop()
            self._recompute()
            return
        if not self._timer.isActive():
            self._timer.start()

    def _compute(self) -> None:
        """必要な領域のヒストグラムを揃える。描画はしない。"""
        if self.image is None:
            self._whole = self._selected = None
            return

        mode = self.mode_combo.currentText()
        needs_whole = mode in (MODE_WHOLE, MODE_BOTH)
        needs_selection = mode in (MODE_SELECTION, MODE_BOTH)

        if needs_whole and self._whole is None:
            self._whole = cached_full_histogram(self.image)

        if needs_selection and self._selected is None and self.selection is not None:
            try:
                self._selected = compute_histogram(self.image, self.selection)
            except ValueError:
                self._selected = None

    def _recompute(self) -> None:
        self._compute()
        self._redraw()

    def _redraw(self) -> None:
        self.plot.clear()
        self._clear_stats()

        if self.image is None:
            self.note_label.hide()
            return

        mode = self.mode_combo.currentText()
        channels = self._visible_channels()
        self.plot.setLogMode(y=self.log_check.isChecked())

        shown: list[tuple[str, HistogramResult, bool]] = []
        if mode in (MODE_WHOLE, MODE_BOTH) and self._whole is not None:
            shown.append((MODE_WHOLE, self._whole, mode == MODE_BOTH))
        if mode in (MODE_SELECTION, MODE_BOTH) and self._selected is not None:
            shown.append((MODE_SELECTION, self._selected, False))

        if not shown:
            self.note_label.setText(
                "選択範囲がありません。キャンバスでドラッグして範囲を選んでください。"
                if mode == MODE_SELECTION
                else ""
            )
            self.note_label.setVisible(bool(self.note_label.text()))
            return

        for label, result, as_backdrop in shown:
            self._plot_result(result, channels, label, as_backdrop)

        first = shown[0][1]
        self.plot.setXRange(0, first.value_max + 1, padding=0)
        self._render_stats(shown, channels)

        notes = []
        if first.from_display:
            notes.append("生値が明るさを表さないモードのため、表示用RGBから算出しています")
        self.note_label.setText(" / ".join(notes))
        self.note_label.setVisible(bool(notes))

    def _plot_result(
        self,
        result: HistogramResult,
        channels: list[str],
        label: str,
        as_backdrop: bool,
    ) -> None:
        for name in channels:
            stats = result.channels.get(name)
            if stats is None:
                continue
            counts = stats.counts.astype(np.float64)
            if as_backdrop:
                # 「全体」は塗りつぶしの背景として薄く敷く
                pen = pg.mkPen(_WHOLE_PEN, width=1)
                brush = pg.mkBrush(138, 138, 144, 70)
            else:
                color = CHANNEL_COLORS.get(name, "#dddddd")
                pen = pg.mkPen(color, width=2 if label == MODE_SELECTION else 1)
                brush = None if label == MODE_SELECTION else pg.mkBrush(*_rgba(color, 90))
            self.plot.plot(
                stats.edges,
                counts,
                stepMode="center",
                pen=pen,
                fillLevel=0 if brush is not None else None,
                brush=brush,
                name=f"{label} {name}",
            )

    # ------------------------------------------------------------ 統計テーブル

    def _clear_stats(self) -> None:
        while self.stats_grid.count():
            item = self.stats_grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _render_stats(
        self, shown: list[tuple[str, HistogramResult, bool]], channels: list[str]
    ) -> None:
        # 統計は輝度を主役にする。輝度が無ければ最初の系列
        key = LUMINANCE_KEY if LUMINANCE_KEY in channels else (channels[0] if channels else None)
        if key is None:
            return

        columns = [(label, result) for label, result, _ in shown if key in result.channels]
        if not columns:
            return

        factor = columns[0][1].to_8bit_factor
        header = QLabel(f"{key}の統計" + ("（括弧内は8bit換算）" if factor else ""))
        header.setStyleSheet("color:#999; font-size:11px;")
        self.stats_grid.addWidget(header, 0, 0, 1, len(columns) + 1)

        if len(columns) > 1:
            for col, (label, _) in enumerate(columns, start=1):
                title = QLabel(label)
                title.setStyleSheet("color:#8fd3ff; font-size:11px;")
                title.setAlignment(Qt.AlignmentFlag.AlignRight)
                self.stats_grid.addWidget(title, 1, col)

        offset = 2 if len(columns) > 1 else 1
        rows = columns[0][1].channels[key].summary_rows(factor)
        for row_index, (name, _) in enumerate(rows):
            self.stats_grid.addWidget(QLabel(name), offset + row_index, 0)

        for col, (_, result) in enumerate(columns, start=1):
            for row_index, (_, value) in enumerate(result.channels[key].summary_rows(factor)):
                label_widget = QLabel(value)
                label_widget.setStyleSheet(_MONO)
                label_widget.setAlignment(Qt.AlignmentFlag.AlignRight)
                self.stats_grid.addWidget(label_widget, offset + row_index, col)

        self.stats_grid.setColumnStretch(len(columns), 1)


def _rgba(color: str, alpha: int) -> tuple[int, int, int, int]:
    color = color.lstrip("#")
    return (int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16), alpha)
