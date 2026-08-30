"""X / Y ラインプロファイル（仕様書 §2.3）。

pyqtgraph で描く。カーソル追従でリアルタイム更新するため、matplotlib より
軽い描画が要る。

Y軸（値の軸）のレンジは元の bit深度に固定する。自動スケールにすると画像を
送るたびにスケールが変わり、見比べができなくなるため。
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .image_model import LoadedImage

pg.setConfigOptions(antialias=False, background=(30, 30, 32), foreground=(200, 200, 200))

CHANNEL_COLORS: dict[str, str] = {
    "R": "#ff6b6b",
    "G": "#5fd98a",
    "B": "#6bb6ff",
    "A": "#b0b0b0",
    "Gray": "#dcdcdc",
    "Index": "#dcdcdc",
    "V": "#dcdcdc",
    "C": "#4dd2e6",
    "M": "#e64db5",
    "Y": "#e6d54d",
    "K": "#9a9a9a",
    "輝度": "#ffc857",
}
LUMINANCE_KEY = "輝度"


class ChannelSelector(QWidget):
    """プロファイルに表示する系列のon/off。"""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._boxes: dict[str, QCheckBox] = {}
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(8)
        self._layout = layout
        layout.addStretch(1)

    def set_channels(self, names: list[str], default_on: set[str] | None = None) -> None:
        for box in self._boxes.values():
            self._layout.removeWidget(box)
            box.deleteLater()
        self._boxes.clear()

        default_on = default_on if default_on is not None else set(names)
        for name in names:
            box = QCheckBox(name)
            box.setChecked(name in default_on)
            color = CHANNEL_COLORS.get(name, "#dddddd")
            box.setStyleSheet(f"QCheckBox {{ color: {color}; }}")
            box.toggled.connect(self.changed)
            self._layout.insertWidget(self._layout.count() - 1, box)
            self._boxes[name] = box

    def visible_channels(self) -> set[str]:
        return {name for name, box in self._boxes.items() if box.isChecked()}


class LineProfileView(QWidget):
    """1方向のラインプロファイル。

    orientation="x": カーソルがある「行」を横方向にプロットする。
    orientation="y": カーソルがある「列」を縦方向にプロットする（キャンバスと
                     縦位置を揃えるため、値を横軸・画像yを縦軸にして反転する）。
    """

    def __init__(self, orientation: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.orientation = orientation
        self.image: LoadedImage | None = None
        self._curves: dict[str, pg.PlotDataItem] = {}
        self._visible: set[str] = set()

        self.plot = pg.PlotWidget()
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        vb = self.plot.getViewBox()
        vb.setMouseEnabled(x=False, y=False)

        if orientation == "y":
            vb.invertY(True)
            self.plot.setMinimumWidth(150)
            self.plot.setMaximumWidth(240)
        else:
            self.plot.setMinimumHeight(110)
            self.plot.setMaximumHeight(190)

        title = QLabel("X プロファイル（行）" if orientation == "x" else "Y プロファイル（列）")
        title.setStyleSheet("color: #999; font-size: 11px; padding: 2px 4px;")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        layout.addWidget(title)
        layout.addWidget(self.plot, 1)

    # ------------------------------------------------------------ 設定

    def set_image(self, image: LoadedImage | None) -> None:
        self.image = image
        self.plot.clear()
        self._curves.clear()
        if image is None:
            return

        # 値の軸は bit深度で固定する（画像を送ってもスケールを動かさない）。
        # X プロファイルは縦軸が値、Y プロファイルは横軸が値。
        if self.orientation == "x":
            self.plot.setYRange(0, image.max_value, padding=0)
        else:
            self.plot.setXRange(0, image.max_value, padding=0)

        index_len = image.width if self.orientation == "x" else image.height
        if self.orientation == "x":
            self.plot.setXRange(0, max(1, index_len - 1), padding=0)
        else:
            self.plot.setYRange(0, max(1, index_len - 1), padding=0)

    def set_visible_channels(self, names: set[str]) -> None:
        self._visible = names
        for name, curve in self._curves.items():
            curve.setVisible(name in names)

    def set_index_range(self, lo: float, hi: float) -> None:
        """表示中の画像領域にプロット範囲を合わせる（§2.3）。"""
        if self.orientation == "x":
            self.plot.setXRange(lo, hi, padding=0)
        else:
            self.plot.setYRange(lo, hi, padding=0)

    # ------------------------------------------------------------ 更新

    def update_at(self, x: int, y: int) -> None:
        """カーソル位置に応じてプロファイルを更新する。"""
        if self.image is None:
            return
        if self.orientation == "x":
            data = self.image.row_profile(y)
        else:
            data = self.image.column_profile(x)
        if not data:
            return

        lum = LoadedImage.luminance_of(data)
        if lum is not None:
            data = {**data, LUMINANCE_KEY: lum}

        for name, values in data.items():
            index = np.arange(values.size, dtype=np.float64)
            curve = self._curves.get(name)
            if curve is None:
                color = CHANNEL_COLORS.get(name, "#dddddd")
                width = 2 if name == LUMINANCE_KEY else 1
                curve = self.plot.plot(pen=pg.mkPen(color, width=width))
                self._curves[name] = curve
                curve.setVisible(name in self._visible if self._visible else True)
            if self.orientation == "x":
                curve.setData(index, values)
            else:
                curve.setData(values, index)

    def channel_names(self) -> list[str]:
        if self.image is None:
            return []
        names = list(self.image.channel_names)
        if self.image.is_rgb_like:
            names.append(LUMINANCE_KEY)
        return names


class ProfilePanel(QWidget):
    """X/Y プロファイルと系列選択をまとめたパネル。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.x_view = LineProfileView("x")
        self.y_view = LineProfileView("y")
        self.selector = ChannelSelector()
        self.selector.changed.connect(self._apply_visibility)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.selector)
        layout.addWidget(self.x_view, 1)
        layout.setAlignment(self.selector, Qt.AlignmentFlag.AlignLeft)

    def set_image(self, image: LoadedImage | None) -> None:
        self.x_view.set_image(image)
        self.y_view.set_image(image)
        names = self.x_view.channel_names()
        default_on = {n for n in names if n != "A"}
        self.selector.set_channels(names, default_on)
        self._apply_visibility()

    def update_at(self, x: int, y: int) -> None:
        self.x_view.update_at(x, y)
        self.y_view.update_at(x, y)

    def set_index_ranges(self, x_lo: float, x_hi: float, y_lo: float, y_hi: float) -> None:
        self.x_view.set_index_range(x_lo, x_hi)
        self.y_view.set_index_range(y_lo, y_hi)

    def _apply_visibility(self) -> None:
        names = self.selector.visible_channels()
        self.x_view.set_visible_channels(names)
        self.y_view.set_visible_channels(names)
