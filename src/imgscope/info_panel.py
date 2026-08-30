"""情報パネル（仕様書 §2.3 / §2.4）。

静的メタ情報・カーソル追従の画素値・選択範囲の数値入力をまとめる。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .geometry import Rect
from .image_model import LoadedImage

_MONO = "font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;"


class InfoPanel(QWidget):
    """右側の情報パネル。"""

    selectionEdited = Signal(object)  # Rect | None
    selectAllRequested = Signal()
    clearSelectionRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.image: LoadedImage | None = None
        self._updating = False

        self.setMinimumWidth(260)
        self.setMaximumWidth(380)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        layout.addWidget(self._build_meta_group())
        layout.addWidget(self._build_cursor_group())
        layout.addWidget(self._build_selection_group())
        layout.addStretch(1)

    # ------------------------------------------------------------ 構築

    def _build_meta_group(self) -> QWidget:
        group = QGroupBox("メタ情報")
        self._meta_form = QFormLayout(group)
        self._meta_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self._meta_form.setContentsMargins(8, 8, 8, 8)
        self._meta_form.setSpacing(4)

        self._meta_labels: dict[str, QLabel] = {}
        self._badge_box = QVBoxLayout()
        self._badge_box.setSpacing(3)

        container = QWidget()
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(group)
        outer.addLayout(self._badge_box)
        return container

    def _build_cursor_group(self) -> QWidget:
        group = QGroupBox("カーソル")
        grid = QGridLayout(group)
        grid.setContentsMargins(8, 8, 8, 8)
        grid.setSpacing(4)

        self._pos_label = QLabel("—")
        self._value_label = QLabel("—")
        self._lum_label = QLabel("—")
        for lbl in (self._pos_label, self._value_label, self._lum_label):
            lbl.setStyleSheet(_MONO)
            lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            lbl.setWordWrap(True)

        grid.addWidget(QLabel("位置"), 0, 0)
        grid.addWidget(self._pos_label, 0, 1)
        grid.addWidget(QLabel("画素値"), 1, 0)
        grid.addWidget(self._value_label, 1, 1)
        grid.addWidget(QLabel("輝度"), 2, 0)
        grid.addWidget(self._lum_label, 2, 1)
        grid.setColumnStretch(1, 1)
        return group

    def _build_selection_group(self) -> QWidget:
        group = QGroupBox("選択範囲")
        outer = QVBoxLayout(group)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)

        grid = QGridLayout()
        grid.setSpacing(4)
        self._spins: dict[str, QSpinBox] = {}
        for col, (key, label) in enumerate([("x", "X"), ("y", "Y"), ("w", "W"), ("h", "H")]):
            spin = QSpinBox()
            spin.setRange(0, 1_000_000)
            spin.setEnabled(False)
            spin.valueChanged.connect(self._on_spin_changed)
            self._spins[key] = spin
            grid.addWidget(QLabel(label), col // 2, (col % 2) * 2)
            grid.addWidget(spin, col // 2, (col % 2) * 2 + 1)
        outer.addLayout(grid)

        buttons = QGridLayout()
        select_all = QPushButton("全体を選択")
        clear = QPushButton("解除")
        select_all.clicked.connect(self.selectAllRequested)
        clear.clicked.connect(self.clearSelectionRequested)
        buttons.addWidget(select_all, 0, 0)
        buttons.addWidget(clear, 0, 1)
        outer.addLayout(buttons)
        return group

    # ------------------------------------------------------------ 更新

    def set_image(self, image: LoadedImage | None, error: str | None = None) -> None:
        self.image = image

        while self._meta_form.rowCount():
            self._meta_form.removeRow(0)
        while self._badge_box.count():
            item = self._badge_box.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if image is None:
            self._meta_form.addRow(QLabel("状態"), QLabel(error or "画像なし"))
            self.set_cursor(None)
            self._set_spin_enabled(False)
            return

        for key, value in image.meta_rows():
            value_label = QLabel(value)
            value_label.setStyleSheet(_MONO)
            value_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            value_label.setWordWrap(True)
            self._meta_form.addRow(QLabel(key), value_label)

        for badge in image.badges():
            label = QLabel(badge)
            label.setWordWrap(True)
            label.setFrameShape(QFrame.Shape.StyledPanel)
            label.setStyleSheet(
                "color:#ffd479; background:#40381f; border:1px solid #6b5b2a;"
                "border-radius:3px; padding:3px 5px; font-size:11px;"
            )
            self._badge_box.addWidget(label)

        for key, maximum in (
            ("x", image.width - 1),
            ("y", image.height - 1),
            ("w", image.width),
            ("h", image.height),
        ):
            self._spins[key].setMaximum(max(1, maximum))

    def set_cursor(self, pixel_text: tuple[str, str, str] | None) -> None:
        if pixel_text is None:
            self._pos_label.setText("—")
            self._value_label.setText("—")
            self._lum_label.setText("—")
            return
        pos, value, lum = pixel_text
        self._pos_label.setText(pos)
        self._value_label.setText(value)
        self._lum_label.setText(lum)

    def set_selection(self, rect: Rect | None) -> None:
        self._updating = True
        try:
            if rect is None:
                self._set_spin_enabled(False)
                for spin in self._spins.values():
                    spin.setValue(0)
                return
            self._set_spin_enabled(True)
            self._spins["x"].setValue(rect.x)
            self._spins["y"].setValue(rect.y)
            self._spins["w"].setValue(rect.w)
            self._spins["h"].setValue(rect.h)
        finally:
            self._updating = False

    def _set_spin_enabled(self, enabled: bool) -> None:
        for spin in self._spins.values():
            spin.setEnabled(enabled and self.image is not None)

    def _on_spin_changed(self) -> None:
        if self._updating or self.image is None:
            return
        rect = Rect(
            self._spins["x"].value(),
            self._spins["y"].value(),
            max(1, self._spins["w"].value()),
            max(1, self._spins["h"].value()),
        )
        self.selectionEdited.emit(rect.clamped(self.image.width, self.image.height))
