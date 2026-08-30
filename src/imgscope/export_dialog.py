"""クロップ書き出し / リサイズのダイアログ（仕様書 §2.5 / §2.6）。

どちらのダイアログも「最終的な出力フルパス」を常時表示する。連番が付いた場合も
その名前がそのまま見える。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .exporter import (
    EXPORT_FORMATS,
    FORMAT_BY_SUFFIX,
    ExportError,
    export_warnings,
    resolve_output_path,
    save_image,
)
from .geometry import Rect, resize_dimensions
from .image_model import RESAMPLE_FILTERS, LoadedImage
from .settings import AppSettings

SAME_AS_SOURCE = "（元画像と同じ形式）"


@dataclass
class OutputOptions:
    directory: Path
    suffix: str
    fmt: str  # "" なら元と同じ形式
    quality: int


class OutputSettingsWidget(QWidget):
    """出力先・サフィックス・形式・品質。両ダイアログで共用する。"""

    changed = Signal()

    def __init__(self, image: LoadedImage, settings: AppSettings, default_suffix: str) -> None:
        super().__init__()
        self.image = image
        self.settings = settings

        default_dir = image.path.parent
        if not settings.use_source_dir and settings.output_dir is not None:
            default_dir = settings.output_dir
        self._directory = default_dir

        self.dir_edit = QLineEdit(str(self._directory))
        self.dir_edit.setReadOnly(True)
        browse = QPushButton("変更…")
        browse.clicked.connect(self._choose_directory)
        dir_row = QHBoxLayout()
        dir_row.setContentsMargins(0, 0, 0, 0)
        dir_row.addWidget(self.dir_edit, 1)
        dir_row.addWidget(browse)
        dir_widget = QWidget()
        dir_widget.setLayout(dir_row)

        self.suffix_edit = QLineEdit(default_suffix)
        self.suffix_edit.textChanged.connect(self.changed)

        self.format_combo = QComboBox()
        self.format_combo.addItem(SAME_AS_SOURCE, "")
        for name in EXPORT_FORMATS:
            self.format_combo.addItem(name, name)
        saved = settings.output_format
        if saved:
            index = self.format_combo.findData(saved)
            if index >= 0:
                self.format_combo.setCurrentIndex(index)
        self.format_combo.currentIndexChanged.connect(self._on_format_changed)

        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(1, 100)
        self.quality_spin.setValue(settings.quality)
        self.quality_spin.valueChanged.connect(self.changed)

        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("出力先", dir_widget)
        form.addRow("サフィックス", self.suffix_edit)
        form.addRow("形式", self.format_combo)
        form.addRow("品質", self.quality_spin)
        self._on_format_changed()

    def _choose_directory(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "出力先フォルダを選択", str(self._directory)
        )
        if chosen:
            self._directory = Path(chosen)
            self.dir_edit.setText(chosen)
            self.changed.emit()

    def _on_format_changed(self) -> None:
        self.quality_spin.setEnabled(self.target_format in ("JPEG", "WEBP"))
        self.changed.emit()

    @property
    def target_format(self) -> str:
        chosen = self.format_combo.currentData()
        if chosen:
            return str(chosen)
        return FORMAT_BY_SUFFIX.get(self.image.path.suffix.lower(), "PNG")

    @property
    def target_extension(self) -> str:
        chosen = self.format_combo.currentData()
        if chosen:
            return EXPORT_FORMATS[str(chosen)]
        return self.image.path.suffix or ".png"

    def options(self) -> OutputOptions:
        return OutputOptions(
            directory=self._directory,
            suffix=self.suffix_edit.text(),
            fmt=str(self.format_combo.currentData() or ""),
            quality=self.quality_spin.value(),
        )

    def resolved_path(self) -> Path:
        return resolve_output_path(
            self._directory,
            self.image.path.stem,
            self.suffix_edit.text(),
            self.target_extension,
        )

    def persist(self) -> None:
        self.settings.use_source_dir = self._directory == self.image.path.parent
        self.settings.output_dir = self._directory
        self.settings.output_format = str(self.format_combo.currentData() or "")
        self.settings.quality = self.quality_spin.value()


class _BaseExportDialog(QDialog):
    """出力パスのプレビューと警告表示を共通化する。"""

    def __init__(self, image: LoadedImage, settings: AppSettings, default_suffix: str) -> None:
        super().__init__()
        self.image = image
        self.settings = settings
        self.result_path: Path | None = None

        self.output = OutputSettingsWidget(image, settings, default_suffix)
        self.output.changed.connect(self._refresh)

        self.path_label = QLabel()
        self.path_label.setWordWrap(True)
        self.path_label.setStyleSheet(
            "background:#2b2b2e; border:1px solid #444; border-radius:3px;"
            "padding:5px; font-family: ui-monospace, Menlo, Consolas, monospace;"
        )

        self.warning_label = QLabel()
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet(
            "color:#ffd479; background:#40381f; border:1px solid #6b5b2a;"
            "border-radius:3px; padding:5px;"
        )
        self.warning_label.hide()

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setText("書き出し")
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("キャンセル")
        self.buttons.accepted.connect(self._on_accept)
        self.buttons.rejected.connect(self.reject)

    def _build_common_tail(self, layout: QVBoxLayout) -> None:
        group = QGroupBox("書き出し設定")
        inner = QVBoxLayout(group)
        inner.addWidget(self.output)
        layout.addWidget(group)
        layout.addWidget(QLabel("出力先ファイル"))
        layout.addWidget(self.path_label)
        layout.addWidget(self.warning_label)
        layout.addWidget(self.buttons)

    def _prepared_image(self) -> Image.Image:
        raise NotImplementedError

    def _refresh(self) -> None:
        path = self.output.resolved_path()
        self.path_label.setText(str(path))

        try:
            prepared = self._prepared_image()
        except Exception:  # noqa: BLE001 — プレビュー段階の失敗は書き出し時に報告する
            self.warning_label.hide()
            return

        warnings = export_warnings(prepared, self.output.target_format)
        if warnings:
            self.warning_label.setText("\n".join(f"・{w.message}" for w in warnings))
            self.warning_label.show()
        else:
            self.warning_label.hide()

        same_dir = self.output.options().directory == self.image.path.parent
        same_ext = self.output.target_extension.lower() == self.image.path.suffix.lower()
        blocked = same_dir and same_ext and not self.output.suffix_edit.text().strip()
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(not blocked)
        if blocked:
            self.warning_label.setText(
                "・元ファイルと同じ名前になります。サフィックスか出力先を変えてください。"
            )
            self.warning_label.show()

    def _on_accept(self) -> None:
        try:
            prepared = self._prepared_image()
            dest = self.output.resolved_path()
            saved = save_image(
                prepared,
                dest,
                fmt=self.output.target_format,
                quality=self.output.options().quality,
                exif=self.image.exif,
                icc_profile=self.image.icc_profile,
                source_path=self.image.path,
            )
        except (ExportError, ValueError) as e:
            QMessageBox.warning(self, "書き出しできません", str(e))
            return
        self.output.persist()
        self.result_path = saved
        self.accept()


class CropExportDialog(_BaseExportDialog):
    """選択範囲を別画像として切り出す（§2.4）。"""

    def __init__(self, image: LoadedImage, rect: Rect, settings: AppSettings) -> None:
        super().__init__(image, settings, settings.crop_suffix)
        self.rect = rect
        self.setWindowTitle("選択範囲を書き出し")

        layout = QVBoxLayout(self)
        info = QLabel(
            f"切り出し範囲:  x={rect.x}  y={rect.y}  w={rect.w}  h={rect.h}\n"
            f"出力サイズ:  {rect.w} x {rect.h}"
        )
        info.setStyleSheet("font-family: ui-monospace, Menlo, Consolas, monospace;")
        layout.addWidget(info)
        self._build_common_tail(layout)
        self._refresh()

    def _prepared_image(self) -> Image.Image:
        return self.image.cropped(self.rect)

    def _on_accept(self) -> None:
        super()._on_accept()
        if self.result_path is not None:
            self.settings.crop_suffix = self.output.suffix_edit.text()


class ResizeExportDialog(_BaseExportDialog):
    """リサイズして書き出す（§2.5）。選択範囲があれば crop してから resize する。"""

    def __init__(
        self, image: LoadedImage, settings: AppSettings, selection: Rect | None = None
    ) -> None:
        super().__init__(image, settings, settings.resize_suffix)
        self.selection = selection
        self.setWindowTitle("リサイズして書き出し")

        self.src_w, self.src_h = (
            (selection.w, selection.h) if selection else (image.width, image.height)
        )

        layout = QVBoxLayout(self)

        if selection is not None:
            note = QLabel(
                f"選択範囲 ({selection.w} x {selection.h}) を切り出してからリサイズします。"
            )
            note.setStyleSheet("color:#8fd3ff;")
            note.setWordWrap(True)
            layout.addWidget(note)

        layout.addWidget(self._build_size_group())
        self._build_common_tail(layout)
        self._sync_inputs()
        self._refresh()

    def _build_size_group(self) -> QWidget:
        group = QGroupBox(f"サイズ指定（元: {self.src_w} x {self.src_h}）")
        form = QFormLayout(group)

        self.mode_wh = QRadioButton("W x H")
        self.mode_percent = QRadioButton("%")
        self.mode_long = QRadioButton("長辺")
        self.mode_short = QRadioButton("短辺")
        self.mode_percent.setChecked(True)
        modes = QHBoxLayout()
        for btn in (self.mode_wh, self.mode_percent, self.mode_long, self.mode_short):
            btn.toggled.connect(self._sync_inputs)
            modes.addWidget(btn)
        modes.addStretch(1)
        modes_widget = QWidget()
        modes_widget.setLayout(modes)
        form.addRow("指定方法", modes_widget)

        self.width_spin = QSpinBox()
        self.width_spin.setRange(1, 100000)
        self.width_spin.setValue(self.src_w)
        self.height_spin = QSpinBox()
        self.height_spin.setRange(1, 100000)
        self.height_spin.setValue(self.src_h)
        self.width_spin.valueChanged.connect(lambda: self._on_wh_changed("w"))
        self.height_spin.valueChanged.connect(lambda: self._on_wh_changed("h"))
        wh = QHBoxLayout()
        wh.addWidget(self.width_spin)
        wh.addWidget(QLabel("x"))
        wh.addWidget(self.height_spin)
        wh_widget = QWidget()
        wh_widget.setLayout(wh)
        form.addRow("W x H", wh_widget)

        self.percent_spin = QSpinBox()
        self.percent_spin.setRange(1, 1000)
        self.percent_spin.setValue(100)
        self.percent_spin.setSuffix(" %")
        self.percent_spin.valueChanged.connect(self._refresh)
        form.addRow("倍率", self.percent_spin)

        self.side_spin = QSpinBox()
        self.side_spin.setRange(1, 100000)
        self.side_spin.setValue(max(self.src_w, self.src_h))
        self.side_spin.valueChanged.connect(self._refresh)
        form.addRow("辺の長さ", self.side_spin)

        self.aspect_lock = QCheckBox("アスペクト比を固定")
        self.aspect_lock.setChecked(True)
        self.aspect_lock.toggled.connect(self._refresh)
        form.addRow("", self.aspect_lock)

        self.resample_combo = QComboBox()
        for name in RESAMPLE_FILTERS:
            self.resample_combo.addItem(name, name)
        index = self.resample_combo.findData(self.settings.resample)
        if index >= 0:
            self.resample_combo.setCurrentIndex(index)
        self.resample_combo.currentIndexChanged.connect(self._refresh)
        form.addRow("補間方法", self.resample_combo)

        self.preview_label = QLabel()
        self.preview_label.setStyleSheet(
            "font-family: ui-monospace, Menlo, Consolas, monospace; color:#8fd3ff;"
        )
        form.addRow("出力サイズ", self.preview_label)
        return group

    def _sync_inputs(self) -> None:
        self.width_spin.setEnabled(self.mode_wh.isChecked())
        self.height_spin.setEnabled(self.mode_wh.isChecked() and not self.aspect_lock.isChecked())
        self.percent_spin.setEnabled(self.mode_percent.isChecked())
        self.side_spin.setEnabled(self.mode_long.isChecked() or self.mode_short.isChecked())
        self._refresh()

    def _on_wh_changed(self, which: str) -> None:
        if not self.mode_wh.isChecked() or not self.aspect_lock.isChecked():
            self._refresh()
            return
        blocked = self.height_spin.blockSignals(True)
        try:
            if which == "w":
                w, h = resize_dimensions(self.src_w, self.src_h, target_w=self.width_spin.value())
                self.height_spin.setValue(h)
        finally:
            self.height_spin.blockSignals(blocked)
        self._refresh()

    def target_size(self) -> tuple[int, int]:
        if self.mode_percent.isChecked():
            return resize_dimensions(
                self.src_w, self.src_h, percent=float(self.percent_spin.value())
            )
        if self.mode_long.isChecked():
            return resize_dimensions(self.src_w, self.src_h, long_side=self.side_spin.value())
        if self.mode_short.isChecked():
            return resize_dimensions(self.src_w, self.src_h, short_side=self.side_spin.value())
        return resize_dimensions(
            self.src_w,
            self.src_h,
            target_w=self.width_spin.value(),
            target_h=self.height_spin.value(),
            keep_aspect=self.aspect_lock.isChecked(),
        )

    def _prepared_image(self) -> Image.Image:
        source = (
            self.image.cropped(self.selection) if self.selection is not None else self.image.image
        )
        size = self.target_size()
        return self.image.resized(
            size, self.resample_combo.currentData() or "lanczos", source=source
        )

    def _refresh(self) -> None:
        if not hasattr(self, "preview_label"):
            return
        w, h = self.target_size()
        text = f"{w} x {h}"
        if w > self.src_w or h > self.src_h:
            text += "   ← 拡大しています"
        self.preview_label.setText(text)
        super()._refresh()

    def _on_accept(self) -> None:
        super()._on_accept()
        if self.result_path is not None:
            self.settings.resize_suffix = self.output.suffix_edit.text()
            self.settings.resample = str(self.resample_combo.currentData() or "lanczos")


__all__ = ["CropExportDialog", "ResizeExportDialog", "Qt"]
