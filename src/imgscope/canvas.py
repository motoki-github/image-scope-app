"""画像キャンバス（仕様書 §2.2 / §2.3 / §2.4）。

描画の要点:
  - いま見えている画像領域だけを切り出してスケールする。画像全体を
    スケールしてから切り出さない。低スペック環境の性能はこれで決まる。
  - 100%超は nearest（画素を正しく見るのが目的）、100%以下は smooth。
  - 拡大時はピクセルグリッドと画素値を重ねる。
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from .geometry import (
    PIXEL_GRID_SCALE,
    PIXEL_VALUE_SCALE,
    ZOOM_MAX,
    ZOOM_MIN,
    Rect,
    ViewTransform,
    clamp_zoom,
    fit_transform,
    image_to_view,
    rect_from_drag,
    view_to_image,
    view_to_image_f,
    visible_image_rect,
    zoom_at,
)
from .image_model import LoadedImage

# 選択矩形のハンドル判定距離（論理px）
HANDLE_TOLERANCE = 7.0
# 画素値の数値表示を許す最大画素数（これを超えたら描かない）
MAX_PIXEL_LABELS = 600

_BG_COLOR = QColor(38, 38, 40)
_CHECKER_LIGHT = QColor(120, 120, 124)
_CHECKER_DARK = QColor(96, 96, 100)
_GRID_COLOR = QColor(255, 255, 255, 60)
_CROSSHAIR_COLOR = QColor(0, 220, 255, 190)
_SELECTION_COLOR = QColor(255, 200, 0)


class ImageCanvas(QWidget):
    """画像の表示・ズーム/パン・十字ガイド・矩形選択を担う。"""

    cursorMoved = Signal(int, int)  # 画像座標。範囲外なら (-1, -1)
    cursorLeft = Signal()
    selectionChanged = Signal(object)  # Rect | None
    viewChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(320, 240)

        self.image: LoadedImage | None = None
        self.vt = ViewTransform()
        self.selection: Rect | None = None
        self.show_pixel_values = True
        self.force_pixel_grid = False

        self._cursor_image_pos: tuple[int, int] | None = None
        self._drag_start_image: tuple[float, float] | None = None
        self._drag_mode: str | None = None  # "new" | "move" | "resize" | "pan"
        self._resize_edge: str = ""
        self._selection_at_drag_start: Rect | None = None
        self._pan_start: QPointF | None = None
        self._space_held = False
        self._qimage_buffer: np.ndarray | None = None

    # ------------------------------------------------------------ 画像の設定

    def set_image(self, image: LoadedImage | None, keep_view: bool = False) -> None:
        """表示する画像を差し替える。

        keep_view が True かつ解像度が同じなら、ズーム倍率・パン位置・選択範囲を
        引き継ぐ（同じ位置・同じ倍率で見比べるための中核動作 / §2.2）。
        """
        previous = self.image
        same_size = previous is not None and image is not None and previous.size == image.size
        self.image = image

        if image is None:
            self.selection = None
            self.update()
            return

        if not (keep_view and same_size):
            self.fit_to_window(emit=False)
            if not (keep_view and same_size):
                self._set_selection(None, emit=False)
        elif self.selection is not None:
            self._set_selection(self.selection.clamped(image.width, image.height), emit=False)

        self.update()
        self.viewChanged.emit()
        self.selectionChanged.emit(self.selection)

    # ------------------------------------------------------------ ズーム / パン

    def fit_to_window(self, emit: bool = True) -> None:
        if self.image is None:
            return
        self.vt = fit_transform(
            self.image.width,
            self.image.height,
            self.width(),
            self.height(),
            self.devicePixelRatioF(),
        )
        self.update()
        if emit:
            self.viewChanged.emit()

    def set_zoom(self, scale: float, anchor: QPointF | None = None) -> None:
        if self.image is None:
            return
        if anchor is None:
            anchor = QPointF(self.width() / 2.0, self.height() / 2.0)
        self.vt = zoom_at(self.vt, scale, anchor.x(), anchor.y())
        self.update()
        self.viewChanged.emit()

    def zoom_by(self, factor: float, anchor: QPointF | None = None) -> None:
        self.set_zoom(self.vt.scale * factor, anchor)

    def zoom_to_actual_size(self) -> None:
        self.set_zoom(1.0)

    @property
    def zoom_percent(self) -> float:
        return self.vt.scale * 100.0

    # ------------------------------------------------------------ 選択範囲

    def set_selection(self, rect: Rect | None) -> None:
        self._set_selection(rect, emit=True)

    def _set_selection(self, rect: Rect | None, emit: bool) -> None:
        if rect is not None and self.image is not None:
            rect = rect.clamped(self.image.width, self.image.height)
        self.selection = rect
        self.update()
        if emit:
            self.selectionChanged.emit(self.selection)

    def select_all(self) -> None:
        if self.image is None:
            return
        self.set_selection(Rect(0, 0, self.image.width, self.image.height))

    def clear_selection(self) -> None:
        self.set_selection(None)

    # ------------------------------------------------------------ 描画

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 — Qt の命名規則
        painter = QPainter(self)
        painter.fillRect(self.rect(), _BG_COLOR)

        if self.image is None:
            painter.setPen(QColor(150, 150, 150))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "画像またはフォルダをドラッグ&ドロップしてください",
            )
            return

        src = visible_image_rect(
            self.vt, self.width(), self.height(), self.image.width, self.image.height
        )
        if src is not None:
            self._draw_image(painter, src)
            self._draw_pixel_grid(painter, src)

        self._draw_selection(painter)
        self._draw_crosshair(painter)

    def _target_rect(self, src: Rect) -> QRectF:
        x0, y0 = image_to_view(self.vt, src.x, src.y)
        return QRectF(x0, y0, src.w * self.vt.scale, src.h * self.vt.scale)

    def _draw_image(self, painter: QPainter, src: Rect) -> None:
        assert self.image is not None
        sub = self.image.display[src.y : src.y + src.h, src.x : src.x + src.w]
        sub = np.ascontiguousarray(sub)
        self._qimage_buffer = sub  # QImage はバッファを参照するので保持する

        h, w = sub.shape[:2]
        channels = sub.shape[2] if sub.ndim == 3 else 1
        fmt = QImage.Format.Format_RGBA8888 if channels == 4 else QImage.Format.Format_RGB888
        qimg = QImage(sub.data, w, h, sub.strides[0], fmt)

        target = self._target_rect(src)

        if self.image.has_alpha:
            self._draw_checkerboard(painter, target)

        # 100%超は nearest（画素を正しく見せる）、100%以下は smooth（§2.3）
        painter.setRenderHint(
            QPainter.RenderHint.SmoothPixmapTransform, self.vt.physical_scale <= 1.0
        )
        painter.drawImage(target, qimg, QRectF(0, 0, w, h))

    def _draw_checkerboard(self, painter: QPainter, target: QRectF) -> None:
        painter.save()
        painter.setClipRect(target)
        painter.fillRect(target, _CHECKER_DARK)
        cell = 8.0  # 画面固定サイズ。ズームに追従させない（§3.5）
        y = target.top()
        row = 0
        while y < target.bottom():
            x = target.left() + (cell if row % 2 else 0)
            while x < target.right():
                painter.fillRect(QRectF(x, y, cell, cell), _CHECKER_LIGHT)
                x += cell * 2
            y += cell
            row += 1
        painter.restore()

    def _draw_pixel_grid(self, painter: QPainter, src: Rect) -> None:
        scale = self.vt.physical_scale
        if not self.force_pixel_grid and scale < PIXEL_GRID_SCALE:
            return
        assert self.image is not None

        painter.save()
        painter.setPen(QPen(_GRID_COLOR, 1))
        x_start, y_start = image_to_view(self.vt, src.x, src.y)
        step = self.vt.scale
        for i in range(src.w + 1):
            x = x_start + i * step
            painter.drawLine(QPointF(x, y_start), QPointF(x, y_start + src.h * step))
        for j in range(src.h + 1):
            y = y_start + j * step
            painter.drawLine(QPointF(x_start, y), QPointF(x_start + src.w * step, y))
        painter.restore()

        if (
            self.show_pixel_values
            and scale >= PIXEL_VALUE_SCALE
            and src.w * src.h <= MAX_PIXEL_LABELS
        ):
            self._draw_pixel_values(painter, src)

    def _draw_pixel_values(self, painter: QPainter, src: Rect) -> None:
        assert self.image is not None
        painter.save()
        font = painter.font()
        font.setPointSizeF(max(6.0, min(11.0, self.vt.scale / 6.0)))
        painter.setFont(font)
        step = self.vt.scale
        for j in range(src.h):
            for i in range(src.w):
                px = self.image.pixel(src.x + i, src.y + j)
                if px is None:
                    continue
                vx, vy = image_to_view(self.vt, src.x + i, src.y + j)
                cell = QRectF(vx, vy, step, step)
                # 背景の明るさで文字色を切り替える
                painter.setPen(QColor(0, 0, 0) if px.luminance > 128 else QColor(255, 255, 255))
                text = "\n".join(str(int(v)) for v in px.raw[:3])
                painter.drawText(cell, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def _draw_selection(self, painter: QPainter) -> None:
        if self.selection is None:
            return
        r = self.selection
        x0, y0 = image_to_view(self.vt, r.x, r.y)
        x1, y1 = image_to_view(self.vt, r.x + r.w, r.y + r.h)
        rect = QRectF(x0, y0, x1 - x0, y1 - y0)

        painter.save()
        pen = QPen(QColor(0, 0, 0, 160), 3)
        painter.setPen(pen)
        painter.drawRect(rect)
        pen = QPen(_SELECTION_COLOR, 1)
        pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawRect(rect)

        # 角と辺のハンドル
        painter.setPen(QPen(QColor(0, 0, 0), 1))
        painter.setBrush(_SELECTION_COLOR)
        for hx, hy in self._handle_points(rect):
            painter.drawRect(QRectF(hx - 3, hy - 3, 6, 6))
        painter.restore()

    @staticmethod
    def _handle_points(rect: QRectF) -> list[tuple[float, float]]:
        cx = rect.center().x()
        cy = rect.center().y()
        return [
            (rect.left(), rect.top()),
            (cx, rect.top()),
            (rect.right(), rect.top()),
            (rect.left(), cy),
            (rect.right(), cy),
            (rect.left(), rect.bottom()),
            (cx, rect.bottom()),
            (rect.right(), rect.bottom()),
        ]

    def _draw_crosshair(self, painter: QPainter) -> None:
        if self._cursor_image_pos is None or self.image is None:
            return
        ix, iy = self._cursor_image_pos
        vx, vy = image_to_view(self.vt, ix + 0.5, iy + 0.5)
        painter.save()
        pen = QPen(_CROSSHAIR_COLOR, 1)
        painter.setPen(pen)
        painter.drawLine(QPointF(0, vy), QPointF(self.width(), vy))
        painter.drawLine(QPointF(vx, 0), QPointF(vx, self.height()))
        painter.restore()

    # ------------------------------------------------------------ 入力

    def _image_pos_f(self, pos: QPointF) -> tuple[float, float]:
        return view_to_image_f(self.vt, pos.x(), pos.y())

    def _hit_handle(self, pos: QPointF) -> str:
        """選択矩形のどのハンドルに近いか。'' なら当たっていない。"""
        if self.selection is None:
            return ""
        r = self.selection
        x0, y0 = image_to_view(self.vt, r.x, r.y)
        x1, y1 = image_to_view(self.vt, r.x + r.w, r.y + r.h)
        near_left = abs(pos.x() - x0) <= HANDLE_TOLERANCE
        near_right = abs(pos.x() - x1) <= HANDLE_TOLERANCE
        near_top = abs(pos.y() - y0) <= HANDLE_TOLERANCE
        near_bottom = abs(pos.y() - y1) <= HANDLE_TOLERANCE
        inside_x = x0 - HANDLE_TOLERANCE <= pos.x() <= x1 + HANDLE_TOLERANCE
        inside_y = y0 - HANDLE_TOLERANCE <= pos.y() <= y1 + HANDLE_TOLERANCE

        edge = ""
        if inside_y and near_left:
            edge += "l"
        elif inside_y and near_right:
            edge += "r"
        if inside_x and near_top:
            edge += "t"
        elif inside_x and near_bottom:
            edge += "b"
        return edge

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self.image is None:
            return
        pos = event.position()

        pan_requested = event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton and self._space_held
        )
        if pan_requested:
            self._drag_mode = "pan"
            self._pan_start = pos
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        edge = self._hit_handle(pos)
        ix, iy = self._image_pos_f(pos)

        if edge:
            self._drag_mode = "resize"
            self._resize_edge = edge
            self._selection_at_drag_start = self.selection
        elif self.selection is not None and self.selection.contains_point(int(ix), int(iy)):
            self._drag_mode = "move"
            self._selection_at_drag_start = self.selection
        else:
            self._drag_mode = "new"

        self._drag_start_image = (ix, iy)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self.image is None:
            return
        pos = event.position()

        if self._drag_mode == "pan" and self._pan_start is not None:
            delta = pos - self._pan_start
            self.vt = self.vt.translated(delta.x(), delta.y())
            self._pan_start = pos
            self.update()
            self.viewChanged.emit()
            return

        ix, iy = view_to_image(self.vt, pos.x(), pos.y())
        in_bounds = 0 <= ix < self.image.width and 0 <= iy < self.image.height
        self._cursor_image_pos = (ix, iy) if in_bounds else None
        self.cursorMoved.emit(ix if in_bounds else -1, iy if in_bounds else -1)

        if self._drag_mode in ("new", "move", "resize") and self._drag_start_image:
            self._update_drag_selection(pos)

        if self._drag_mode is None:
            edge = self._hit_handle(pos)
            self.setCursor(_cursor_for_edge(edge))

        self.update()

    def _update_drag_selection(self, pos: QPointF) -> None:
        assert self.image is not None and self._drag_start_image is not None
        iw, ih = self.image.width, self.image.height
        cur = self._image_pos_f(pos)
        start = self._drag_start_image

        if self._drag_mode == "new":
            rect = rect_from_drag(start, cur, iw, ih)
            self._set_selection(rect, emit=True)
            return

        base = self._selection_at_drag_start
        if base is None:
            return
        dx = int(round(cur[0] - start[0]))
        dy = int(round(cur[1] - start[1]))

        if self._drag_mode == "move":
            nx = max(0, min(iw - base.w, base.x + dx))
            ny = max(0, min(ih - base.h, base.y + dy))
            self._set_selection(Rect(nx, ny, base.w, base.h), emit=True)
            return

        left, top = base.x, base.y
        right, bottom = base.x + base.w, base.y + base.h
        if "l" in self._resize_edge:
            left = base.x + dx
        if "r" in self._resize_edge:
            right = base.x + base.w + dx
        if "t" in self._resize_edge:
            top = base.y + dy
        if "b" in self._resize_edge:
            bottom = base.y + base.h + dy
        x0, x1 = sorted((left, right))
        y0, y1 = sorted((top, bottom))
        rect = Rect(x0, y0, max(1, x1 - x0), max(1, y1 - y0)).clamped(iw, ih)
        self._set_selection(rect, emit=True)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802, ARG002
        self._drag_mode = None
        self._drag_start_image = None
        self._selection_at_drag_start = None
        self._pan_start = None
        self._resize_edge = ""
        self.setCursor(
            Qt.CursorShape.OpenHandCursor if self._space_held else Qt.CursorShape.ArrowCursor
        )

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if self.image is None:
            return
        steps = event.angleDelta().y() / 120.0
        if steps == 0:
            return
        factor = 1.25**steps
        new_scale = clamp_zoom(self.vt.scale * factor)
        if new_scale != self.vt.scale:
            self.set_zoom(new_scale, event.position())
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = True
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802, ANN001
        self._cursor_image_pos = None
        self.cursorLeft.emit()
        self.update()
        super().leaveEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802, ANN001
        super().resizeEvent(event)
        self.viewChanged.emit()


def _cursor_for_edge(edge: str) -> Qt.CursorShape:
    if edge in ("lt", "rb"):
        return Qt.CursorShape.SizeFDiagCursor
    if edge in ("rt", "lb"):
        return Qt.CursorShape.SizeBDiagCursor
    if edge in ("l", "r"):
        return Qt.CursorShape.SizeHorCursor
    if edge in ("t", "b"):
        return Qt.CursorShape.SizeVerCursor
    return Qt.CursorShape.ArrowCursor


__all__ = ["ImageCanvas", "ZOOM_MAX", "ZOOM_MIN"]
