"""ディレクトリ走査・前後送り・先読みキャッシュ（仕様書 §2.1 / §2.2）。

Qt に依存しないので、単体テストからそのまま使える。
"""

from __future__ import annotations

import contextlib
import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from .image_model import SUPPORTED_SUFFIXES, ImageLoadError, LoadedImage, load_image
from .platform_support import image_cache_budget_bytes

_NUM_RE = re.compile(r"(\d+)")


def natural_sort_key(name: str) -> tuple:
    """自然順ソート用のキー。img2 < img10 になり、大文字小文字は区別しない。"""
    parts = _NUM_RE.split(name)
    key: list = []
    for i, part in enumerate(parts):
        if i % 2:
            key.append((1, int(part), ""))
        elif part:
            key.append((0, 0, part.lower()))
    return tuple(key)


def list_images(directory: Path) -> list[Path]:
    """ディレクトリ直下の対応画像を自然順で返す。

    サブフォルダは再帰しない。隠しファイル（. 始まり）は除外する（§2.1）。
    """
    try:
        entries = [
            p
            for p in directory.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED_SUFFIXES
        ]
    except OSError:
        return []
    return sorted(entries, key=lambda p: natural_sort_key(p.name))


class ImageCache:
    """デコード済み画像の LRU キャッシュ。枚数とメモリ量の両方で上限を持つ。"""

    def __init__(self, max_items: int = 5, budget_bytes: int | None = None) -> None:
        self.max_items = max_items
        self.budget_bytes = budget_bytes if budget_bytes is not None else image_cache_budget_bytes()
        self._items: OrderedDict[Path, LoadedImage] = OrderedDict()
        self._lock = threading.RLock()

    def get(self, path: Path) -> LoadedImage | None:
        with self._lock:
            img = self._items.get(path)
            if img is not None:
                self._items.move_to_end(path)
            return img

    def put(self, path: Path, image: LoadedImage) -> None:
        with self._lock:
            self._items[path] = image
            self._items.move_to_end(path)
            self._evict()

    def _evict(self) -> None:
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)
        while len(self._items) > 1 and self.total_bytes() > self.budget_bytes:
            self._items.popitem(last=False)

    def total_bytes(self) -> int:
        return sum(img.memory_bytes() for img in self._items.values())

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def __contains__(self, path: object) -> bool:
        with self._lock:
            return path in self._items


class ImageNavigator:
    """一覧の現在位置を持ち、前後の画像を先読みする。"""

    def __init__(
        self,
        prefetch_radius: int = 2,
        max_items: int = 5,
        prefetch_hook: Callable[[LoadedImage], None] | None = None,
    ) -> None:
        self.prefetch_radius = prefetch_radius
        # 先読みしたあとにワーカースレッドで走らせる追加処理。
        # ヒストグラムのような「開いた瞬間に欲しいが計算に時間がかかるもの」を
        # ここで温めておくと、画像送りが先読みの速さのまま保てる（§2.7）。
        self.prefetch_hook = prefetch_hook
        self.cache = ImageCache(max_items=max_items)
        self.files: list[Path] = []
        self.index: int = 0
        self.directory: Path | None = None
        self._errors: dict[Path, str] = {}
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="imgscope-prefetch")
        self._futures: dict[Path, Future] = {}
        self._lock = threading.RLock()

    # -------------------------------------------------------------- 一覧を開く

    def open_path(self, path: Path) -> bool:
        """ファイルまたはディレクトリを開く。

        ファイルを指定された場合はその親ディレクトリを一覧化し、
        そのファイルを選択状態にする（§2.1）。
        """
        path = Path(path)
        if path.is_dir():
            self.directory = path
            self.files = list_images(path)
            self.index = 0
        elif path.is_file():
            self.directory = path.parent
            self.files = list_images(path.parent)
            try:
                self.index = self.files.index(path)
            except ValueError:
                # 対応形式外だが直接指定された場合は単独で扱う
                self.files = [path]
                self.index = 0
        else:
            return False

        self.cache.clear()
        self._errors.clear()
        return bool(self.files)

    # -------------------------------------------------------------- 位置

    @property
    def count(self) -> int:
        return len(self.files)

    @property
    def current_path(self) -> Path | None:
        if not self.files:
            return None
        return self.files[self.index]

    def position_text(self) -> str:
        """例: '12 / 57'"""
        if not self.files:
            return "0 / 0"
        return f"{self.index + 1} / {self.count}"

    def can_move(self, delta: int) -> bool:
        return 0 <= self.index + delta < self.count

    def move(self, delta: int) -> bool:
        """前後に移動する。端ではループしない（§2.2）。"""
        return self.goto(self.index + delta)

    def goto(self, index: int) -> bool:
        if not (0 <= index < self.count):
            return False
        self.index = index
        self.prefetch()
        return True

    # -------------------------------------------------------------- 読み込み

    def load_current(self) -> tuple[LoadedImage | None, str | None]:
        """現在の画像。(画像, エラーメッセージ) のどちらかが None。"""
        path = self.current_path
        if path is None:
            return None, None
        return self.load(path)

    def load(self, path: Path) -> tuple[LoadedImage | None, str | None]:
        cached = self.cache.get(path)
        if cached is not None:
            return cached, None
        if path in self._errors:
            return None, self._errors[path]
        try:
            image = load_image(path)
        except ImageLoadError as e:
            message = str(e)
            self._errors[path] = message
            return None, message
        self.cache.put(path, image)
        return image, None

    def is_cached(self, path: Path) -> bool:
        return path in self.cache

    # -------------------------------------------------------------- 先読み

    def prefetch(self) -> None:
        """現在位置の前後を先読みする。範囲外の作業はキャンセルする。"""
        wanted: list[Path] = []
        for d in range(1, self.prefetch_radius + 1):
            for i in (self.index + d, self.index - d):
                if 0 <= i < self.count:
                    wanted.append(self.files[i])

        with self._lock:
            for path, fut in list(self._futures.items()):
                if path not in wanted and not fut.running():
                    fut.cancel()
                    self._futures.pop(path, None)

            for path in wanted:
                if path in self._futures or path in self.cache or path in self._errors:
                    continue
                self._futures[path] = self._pool.submit(self._prefetch_one, path)

    def _prefetch_one(self, path: Path) -> None:
        try:
            if path in self.cache or path in self._errors:
                return
            try:
                image = load_image(path)
            except ImageLoadError as e:
                self._errors[path] = str(e)
                return
            self.cache.put(path, image)
            if self.prefetch_hook is not None:
                # フックの失敗で先読み全体を壊さない
                with contextlib.suppress(Exception):
                    self.prefetch_hook(image)
        finally:
            with self._lock:
                self._futures.pop(path, None)

    def wait_for_prefetch(self, timeout: float = 10.0) -> None:
        """テスト用: 先読みが終わるまで待つ。"""
        with self._lock:
            futures = list(self._futures.values())
        for fut in futures:
            # 先読みの失敗は本流に影響させない
            with contextlib.suppress(Exception):
                fut.result(timeout=timeout)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
