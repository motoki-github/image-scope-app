"""OS 差異の吸収層（仕様書 §5.3）。

対象は macOS / WSL2 / Jetson の3環境。3つのうち2つが Linux なので、
分岐は実質「macOS か Linux か」に収束する。分岐をここだけに閉じ込め、
他のモジュールには持ち込まない。
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

IS_MACOS = sys.platform == "darwin"
IS_WINDOWS = sys.platform == "win32"


def is_wsl() -> bool:
    """WSL2 上で動いているか。"""
    if sys.platform != "linux":
        return False
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def configure_qt_environment() -> None:
    """Qt / pyqtgraph の import 前に呼ぶ環境設定。

    - pyqtgraph が PyQt を掴まないよう QT_API を固定する。
    - WSL2 では xcb (XWayland) を明示する。WSLg の Wayland プラグイン経由は
      ウィンドウ装飾やカーソル挙動が不安定になりやすい（仕様書 §5.4）。
    """
    os.environ.setdefault("QT_API", "pyside6")
    if is_wsl():
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")


def reveal_in_file_manager(path: Path) -> bool:
    """ファイルマネージャでファイルの場所を開く。成功したら True。

    macOS はファイルを選択状態で開ける。Linux の xdg-open にファイル選択の
    仕組みが無いため、フォルダを開くだけになる。
    """
    path = Path(path)
    folder = path if path.is_dir() else path.parent

    try:
        if IS_MACOS:
            subprocess.Popen(["open", "-R", str(path)])
            return True

        if IS_WINDOWS:
            subprocess.Popen(["explorer", f"/select,{path}"])
            return True

        # WSL2: Windows 側のエクスプローラで開けると体験が良い
        if is_wsl() and shutil.which("explorer.exe") and shutil.which("wslpath"):
            try:
                win_path = subprocess.run(
                    ["wslpath", "-w", str(path)],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=True,
                ).stdout.strip()
                subprocess.Popen(["explorer.exe", f"/select,{win_path}"])
                return True
            except (subprocess.SubprocessError, OSError):
                pass  # 素の Linux と同じ経路へ落ちる

        if shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", str(folder)])
            return True
    except OSError:
        return False

    return False


def total_memory_bytes() -> int | None:
    """物理メモリ総量。取得できなければ None。"""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        pass
    if IS_MACOS:
        try:
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            return int(out.stdout.strip())
        except (subprocess.SubprocessError, OSError, ValueError):
            pass
    return None


def available_memory_bytes() -> int | None:
    """いま使える物理メモリ。取得できなければ None。"""
    if sys.platform == "linux":
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
    total = total_memory_bytes()
    return int(total * 0.5) if total else None


@dataclass(frozen=True)
class MachineProfile:
    """軽量モードの自動判定に使うマシン情報（仕様書 §5.5）。"""

    cpu_count: int
    total_memory_bytes: int | None
    machine: str
    is_wsl: bool

    @property
    def is_low_spec(self) -> bool:
        """CPUコア数 < 8 または 総メモリ < 16GB なら低スペックとみなす。"""
        if self.cpu_count < 8:
            return True
        if self.total_memory_bytes is not None:
            return self.total_memory_bytes < 16 * 1024**3
        return False

    def describe(self) -> str:
        mem = (
            f"{self.total_memory_bytes / 1024**3:.1f}GB"
            if self.total_memory_bytes
            else "メモリ不明"
        )
        return f"{self.machine} / {self.cpu_count}コア / {mem}"


def machine_profile() -> MachineProfile:
    return MachineProfile(
        cpu_count=os.cpu_count() or 1,
        total_memory_bytes=total_memory_bytes(),
        machine=platform.machine(),
        is_wsl=is_wsl(),
    )


def image_cache_budget_bytes() -> int:
    """LRUキャッシュのメモリ上限（仕様書 §2.2）。

    「利用可能物理メモリの25% または 512MB の小さい方」。Jetson の 8GB モデルでも
    スワップに落ちないよう、環境に応じて自動で縮む。
    """
    hard_cap = 512 * 1024**2
    available = available_memory_bytes()
    if available is None:
        return hard_cap
    return max(64 * 1024**2, min(hard_cap, int(available * 0.25)))
