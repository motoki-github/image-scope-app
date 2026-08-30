"""imgscope — 非破壊の画像インスペクション＆抽出ツール。

Qt / pyqtgraph を import する前に環境変数を整えておく必要があるため、
パッケージの入口で一度だけ設定する。
"""

from .platform_support import configure_qt_environment

configure_qt_environment()

__version__ = "0.1.0"

__all__ = ["__version__"]
