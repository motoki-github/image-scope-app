"""設定の永続化（仕様書 §2.6 / §5.5）。

出力先やサフィックスを毎回入力させない。同じ設定で何十枚も切り出す使い方が
主なので、セッションをまたいで覚えておく。保存場所は QSettings に任せる
（OS標準の場所に保存されるため、プラットフォーム分岐が要らない）。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings

from .platform_support import machine_profile

ORGANIZATION = "imgscope"
APPLICATION = "imgscope"

# 軽量モードの選択肢
LIGHT_MODE_AUTO = "auto"
LIGHT_MODE_ON = "on"
LIGHT_MODE_OFF = "off"


class AppSettings:
    """アプリ設定への型付きアクセス。

    `settings` を渡せば保存先を差し替えられる。テストで実ユーザーの設定を
    書き換えてしまわないために必要（QSettings.setPath は既に生成済みの
    インスタンスや既定フォーマットの解決に影響しないことがあり、分離の手段として
    信頼できない）。
    """

    def __init__(self, settings: QSettings | None = None) -> None:
        self._s = settings if settings is not None else QSettings(ORGANIZATION, APPLICATION)
        self._machine = machine_profile()

    @classmethod
    def for_file(cls, path: str | Path) -> AppSettings:
        """指定した ini ファイルに保存する設定を作る（テスト・検証用）。"""
        return cls(QSettings(str(path), QSettings.Format.IniFormat))

    # ------------------------------------------------------------ 書き出し

    @property
    def output_dir(self) -> Path | None:
        v = self._s.value("export/output_dir", "", type=str)
        return Path(v) if v else None

    @output_dir.setter
    def output_dir(self, value: Path | None) -> None:
        self._s.setValue("export/output_dir", str(value) if value else "")

    @property
    def use_source_dir(self) -> bool:
        """出力先を「元画像と同じフォルダ」にするか（既定 True）。"""
        return self._s.value("export/use_source_dir", True, type=bool)

    @use_source_dir.setter
    def use_source_dir(self, value: bool) -> None:
        self._s.setValue("export/use_source_dir", bool(value))

    @property
    def crop_suffix(self) -> str:
        return self._s.value("export/crop_suffix", "_crop", type=str)

    @crop_suffix.setter
    def crop_suffix(self, value: str) -> None:
        self._s.setValue("export/crop_suffix", value)

    @property
    def resize_suffix(self) -> str:
        return self._s.value("export/resize_suffix", "_resized", type=str)

    @resize_suffix.setter
    def resize_suffix(self, value: str) -> None:
        self._s.setValue("export/resize_suffix", value)

    @property
    def output_format(self) -> str:
        """空文字なら「元画像と同じ形式」。"""
        return self._s.value("export/format", "", type=str)

    @output_format.setter
    def output_format(self, value: str) -> None:
        self._s.setValue("export/format", value)

    @property
    def quality(self) -> int:
        return self._s.value("export/quality", 95, type=int)

    @quality.setter
    def quality(self, value: int) -> None:
        self._s.setValue("export/quality", int(value))

    @property
    def resample(self) -> str:
        return self._s.value("export/resample", "lanczos", type=str)

    @resample.setter
    def resample(self, value: str) -> None:
        self._s.setValue("export/resample", value)

    # ------------------------------------------------------------ 表示

    @property
    def keep_view_on_navigate(self) -> bool:
        """画像送りでズーム・選択範囲を保持するか（本アプリの肝 / §2.2）。"""
        return self._s.value("view/keep_on_navigate", True, type=bool)

    @keep_view_on_navigate.setter
    def keep_view_on_navigate(self, value: bool) -> None:
        self._s.setValue("view/keep_on_navigate", bool(value))

    @property
    def show_profiles(self) -> bool:
        return self._s.value("view/show_profiles", True, type=bool)

    @show_profiles.setter
    def show_profiles(self, value: bool) -> None:
        self._s.setValue("view/show_profiles", bool(value))

    @property
    def show_info(self) -> bool:
        return self._s.value("view/show_info", True, type=bool)

    @show_info.setter
    def show_info(self, value: bool) -> None:
        self._s.setValue("view/show_info", bool(value))

    @property
    def show_histogram(self) -> bool:
        return self._s.value("view/show_histogram", True, type=bool)

    @show_histogram.setter
    def show_histogram(self, value: bool) -> None:
        self._s.setValue("view/show_histogram", bool(value))

    @property
    def force_pixel_grid(self) -> bool:
        return self._s.value("view/force_pixel_grid", False, type=bool)

    @force_pixel_grid.setter
    def force_pixel_grid(self, value: bool) -> None:
        self._s.setValue("view/force_pixel_grid", bool(value))

    # ------------------------------------------------------------ 軽量モード

    @property
    def light_mode(self) -> str:
        return self._s.value("perf/light_mode", LIGHT_MODE_AUTO, type=str)

    @light_mode.setter
    def light_mode(self, value: str) -> None:
        self._s.setValue("perf/light_mode", value)

    @property
    def light_mode_active(self) -> bool:
        """実際に軽量モードで動くか。auto のときはマシン性能で判定する（§5.5）。"""
        mode = self.light_mode
        if mode == LIGHT_MODE_ON:
            return True
        if mode == LIGHT_MODE_OFF:
            return False
        return self._machine.is_low_spec

    @property
    def machine_description(self) -> str:
        return self._machine.describe()

    @property
    def profile_interval_ms(self) -> int:
        """プロファイル更新のスロットル間隔（§2.3 / §5.5）。"""
        return 33 if self.light_mode_active else 16

    @property
    def histogram_interval_ms(self) -> int:
        """ヒストグラム再計算のスロットル間隔。

        選択範囲のドラッグ中に毎フレーム数え直さないよう、プロファイルより
        長めに取る（§2.7）。
        """
        return 250 if self.light_mode_active else 120

    @property
    def prefetch_radius(self) -> int:
        return 1 if self.light_mode_active else 2

    @property
    def show_pixel_values(self) -> bool:
        """高倍率時に画素値を数値表示するか。軽量モードでは無効。"""
        return not self.light_mode_active

    # ------------------------------------------------------------ 直近の場所・ウィンドウ

    @property
    def last_open_dir(self) -> Path | None:
        v = self._s.value("session/last_open_dir", "", type=str)
        return Path(v) if v else None

    @last_open_dir.setter
    def last_open_dir(self, value: Path | None) -> None:
        self._s.setValue("session/last_open_dir", str(value) if value else "")

    def save_window_state(self, geometry: bytes, state: bytes) -> None:
        self._s.setValue("window/geometry", geometry)
        self._s.setValue("window/state", state)

    def window_geometry(self) -> bytes | None:
        return self._s.value("window/geometry")

    def window_state(self) -> bytes | None:
        return self._s.value("window/state")

    def sync(self) -> None:
        self._s.sync()
