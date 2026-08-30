#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# imgscope: Linux (WSL2 / Jetson) 向けの system 依存インストール
#
# PySide6 の Qt は xcb プラットフォームプラグイン経由で動くため、いくつかの
# 共有ライブラリを apt で入れる必要がある。ホイールには同梱されていない。
#
# 使い方:  bash scripts/setup-linux.sh
# ---------------------------------------------------------------------------
set -euo pipefail

PACKAGES=(
    # OpenGL / EGL — Qt6 GUI の起動に必須
    libgl1
    libegl1
    libglib2.0-0
    # キーボード
    libxkbcommon-x11-0
    # xcb プラットフォームプラグインの依存
    libxcb-cursor0
    libxcb-icccm4
    libxcb-image0
    libxcb-keysyms1
    libxcb-randr0
    libxcb-render-util0
    libxcb-shape0
    libxcb-xinerama0
    libxcb-xkb1
)

echo "==> apt でQtの依存ライブラリを導入します"
sudo apt-get update
sudo apt-get install -y --no-install-recommends "${PACKAGES[@]}"

# ---------------------------------------------------------------------------
# 自己診断: 実際に不足している .so が無いか確認する。
# ディストリビューションやバージョンによって必要なパッケージは変わるため、
# リストを信じずに実測する。
# ---------------------------------------------------------------------------
echo
echo "==> 依存の自己診断"

VENV_DIR="${VIRTUAL_ENV:-.venv}"
QT_LIB_DIR="$(find "$VENV_DIR" -name 'libQt6Core.so.6' -print -quit 2>/dev/null | xargs -r dirname || true)"

if [[ -z "$QT_LIB_DIR" ]]; then
    echo "   PySide6 が未インストールのため診断をスキップします。"
    echo "   先に 'uv sync' を実行してから、もう一度このスクリプトを流してください。"
    exit 0
fi

MISSING="$(
    {
        for f in "$QT_LIB_DIR"/libQt6*.so.6; do ldd "$f" 2>/dev/null || true; done
        while IFS= read -r p; do ldd "$p" 2>/dev/null || true; done \
            < <(find "$VENV_DIR" -path '*plugins/platforms/*.so' 2>/dev/null)
    } | awk '/not found/ {print $1}' | sort -u
)"

if [[ -n "$MISSING" ]]; then
    echo "   まだ不足している共有ライブラリがあります:"
    echo "$MISSING" | sed 's/^/     - /'
    echo
    echo "   'apt-file search <ライブラリ名>' で提供パッケージを調べて追加してください。"
    echo "   このスクリプトの PACKAGES 配列にも追記をお願いします。"
    exit 1
fi

echo "   不足なし。"
echo
echo "==> 起動確認"
echo "   QT_QPA_PLATFORM=offscreen uv run python -c \"from PySide6.QtWidgets import QApplication; QApplication([]); print('ok')\""
echo
echo "WSL2 の場合は次を ~/.bashrc に追加してください（XWayland 経由の方が安定します）:"
echo "   export QT_QPA_PLATFORM=xcb"
