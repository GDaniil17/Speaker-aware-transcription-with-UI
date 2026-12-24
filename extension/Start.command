#!/bin/bash
# One-click start on Apple silicon Macs: verified uv, private Python, libraries, model, server.
cd "$(dirname "$0")" || exit 1
fail() {
  echo
  echo "Speaker Live остановлен. ${1:-Причина указана выше.}"
  [ -t 0 ] && read -r -p "Нажмите Enter, чтобы закрыть окно. "
  exit 1
}
[ "$(uname -sm)" = "Darwin arm64" ] || fail "Нужен Mac с процессором Apple (M1 или новее)."
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
export UV_PROJECT_ENVIRONMENT=.venv
echo
echo "  Speaker Live"
echo "  Первый запуск скачивает Python, библиотеки и модель распознавания."
echo "  Нужно около 10 ГБ свободного места. Следующие запуски быстрые."
echo
UV="$(command -v uv)"
if [ -z "$UV" ]; then
  TOOLS="$PWD/.tools"
  export UV_PYTHON_INSTALL_DIR="$TOOLS/python"
  UV="$TOOLS/uv-0.7.12/uv-0.7.12.data/scripts/uv"
  if [ ! -x "$UV" ]; then
    echo "[1/3] Загрузка установщика"
    mkdir -p "$TOOLS" || fail
    curl -fL --progress-bar -o "$TOOLS/uv.zip" "https://files.pythonhosted.org/packages/b9/a9/0f27e16e161f98240a328b5201b8abf178b751fde4fc56c54c1321812cd5/uv-0.7.12-py3-none-macosx_11_0_arm64.whl" || fail "Проверьте интернет."
    echo "e70a4393fd6a09b056e1ac500fe2b796d26c30783194868c6801ea08c3bbf863  $TOOLS/uv.zip" | shasum -a 256 -c - >/dev/null || fail "Файл установщика повреждён."
    unzip -qo "$TOOLS/uv.zip" -d "$TOOLS/uv-0.7.12" && rm "$TOOLS/uv.zip" && chmod +x "$UV" || fail
  fi
fi
echo "[2/3] Python и библиотеки"
"$UV" sync --frozen --no-dev --inexact --python 3.12 || fail "Проверьте интернет и свободное место."
[ "$1" = "--install-only" ] && exit 0
PY=.venv/bin/python
"$PY" build.py >/dev/null || fail
echo "[3/3] Запуск. Не закрывайте это окно."
"$PY" server.py "$@" || fail
