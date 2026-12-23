#!/bin/sh
set -eu

ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$ROOT/.venv/bin/python"
STUDIO_DEPS="$ROOT/artifacts/studio/deps"
HOST="127.0.0.1"
PORT="${STUDIO_API_PORT:-8000}"

if [ ! -x "$PYTHON" ]; then
  echo "Hata: Sanal ortam bulunamadı ($PYTHON). Önce .venv kurulumunu tamamlayın." >&2
  exit 1
fi

if [ ! -d "$STUDIO_DEPS" ]; then
  echo "Hata: İzole Studio API bağımlılıkları bulunamadı ($STUDIO_DEPS)." >&2
  echo "Kurulum: .venv/bin/python -m pip install --target artifacts/studio/deps -r requirements-studio.txt" >&2
  exit 1
fi

export MPLBACKEND=Agg
export MPLCONFIGDIR="$ROOT/artifacts/tinycd/mpl"
mkdir -p "$MPLCONFIGDIR"
export PYTHONPATH="$STUDIO_DEPS${PYTHONPATH:+:$PYTHONPATH}"

# Check FastAPI/Uvicorn/multipart availability and verify local port is free before launch.
"$PYTHON" -B -c "
import socket, sys
for mod in ('fastapi', 'uvicorn', 'multipart'):
    try:
        __import__(mod)
    except Exception as exc:
        print(f'Hata: Gerekli Studio API paketi eksik ({mod}): {exc}', file=sys.stderr)
        sys.exit(1)
port = int(sys.argv[1])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(('127.0.0.1', port))
    except OSError:
        print(f'Hata: 127.0.0.1:{port} portu zaten kullanımda. Farklı port için STUDIO_API_PORT=<port> ./run_studio_api.sh kullanın.', file=sys.stderr)
        sys.exit(1)
" "$PORT"

echo "Studio API başlatılıyor: http://$HOST:$PORT (durdurmak için Ctrl+C)"
exec "$PYTHON" -B -m uvicorn studio.backend.app:app --host "$HOST" --port "$PORT" --workers 1
