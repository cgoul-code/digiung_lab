#!/usr/bin/env bash
# Lokal utviklingsserver mot ekte Azure OpenAI, med egne data under .devdata/.
#
#   scripts/dev_server.sh            # start i forgrunnen
#   scripts/dev_server.sh start      # start i bakgrunnen (PID og logg i .devdata/)
#   scripts/dev_server.sh stop       # stopp bakgrunnsserveren
#   scripts/dev_server.sh status     # kjører den, og hva svarer /health?
#
# Alle stier (dokumentbanker, indekser, kildefiler, innstillinger, historikk)
# peker inn i .devdata/, så repoets JSON-filer og produksjonsdata blir ikke rørt.
# Azure OpenAI-innstillingene leses fra .env (server/config.py laster den ved
# oppstart; variabler som allerede er satt i miljøet vinner).
# Fyll serveren med testbanker med: .venv/bin/python scripts/dev_seed.py
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEV="${DEVDATA_DIR:-$ROOT/.devdata}"
HOST="${DEV_HOST:-127.0.0.1}"
PORT="${DEV_PORT:-8000}"
PID_FILE="$DEV/server.pid"
LOG_FILE="$DEV/server.log"

mkdir -p "$DEV/indexes" "$DEV/data" "$DEV/settings"

export DOCUMENT_STORE_PATH="$DEV/document_store.json"
export INDEX_STORAGE="$DEV/indexes"
export DATA_DIR="$DEV/data"
export SETTINGS_DIR="$DEV/settings"
# Aldri blob-speiling fra et utviklingsoppsett.
export USE_BLOB_INDEXES=false
# net_guard ignorerer HTTP(S)_PROXY som standard. Bak en utgående proxy (f.eks.
# en sky-sandkasse med TLS-inspeksjon) må URL-henting gå via proxyen, ellers
# feiler den på sertifikatet. Påvirker bare denne lokale serveren.
if [ -n "${HTTPS_PROXY:-${https_proxy:-}}" ]; then
    export NET_GUARD_ALLOW_PROXY="${NET_GUARD_ALLOW_PROXY:-1}"
fi

[ -f "$DOCUMENT_STORE_PATH" ] || echo '{}' > "$DOCUMENT_STORE_PATH"

HYPERCORN=("$ROOT/.venv/bin/hypercorn" query_server:app --bind "$HOST:$PORT" --workers 1)

running_pid() {
    [ -f "$PID_FILE" ] || return 1
    local pid
    pid="$(cat "$PID_FILE")"
    kill -0 "$pid" 2>/dev/null && echo "$pid"
}

cd "$ROOT"
case "${1:-fg}" in
    fg)
        exec "${HYPERCORN[@]}"
        ;;
    start)
        if pid="$(running_pid)"; then
            echo "Kjører allerede (PID $pid). Logg: $LOG_FILE"
            exit 0
        fi
        nohup "${HYPERCORN[@]}" >>"$LOG_FILE" 2>&1 &
        echo $! > "$PID_FILE"
        echo "Startet (PID $!) på http://$HOST:$PORT — logg: $LOG_FILE"
        ;;
    stop)
        if pid="$(running_pid)"; then
            kill "$pid"
            rm -f "$PID_FILE"
            echo "Stoppet PID $pid"
        else
            echo "Ingen server kjører fra $PID_FILE"
        fi
        ;;
    status)
        if pid="$(running_pid)"; then
            echo "Kjører (PID $pid). Logg: $LOG_FILE"
            curl -s "http://$HOST:$PORT/health" || true
            echo
        else
            echo "Kjører ikke"
            exit 1
        fi
        ;;
    *)
        echo "Bruk: $0 [fg|start|stop|status]" >&2
        exit 2
        ;;
esac
