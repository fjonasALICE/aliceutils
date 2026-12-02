#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/.." && pwd)
cd "$repo_root"

config="${MATTERMOST_SERVER_CONFIG:-$repo_root/.dir/mattermost.yaml}"
host="${MATTERMOST_SERVER_HOST:-0.0.0.0}"
port="${MATTERMOST_SERVER_PORT:-8765}"

if [[ ! -f "$config" ]]; then
    printf 'Missing Mattermost config file: %s\n' "$config" >&2
    exit 1
fi

python_bin=python3
if [[ -x "$repo_root/.venv_indico_assistant/bin/python" ]]; then
    python_bin="$repo_root/.venv_indico_assistant/bin/python"
elif [[ -x "$repo_root/.venv_alicemeetingassistant/bin/python" ]]; then
    python_bin="$repo_root/.venv_alicemeetingassistant/bin/python"
fi

host_name=$(hostname -f)
printf 'Mattermost request URL pattern: http://%s:%s/<command-name>\n' "$host_name" "$port"
printf 'Listening on %s:%s; press Ctrl+C to stop.\n' "$host" "$port"

exec "$python_bin" "$script_dir/mattermost_server.py" --config "$config" --host "$host" --port "$port"
