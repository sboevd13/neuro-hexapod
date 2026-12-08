#!/usr/bin/env bash
# Start the original simulator from WSL/Linux without activating a venv.
set -eu
cd -- "$(dirname -- "$0")"
export PYGAME_HIDE_SUPPORT_PROMPT=1
env_dir="${XDG_CACHE_HOME:-$HOME/.cache}/neuro-hexapod/previous"
for py in .venv-diploma/bin/python .venv/bin/python .venv-laptop-cpu/bin/python \
          .venv-laptop/bin/python venv/bin/python "$env_dir/bin/python" python3; do
    if "$py" -c 'import sys, numpy, mujoco, pygame; sys.exit(not (sys.version_info >= (3,10) and mujoco.__version__ == "3.2.7" and pygame.version.ver == "2.6.1"))' 2>/dev/null; then
        exec "$py" -m hexapod "$@"
    fi
done

# Install only in our own environment, keeping existing environments intact.
if ! "$env_dir/bin/python" -m pip --version >/dev/null 2>&1; then
    for py in python3.12 python3.11 python3.10 python3; do
        if command -v "$py" >/dev/null && "$py" -c 'import sys; sys.exit(not ((3,10) <= sys.version_info[:2] <= (3,13)))'; then
            if ! "$py" -m venv "$env_dir"; then
                echo "Для создания окружения в Ubuntu установи пакет venv для $py." >&2
                exit 1
            fi
            break
        fi
    done
fi
if [[ ! -x "$env_dir/bin/python" ]]; then
    echo "Нужен Python 3.10–3.13 с модулем venv. Рекомендуется Python 3.12." >&2
    exit 1
fi
"$env_dir/bin/python" -m pip install -r requirements-diploma.txt
exec "$env_dir/bin/python" -m hexapod "$@"
