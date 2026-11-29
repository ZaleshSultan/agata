#!/bin/sh
# Run as the dedicated, unprivileged SSH account on Debian, from this checkout.
set -eu
umask 077
src=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd -P)
prefix="$HOME/.local/share/agata-ambient"
python3 -m venv "$prefix/venv"
py="$prefix/venv/bin/python"
"$py" -m pip install 'cryptography>=42' 'filelock>=3.18,<5'
dest=$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/ambient
mkdir -p "$dest"
for module in __init__ store presence engine remote; do
    install -m 600 "$src/ambient/$module.py" "$dest/$module.py"
done

units="$HOME/.config/systemd/user"
mkdir -p "$units"
cat > "$units/agata-ambient-prune.service" <<'UNIT'
[Unit]
Description=Expire AGATA private routing metadata
[Service]
Type=oneshot
UMask=0077
ExecStart=%h/.local/share/agata-ambient/venv/bin/python -I -m ambient.remote prune
UNIT
cat > "$units/agata-ambient-prune.timer" <<'UNIT'
[Unit]
Description=Prune AGATA ambient journal hourly
[Timer]
OnStartupSec=1min
OnCalendar=hourly
Persistent=true
[Install]
WantedBy=timers.target
UNIT
systemctl --user daemon-reload
systemctl --user enable --now agata-ambient-prune.timer
printf 'SSH forced command: %s -I -m ambient.remote serve\n' "$py"

