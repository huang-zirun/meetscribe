#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PLIST_PATH="${HOME}/Library/LaunchAgents/com.huangzirun.meetscribe.plist"
LOG_DIR="${ROOT_DIR}/.cache"
mkdir -p "${HOME}/Library/LaunchAgents" "${LOG_DIR}"

BIN_PATH="${ROOT_DIR}/.venv/bin/meetscribe"
if [[ ! -x "${BIN_PATH}" ]]; then
  echo "ERROR: 未找到 ${BIN_PATH}，请先运行 \`uv sync --extra asr\`" >&2
  exit 1
fi

cat > "${PLIST_PATH}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.huangzirun.meetscribe</string>
    <key>ProgramArguments</key>
    <array>
        <string>${BIN_PATH}</string>
        <string>watch</string>
    </array>
    <key>WorkingDirectory</key>
    <string>${ROOT_DIR}</string>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
    </dict>
    <key>StandardOutPath</key>
    <string>${LOG_DIR}/watch.out.log</string>
    <key>StandardErrorPath</key>
    <string>${LOG_DIR}/watch.err.log</string>
</dict>
</plist>
EOF

launchctl bootout "gui/$(id -u)/com.huangzirun.meetscribe" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "${PLIST_PATH}"
echo "[launchd] 已安装并启动: ${PLIST_PATH}"
