#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_DIR="${ROOT_DIR}/build/MeetScribe.app"
CONTENTS_DIR="${APP_DIR}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
SRC="${ROOT_DIR}/macos/MeetScribeRecorder/Sources/main.swift"
PLIST="${ROOT_DIR}/macos/MeetScribeRecorder/Info.plist"
BIN="${MACOS_DIR}/MeetScribeRecorder"

mkdir -p "${MACOS_DIR}"
cp "${PLIST}" "${CONTENTS_DIR}/Info.plist"

echo "[build] Compiling MeetScribeRecorder (arm64, ScreenCaptureKit)..."
swiftc -O -swift-version 5 \
  -framework Foundation \
  -framework AppKit \
  -framework CoreGraphics \
  -framework CoreMedia \
  -framework AVFoundation \
  -framework ScreenCaptureKit \
  "${SRC}" -o "${BIN}"

echo "[build] Ad-hoc signing ${APP_DIR}..."
codesign --force --deep --sign - "${APP_DIR}" >/dev/null
echo "[build] Done -> ${BIN}"
