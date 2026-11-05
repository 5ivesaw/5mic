#!/usr/bin/env bash
# =============================================================================
# install.sh — Smart Zero-Waste Installer & Optional GitHub Publisher for 5mic v2.0
# - Automatically scans your system for existing Vosk/Whisper models and reuses them
# - NEVER downloads any model without asking your permission first
# - Cleans up any broken PipeWire loopback modules
# - Optionally pushes & publishes to https://github.com/5ivesaw/5mic in one step
# =============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR="${HOME}/.local/lib/5mic"
BIN_DIR="${HOME}/.local/bin"
MODELS_DIR="${HOME}/.local/share/5mic/models"

echo "=================================================================="
echo " 5mic v2.0 — Smart Local Installer & GitHub Publisher"
echo "=================================================================="

# 1. Clean up any leftover PipeWire loopback modules that could cause feedback
if command -v pactl >/dev/null 2>&1; then
    pactl list short modules 2>/dev/null | awk '/module-loopback/ && tolower($0) ~ /mimic/ {print $1}' | while read -r mid; do
        if [ -n "${mid}" ]; then
            pactl unload-module "${mid}" 2>/dev/null || true
            echo "[+] Removed leftover PipeWire loopback module ${mid}"
        fi
    done
fi

# 2. Scan the system for any ALREADY installed Vosk model BEFORE copying/overwriting
EXISTING_MODEL_PATH=""
SEARCH_PATHS=(
    "${MODELS_DIR}/vosk-model-small-en-us-0.15"
    "${MODELS_DIR}/vosk-model-en-us-0.22-lgraph"
    "${MODELS_DIR}/default-en"
    "${HOME}/.local/lib/5mic/_internal/models/default-en"
    "${HOME}/.local/lib/5mic/models/default-en"
    "${ROOT_DIR}/models/default-en"
    "${ROOT_DIR}/models/vosk-model-small-en-us-0.15"
)

for candidate in "${SEARCH_PATHS[@]}"; do
    if [ -d "${candidate}" ] && [ -d "${candidate}/am" -o -d "${candidate}/conf" ]; then
        EXISTING_MODEL_PATH="${candidate}"
        break
    fi
done

# Also check ~/.cache/vosk if not found in standard paths
if [ -z "${EXISTING_MODEL_PATH}" ] && [ -d "${HOME}/.cache/vosk" ]; then
    FOUND_CACHE="$(find "${HOME}/.cache/vosk" -maxdepth 2 -type d -name "vosk-model*" | head -n 1 || true)"
    if [ -n "${FOUND_CACHE}" ]; then
        EXISTING_MODEL_PATH="${FOUND_CACHE}"
    fi
fi

mkdir -p "${INSTALL_DIR}" "${BIN_DIR}" "${MODELS_DIR}" "${INSTALL_DIR}/models"

# Preserve existing model inside ~/.local/share/5mic/models/default-en if it was inside ~/.local/lib/5mic/_internal
if [ -n "${EXISTING_MODEL_PATH}" ]; then
    echo "[✓] Found existing STT model on your system: ${EXISTING_MODEL_PATH}"
    if [[ "${EXISTING_MODEL_PATH}" == "${HOME}/.local/lib/5mic"* ]] && [ ! -d "${MODELS_DIR}/default-en" ]; then
        echo "[+] Preserving existing model into ${MODELS_DIR}/default-en (zero download needed)..."
        cp -r "${EXISTING_MODEL_PATH}" "${MODELS_DIR}/default-en"
        EXISTING_MODEL_PATH="${MODELS_DIR}/default-en"
    fi
    ln -sfn "${EXISTING_MODEL_PATH}" "${INSTALL_DIR}/models/default-en"
else
    echo "[!] No existing Vosk model found on your system."
    read -r -p "Would you like to download a model now? [1=vosk-small 40MB, 2=vosk-lgraph 128MB, n=Skip] (default: n): " DL_CHOICE
    DL_CHOICE="${DL_CHOICE:-n}"
    case "${DL_CHOICE}" in
        1|y|Y)
            echo "[+] Downloading vosk-model-small-en-us-0.15 (40 MB)..."
            curl -L -o /tmp/vosk-small.zip "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
            unzip -q -o /tmp/vosk-small.zip -d "${MODELS_DIR}/"
            ln -sfn "${MODELS_DIR}/vosk-model-small-en-us-0.15" "${INSTALL_DIR}/models/default-en"
            rm -f /tmp/vosk-small.zip
            ;;
        2)
            echo "[+] Downloading vosk-model-en-us-0.22-lgraph (128 MB)..."
            curl -L -o /tmp/vosk-lgraph.zip "https://alphacephei.com/vosk/models/vosk-model-en-us-0.22-lgraph.zip"
            unzip -q -o /tmp/vosk-lgraph.zip -d "${MODELS_DIR}/"
            ln -sfn "${MODELS_DIR}/vosk-model-en-us-0.22-lgraph" "${INSTALL_DIR}/models/default-en"
            rm -f /tmp/vosk-lgraph.zip
            ;;
        *)
            echo "[i] Skipping model download (you can download or switch models anytime inside 5mic with F6 or '5mic model')."
            ;;
    esac
fi

# 3. Install 5mic v2.0 Python source & assets into ~/.local/lib/5mic
cp -r "${ROOT_DIR}/src" "${ROOT_DIR}/assets" "${ROOT_DIR}/bridges" "${ROOT_DIR}/scripts" "${ROOT_DIR}/config.default.toml" "${INSTALL_DIR}/"

# 4. Create universal launcher in ~/.local/bin/5mic (overriding old PyInstaller symlink cleanly)
rm -f "${BIN_DIR}/5mic"
cat > "${BIN_DIR}/5mic" << 'EOF'
#!/usr/bin/env bash
exec python3 "${HOME}/.local/lib/5mic/src/main.py" "$@"
EOF
chmod +x "${BIN_DIR}/5mic"

echo "[✓] 5mic v2.0 installed to ${BIN_DIR}/5mic!"

# 5. Optional One-Step GitHub Publish
echo ""
read -r -p "Would you also like to push/publish this repo to https://github.com/5ivesaw/5mic now? [y/N]: " PUB_CHOICE
PUB_CHOICE="${PUB_CHOICE:-n}"
if [[ "${PUB_CHOICE}" =~ ^[Yy]$ ]]; then
    bash "${ROOT_DIR}/publish_to_github.sh"
else
    echo "[i] Skipped GitHub push (run ./publish_to_github.sh whenever you want to publish)."
fi

echo ""
echo "=================================================================="
echo " Done! Type '5mic' in your terminal to launch the all-in-one TUI."
echo "=================================================================="
