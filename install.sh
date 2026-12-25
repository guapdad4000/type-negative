#!/usr/bin/env bash
set -euo pipefail

# Type Negative — Turnkey Linux Installer (Ubuntu / Debian Wayland)
# Installs dependencies, Blood v0.0.23, wgpu-native, local whisper.cpp + ggml-base.en-q5_1.bin,
# compiles Type Negative (1.6 MB native binary), configures hardware evdev Push-to-Talk,
# and starts the background systemd user daemon.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/type-negative"
LIB_DIR="$DATA_DIR/lib"
MODEL_DIR="$DATA_DIR/models"
BIN_DIR="$HOME/.local/bin"

BLOOD_VERSION="${BLOOD_VERSION:-v0.0.23}"
WGPU_VERSION="${WGPU_VERSION:-v29.0.1.1}"
MODEL_FILE="ggml-base.en-q5_1.bin"
MODEL_URL="https://huggingface.co/ggerganov/whisper.cpp/resolve/main/${MODEL_FILE}"

echo "============================================================"
echo "  TYPE NEGATIVE — Local Open-Source Dictation (in Blood)"
echo "============================================================"

# 1. System packages (Ubuntu / Debian)
if command -v apt-get >/dev/null 2>&1; then
  echo "[1/7] Installing system libraries and Wayland tools (sudo)..."
  sudo apt-get update -qq
  sudo apt-get install -y \
    clang cmake git curl unzip pkg-config \
    libharfbuzz-dev libfontconfig1-dev libvulkan-dev \
    wl-clipboard ydotool pipewire-bin
else
  echo "[1/7] Non-Debian distro detected — make sure clang, cmake, harfbuzz, fontconfig, vulkan, wl-clipboard, ydotool, and pipewire are installed."
fi

# 2. Blood toolchain
export PATH="$HOME/.blood/bin:$BIN_DIR:$PATH"
if ! command -v blood >/dev/null 2>&1; then
  echo "[2/7] Installing Blood toolchain (${BLOOD_VERSION})..."
  curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/main/install.sh | sh
  export PATH="$HOME/.blood/bin:$PATH"
else
  echo "[2/7] Blood already installed: $(blood --version || true)"
fi

# 3. wgpu-native (Vulkan GPU backend for Blood UI)
if [[ ! -f /usr/local/lib/libwgpu_native.so || ! -f /usr/local/include/webgpu/webgpu.h ]]; then
  echo "[3/7] Installing wgpu-native (${WGPU_VERSION}) into /usr/local..."
  ARCH="$(uname -m)"
  case "$ARCH" in
    x86_64)  WGPU_ARCH="x86_64" ;;
    aarch64) WGPU_ARCH="aarch64" ;;
    *) echo "Unsupported arch: $ARCH"; exit 1 ;;
  esac
  TMP_WGPU="$(mktemp -d)"
  curl -fsSL "https://github.com/gfx-rs/wgpu-native/releases/download/${WGPU_VERSION}/wgpu-linux-${WGPU_ARCH}-release.zip" \
    -o "$TMP_WGPU/wgpu.zip"
  unzip -qo "$TMP_WGPU/wgpu.zip" -d "$TMP_WGPU/out"
  sudo mkdir -p /usr/local/include/webgpu /usr/local/lib
  sudo cp -a "$TMP_WGPU/out/include/webgpu/"* /usr/local/include/webgpu/
  sudo cp -a "$TMP_WGPU/out/lib/libwgpu_native.so" /usr/local/lib/
  sudo ldconfig
  rm -rf "$TMP_WGPU"
else
  echo "[3/7] wgpu-native already present in /usr/local."
fi

# 4. Fetch Blood UI packages into ./pkg/
echo "[4/7] Fetching Blood UI packages..."
bash "$REPO_ROOT/scripts/fetch-blood-ui.sh"

# 5. Local whisper.cpp shared libraries + quantized Whisper model
mkdir -p "$LIB_DIR" "$MODEL_DIR" "$BIN_DIR"
if [[ ! -f "$LIB_DIR/libwhisper.so.1" ]] && ! ldconfig -p 2>/dev/null | grep -q "libwhisper.so.1"; then
  if [[ -f "$HOME/.cache/hyperframes/whisper/whisper.cpp/build/src/libwhisper.so.1" ]]; then
    echo "[5/7] Linking existing local whisper.cpp shared libraries..."
    cp -a "$HOME/.cache/hyperframes/whisper/whisper.cpp/build/src/libwhisper.so"* "$LIB_DIR/"
    cp -a "$HOME/.cache/hyperframes/whisper/whisper.cpp/build/ggml/src/libggml"*.so* "$LIB_DIR/"
  else
    echo "[5/7] Building local whisper.cpp shared libraries (CPU AVX/SIMD)..."
    TMP_WH="$(mktemp -d)"
    git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git "$TMP_WH/whisper.cpp"
    cmake -S "$TMP_WH/whisper.cpp" -B "$TMP_WH/whisper.cpp/build" \
      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=OFF
    cmake --build "$TMP_WH/whisper.cpp/build" -j"$(nproc)"
    cp -a "$TMP_WH/whisper.cpp/build/src/libwhisper.so"* "$LIB_DIR/"
    cp -a "$TMP_WH/whisper.cpp/build/ggml/src/libggml"*.so* "$LIB_DIR/"
    rm -rf "$TMP_WH"
  fi
else
  echo "[5/7] whisper.cpp shared libraries ready."
fi

if [[ ! -f "$MODEL_DIR/$MODEL_FILE" ]]; then
  if [[ -f "$HOME/.cache/hyperframes/whisper/models/$MODEL_FILE" ]]; then
    ln -sf "$HOME/.cache/hyperframes/whisper/models/$MODEL_FILE" "$MODEL_DIR/$MODEL_FILE"
  else
    echo "[5/7] Downloading Whisper model ($MODEL_FILE, ~57 MB)..."
    curl -fL --progress-bar "$MODEL_URL" -o "$MODEL_DIR/$MODEL_FILE"
  fi
fi

# 6. Build & install Type Negative native binary
echo "[6/7] Building Type Negative release binary..."
cd "$REPO_ROOT"
blood check
blood test type_negative
blood build type_negative.main --release -o "$REPO_ROOT/type-negative"
install -m 755 "$REPO_ROOT/type-negative" "$BIN_DIR/type-negative"
echo "Installed: $BIN_DIR/type-negative ($(du -h "$BIN_DIR/type-negative" | awk '{print $1}'))"

# 7. Configure Wayland Push-to-Talk (udev uaccess + ydotool + systemd user daemon)
echo "[7/7] Configuring hardware Push-to-Talk (hold Ctrl+Alt+Space) & systemd user service..."
sudo tee /etc/udev/rules.d/70-type-negative-input.rules >/dev/null <<'EOF'
# Allow the active desktop user direct read access to keyboard evdev devices
# (for true Push-to-Talk release detection on Wayland) and uinput for ydotool paste.
KERNEL=="uinput", GROUP="input", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_KEYBOARD}=="1", GROUP="input", MODE="0660", TAG+="uaccess"
EOF
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=input --action=change || true
sudo udevadm trigger --name-match=uinput --action=change || true
sudo usermod -aG input "$USER" || true

mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/type-negative.service" <<EOF
[Unit]
Description=Type Negative — Local Dictation Daemon (Blood + whisper.cpp + Vulkan)
After=graphical-session.target pipewire.service ydotool.service

[Service]
Type=simple
ExecStart=$BIN_DIR/type-negative daemon
Restart=on-failure
RestartSec=2
Environment=PATH=$BIN_DIR:$HOME/.blood/bin:/usr/local/bin:/usr/bin:/bin

[Install]
WantedBy=graphical-session.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now ydotool.service 2>/dev/null || true
systemctl --user enable --now type-negative.service

echo ""
echo "Done! Type Negative is live in the background."
echo "  • Hold Ctrl + Alt + Space anywhere on your desktop, speak, and release to paste."
echo "  • Press Tab (or click A/B) to switch between Crimson ASCII and Blood Cells."
echo "  • Click the beating anatomical heart (or release PTT) to stop & paste."
echo "  • Run 'type-negative demo' to preview the visuals anytime."
