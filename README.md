<p align="center">
  <img src="assets/banner.jpg" alt="Type Negative — Local Open-Source Dictation in Blood" width="100%" />
</p>

<h1 align="center">TYPE NEGATIVE</h1>

<p align="center">
  <strong>Zero typing. Universal donor for every text field on your desktop.</strong><br/>
  100% local, 100% free, open-source Wispr Flow–style dictation for Linux — written in <a href="https://github.com/anomalyco/blood">Blood</a>.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/binary-1.6%20MB-crimson?style=for-the-badge" alt="1.6 MB Binary" />
  <img src="https://img.shields.io/badge/idle%20CPU-0.0%25-111111?style=for-the-badge" alt="0.0% Idle CPU" />
  <img src="https://img.shields.io/badge/language-Blood%20v0.0.23-99001c?style=for-the-badge" alt="Blood v0.0.23" />
  <img src="https://img.shields.io/badge/backend-Vulkan%20%2B%20whisper.cpp-222222?style=for-the-badge" alt="Vulkan + whisper.cpp" />
  <img src="https://img.shields.io/badge/license-MIT-8b0018?style=for-the-badge" alt="MIT License" />
</p>

---

## Live Demo

Hold **`Ctrl + Alt + Space`**, talk naturally, watch your spoken words stream live and rain crimson ASCII letters into the beating heart, then let go to paste straight into whatever window you're in:

<p align="center">
  <a href="assets/demo.mp4" title="Click to watch the full 66-second HD screencast">
    <img src="assets/demo.gif" alt="Type Negative live Push-to-Talk dictation demo on Ubuntu Wayland" width="100%" />
  </a>
  <br/>
  <sub><a href="assets/demo.mp4">Watch full 66s HD desktop recording (assets/demo.mp4)</a></sub>
</p>

---

## Two Built-In Visual Modes (`Tab` or `A`/`B`)

Every visual element is physically connected into one living circulatory loop rendered at **2× HiDPI (`1160×412`)** directly to Vulkan via `wgpu-native` (`~60–110 µs` GPU submit):

| Mode A — **Crimson ASCII Heart** | Mode B — **Red Blood Cells Heart** |
| :---: | :---: |
| <img src="assets/mode-a-ascii.png" alt="Mode A: Crimson ASCII Heart" width="100%" /> | <img src="assets/mode-b-cells.png" alt="Mode B: Red Blood Cells Heart" width="100%" /> |

### How the Connected UI Works
1. **Live Streaming Words → Falling Spoken Letters:** As local `whisper.cpp` streams words (`~70–145 ms` warm partials), the actual characters from your speech peel off the transcript with crimson comet trails, splash sparks onto the crest of the glowing audio-reactive pile, and weave directly into the ASCII mound.
2. **ASCII Pile → Bottom Perimeter Vein:** 4 sculpted translucent wet-glass crimson capillary roots drain biconcave red blood cells from the base of the pile straight into the bottom perimeter vein.
3. **ASCII Pile → Beating 3D Anatomical Heart:** A double-walled arterial conduit connects the pile directly into the bottom-right **physical anatomical heart** (which doubles as the clickable Stop button) — carrying both rushing red blood cells and a live 60fps PCM voice oscilloscope filament.
4. **Beating Heart → Singular Glass Vein Border:** The 3D normal-shaded wet-myocardium heart beats directly to your voice (`AGC` + 3-band FFT + syllable onset punch), firing up to 4 overlapping scarlet pressure shockwaves out its two curved outflow arteries to pump 96 two-layer parallax red blood cells around the entire floating card.

---

## Footprint & Performance

No Electron, no Python runtime, no cloud API keys, no subscriptions, and zero audio ever leaves your machine.

| Metric | Type Negative |
| :--- | :--- |
| **Compiled Native Binary** | **`1.6 MB`** (`blood build --release`) |
| **App Source Code** | `~4,200` lines (`app/src/*.blood` + `app/native/wf_native.c`) |
| **Local Whisper Model** | `57 MB` (`ggml-base.en-q5_1.bin`, optional `466 MB` `small.en`) |
| **Idle Daemon CPU** | **`0.0%`** (background `systemd --user` service stays warm & hidden) |
| **Warm Daemon RAM** | `~270 MB` RSS (Whisper model loaded warm + Vulkan ready) |
| **GPU Frame Submit** | `~55–110 µs` p50 (`580×206@2x` ARGB Wayland transparent panel) |
| **Live Partial Latency** | `~70–145 ms` (multi-segment 10s sliding preview + full-buffer final pass) |

---

## Quick Install (Ubuntu / Debian Wayland)

```bash
git clone https://github.com/guapdad4000/type-negative.git
cd type-negative
./install.sh
```

`install.sh` handles everything automatically:
- Installs build & Wayland dependencies (`clang`, `cmake`, `libharfbuzz-dev`, `libfontconfig1-dev`, `libvulkan-dev`, `wl-clipboard`, `ydotool`, `pipewire-bin`).
- Installs **Blood (`v0.0.23`)** and **`wgpu-native` (`v29.0.1.1`)** if missing.
- Sparse-fetches the pinned Blood UI packages (`pkg/abi`, `pkg/verify`, `pkg/ui`) via [scripts/fetch-blood-ui.sh](scripts/fetch-blood-ui.sh).
- Builds local `whisper.cpp` shared libraries into `~/.local/share/type-negative/lib/` and downloads `ggml-base.en-q5_1.bin` (`57 MB`) into `~/.local/share/type-negative/models/`.
- Compiles and installs `~/.local/bin/type-negative`.
- Installs `/etc/udev/rules.d/70-type-negative-input.rules` (for true hardware `evdev` Push-to-Talk key-release detection on Wayland without root), enables `ydotool.service`, and starts `type-negative.service`.

> **Note:** On a brand-new install, if `Ctrl + Alt + Space` doesn't trigger immediately, log out and back in once (or run `sudo udevadm trigger --subsystem-match=input --action=change`) so your `uaccess`/`input` group permissions apply to your session.

---

## Controls & Usage

### Hotkeys
| Action | Control |
| :--- | :--- |
| **Push-to-Talk (default)** | **Hold `Ctrl + Alt + Space`**, speak, **release** to stop & auto-paste |
| **Switch Visual Mode (ASCII / Cells)** | `Tab` or click the bottom-left **`A`/`B`** badge |
| **Stop & Paste manually** | Click the bottom-right **Beating Heart** or press `Enter` |
| **Cancel dictation** | `Esc` |
| **Switch local Whisper model** | `M` (toggles `ggml-base.en-q5_1.bin` ↔ `ggml-small.en.bin`) |

### CLI Reference

```bash
# Run background Push-to-Talk daemon (managed by systemd user service)
type-negative daemon

# Choose a different Push-to-Talk trigger key (chord | ralt | f9)
type-negative daemon --ptt ralt
type-negative daemon --ptt f9

# Preview the connected Blood circulatory UI anytime without talking
type-negative demo
type-negative demo --mode b

# Control a running daemon via Unix IPC socket
type-negative toggle
type-negative start
type-negative stop
type-negative cancel

# Transcribe a 16 kHz mono WAV file directly from the terminal
type-negative transcribe sample.wav

# View local JSONL dictation history (~/.local/share/type-negative/history.jsonl)
type-negative history

# Delivery mode: ctrl-v (default), type (ydotool keystrokes), or copy (clipboard only)
type-negative daemon --paste ctrl-v

# Use a custom local GGML Whisper model
type-negative daemon --model /path/to/ggml-medium.en.bin
# or set TYPE_NEGATIVE_MODEL=/path/to/model.bin
```

---

## Architecture

```text
type-negative/
├── workspace.blood              # Blood workspace manifest
├── install.sh                   # One-command Linux setup + systemd PTT daemon
├── scripts/
│   └── fetch-blood-ui.sh        # Sparse-fetches pinned Blood v0.0.23 UI packages
└── app/
    ├── package.blood            # Package manifest + C FFI link config
    ├── src/
    │   ├── main.blood           # Wayland floating panel, IPC, streaming Whisper state
    │   ├── renderer.blood       # 2x HiDPI circulatory engine (falling letters, capillaries, 3D heart, 2-layer vein, dual-channel bloom)
    │   ├── dsp.blood            # Pure-Blood 256-pt radix-2 FFT, studio AGC, 3-band voice energy, 64-pt PCM oscilloscope
    │   ├── dsp_tests.blood      # DSP unit tests (`blood test type_negative`)
    │   ├── font5x7.blood        # Crisp 5x7 ASCII glyph bitmap table
    │   └── ffi.blood            # Typed Blood extern service bindings
    └── native/
        ├── wf_native.c          # PipeWire capture, dlopen libwhisper.so worker, evdev PTT, wl-copy + ydotool delivery
        └── include/             # whisper.h & ggml C headers
```

### Build & Test Manually

```bash
./scripts/fetch-blood-ui.sh
blood check
blood test type_negative
blood build type_negative.main --release -o ./type-negative
```

---

## Credits & Acknowledgments

- **[Blood](https://github.com/anomalyco/blood)** — systems programming language & native Vulkan UI framework powering the entire app.
- **[whisper.cpp](https://github.com/ggml-org/whisper.cpp)** — blazing-fast local C/C++ Whisper inference.
- **[wgpu-native](https://github.com/gfx-rs/wgpu-native)** — Vulkan rendering backend.

---

## License

[MIT](LICENSE) — free forever. Fork it, port it to macOS/Windows, hack on the shaders & vessels, and enjoy the blood fest.
