# OpenSkydive on macOS (experimental)

On a Mac, OpenSkydive currently works as a **desktop client for a remote
motor**: the harness runs on the Mac, captures the screen and injects input,
and the model runs on a Linux GPU machine. Running the model itself on Apple
Silicon is not supported yet.

A native Mac app is in progress. This page covers the command line harness.

## What has been tested

| | Status |
|---|---|
| Install with the system Python (3.9) on macOS 26, Apple Silicon | Works |
| Screen capture and the motor round trip over an SSH tunnel | Works |
| Permission detection (`openskydive doctor`) | Works |
| Mouse and keyboard injection end to end | Implemented, **not yet verified on a real desktop session** |

Treat input on macOS as unproven until you have watched it work in
`--dry-run` and on the practice window.

## Setup

```bash
git clone https://github.com/approximatelabs/OpenSkydive.git
cd OpenSkydive
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

Forward the motor port from your GPU machine and leave this running:

```bash
ssh -N -L 19891:127.0.0.1:19891 you@gpu-machine
```

## Permissions

macOS requires two permissions for the app you launch `openskydive` from
(Terminal, iTerm, VS Code, ...). Both are under **System Settings > Privacy &
Security**:

| Permission | Why | What happens without it |
|---|---|---|
| **Screen & System Audio Recording** | Capture the screen | macOS silently returns only the wallpaper and menu bar, so the model sees an empty desktop |
| **Accessibility** | Move the pointer, click, type | Input is ignored |

Run the doctor from a normal terminal window on the Mac:

```bash
openskydive doctor
```

It asks macOS for both permissions, which adds your terminal app to the two
lists. Switch them on, then **quit and reopen the terminal app** (macOS only
applies them to newly started apps) and run the doctor again until every line
says `ok`. Open `openskydive-doctor.jpg` to confirm the frame shows your actual
windows.

`openskydive run` refuses to start while a permission is missing.

Permissions belong to the launching app, not to `openskydive`. Over SSH they
belong to the SSH service, which is why the harness should be started from a
terminal on the Mac itself.

## Running

```bash
openskydive run "Open the Apple menu" --dry-run
openskydive run "Open the Apple menu"
```

Move the mouse or press Ctrl+C to stop.

## Caveats

- **The model was trained on Linux at 16:9.** Mac displays are usually 16:10 or
  taller, so the frame is stretched to 1280x720 and pointer precision drops.
  An external 1920x1080 display as the main display is the closest match.
- **No Command key.** The model's key vocabulary has none, and it learned
  shortcuts as Ctrl+key. The harness sends its Ctrl as Command (so its "Ctrl S"
  saves). Pass `--no-ctrl-as-cmd` to send a real Control instead.
- **Only the main display** is captured and controlled.
- **US keyboard layout** key codes are assumed.
- **macOS itself is unfamiliar to the model.** Expect it to be less reliable
  with the Dock, the menu bar and macOS dialogs than with Linux desktops.
