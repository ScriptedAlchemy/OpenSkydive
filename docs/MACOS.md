# OpenSkydive on macOS

On a Mac, OpenSkydive works as a **desktop client for a remote motor**: the Mac
captures its screen and injects input, and the model runs on a Linux GPU
machine that you reach over the network. Running the model itself on Apple
Silicon is not supported yet.

There are two ways to do it:

| | What it is | Status |
|---|---|---|
| **The Mac app** | A native app with permission setup, an on-screen "in control" border, and instant takeover. See [macos/README.md](../macos/README.md). | Verified on a real desktop session (macOS 26, Apple Silicon): clicks, typing, shortcuts, takeover, stop. Built from source; no signed download yet. |
| **The command line harness** | The same `openskydive` command as on Linux. This page. | Capture and the motor round trip verified. Input injection is implemented but **has not been verified on a real desktop session**. |

If you just want to try it on a Mac, use the app.

## Either way: reach the model

Forward the motor port from your GPU machine and leave this running:

```bash
ssh -N -L 19891:127.0.0.1:19891 you@gpu-machine
```

## Either way: two permissions

macOS requires two permissions for whatever captures the screen and injects
input. Both are under **System Settings > Privacy & Security**:

| Permission | Why | What happens without it |
|---|---|---|
| **Screen & System Audio Recording** | Capture the screen | macOS silently returns only the wallpaper and menu bar, so the model sees an empty desktop |
| **Accessibility** | Move the pointer, click, type | Input is ignored |

For the app, the permissions belong to OpenSkydive itself and the app walks you
through them. For the command line harness they belong to the app you launch
it from, as described below.

## The command line harness

```bash
git clone https://github.com/approximatelabs/OpenSkydive.git
cd OpenSkydive
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

Run the doctor from a normal terminal window on the Mac:

```bash
openskydive doctor
```

It asks macOS for both permissions, which adds your terminal app (Terminal,
iTerm, VS Code, ...) to the two lists. Switch them on, then **quit and reopen
the terminal app** (macOS only applies them to newly started apps) and run the
doctor again until every line says `ok`. Open `openskydive-doctor.jpg` to
confirm the frame shows your actual windows.

`openskydive run` refuses to start while a permission is missing.

Permissions belong to the launching app, not to `openskydive`. Over SSH they
belong to the SSH service, which is why the harness should be started from a
terminal on the Mac itself.

```bash
openskydive run "Open the Apple menu" --dry-run
openskydive run "Open the Apple menu"
```

Move the mouse or press Ctrl+C to stop. Treat input from the command line
harness on macOS as unproven until you have watched it work in `--dry-run` and
on the practice window.

## Caveats (both)

- **The model was trained on Linux at 16:9.** Mac displays are usually 16:10 or
  taller, so the frame is stretched to 1280x720 and pointer precision drops.
  An external 1920x1080 display as the main display is the closest match.
- **No Command key.** The model's key vocabulary has none, and it learned
  shortcuts as Ctrl+key. Its Ctrl is sent as Command (so its "Ctrl S" saves).
  The app has a setting for this; the command line flag is `--no-ctrl-as-cmd`.
- **Only the main display** is captured and controlled.
- **US keyboard layout** key codes are assumed.
- **macOS itself is unfamiliar to the model.** Expect it to be less reliable
  with the Dock, the menu bar and macOS dialogs than with Linux desktops.
