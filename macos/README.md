# OpenSkydive for Mac

A Mac app that lets the OpenSkydive model use your Mac: you type what you want
done, it watches the screen and moves the pointer and types, and it hands
control back the moment you touch the mouse or keyboard.

The model does not run on the Mac yet. The app connects to a motor server that
you run yourself on a Linux machine with an NVIDIA GPU. Screen frames go to
that address and nowhere else: there is no cloud service and no account.

**Status: pre-alpha.** You build it from source; there is no signed download
yet. It has been run on macOS 26 on Apple Silicon. Use it supervised, where a
wrong click is harmless.

## What you need

- A Mac with macOS 14 or later.
- The Swift toolchain: Xcode, or just the command line tools
  (`xcode-select --install`).
- A running OpenSkydive motor server. Steps 1 and 2 of the
  [quickstart](../README.md#quickstart) set one up on a GPU machine.

## Build and open

```bash
git clone https://github.com/approximatelabs/OpenSkydive.git
cd OpenSkydive/macos
./build.sh --open
```

This produces `build/OpenSkydive.app`. Drag it to Applications if you want to
keep it.

**Signing.** By default the app gets an ad-hoc signature. macOS ties the two
permissions below to the signature, so with an ad-hoc signature every rebuild
counts as a new app and you have to grant them again. If you have a signing
identity (`security find-identity -p codesigning`), pass it and the grants
survive rebuilds:

```bash
CODESIGN_IDENTITY="Apple Development: Your Name (TEAMID)" ./build.sh --open
```

## First run

The Run page shows what is still missing and has a button for each step.

**1. Connect a model.** Forward the motor server's port from your GPU machine
and leave this running in a terminal:

```bash
ssh -N -L 19891:127.0.0.1:19891 you@gpu-machine
```

The app's default model address, `http://127.0.0.1:19891`, then reaches it.
The Models page shows whether it answers. The server has no password of its
own, so reach it through SSH or a private network, not the open internet.

**2. Allow it to see the screen.** Click Allow, switch OpenSkydive on under
Screen & System Audio Recording, and let macOS quit and reopen the app. The
first time it captures, macOS also asks you to confirm that the app may record
the screen directly; choose Allow. macOS repeats that question from time to
time.

**3. Allow it to move the pointer and type.** Click Allow and switch
OpenSkydive on under Accessibility. This one applies at once.

**4. Give it a goal.** Type what you want done and press Return.

## What happens during a run

1. The app checks that the model answers, hides its window, and counts down
   three seconds.
2. An orange border goes around the screen and a pill at the bottom says
   OpenSkydive is in control, with what the model is thinking.
3. **Move the mouse or press any key and it stops at once.** The menu bar
   item also has a Stop command.
4. The run also ends when the model says it is finished, when it goes idle, or
   at the time limit (two minutes unless you change it).

The model never sees the app's own window, border or pill; they are left out
of every frame.

**Watch only** runs the model without touching anything: it sees the screen
and decides, but no input is sent. It needs only the Screen Recording
permission and is a good first thing to try. Because nothing actually moves,
the model keeps trying the same step.

## What to expect

Checked on a real desktop session with the released weights:

- Single-step goals work: "Click the 7 button in the Calculator" took 4 steps
  and about 2 seconds; typing "hello world" into TextEdit took 3 steps.
- Keyboard shortcuts work: the model's Ctrl+A selected all text (sent as
  Command+A).
- A five-click sequence given as one goal (4, 5, +, 6, = in the Calculator)
  was carried out in order, but the model clicked the last key twice.

And what goes wrong:

- **It can say it is finished when it is not, or do a step twice.** The model
  sometimes double-clicks where one click was wanted. For anything longer than
  a few steps you want the planner in the [full runtime](../affordance/), which
  this app does not drive yet.
- **The model was trained on Linux at 16:9.** A Mac screen is stretched to fit
  the 1280x720 frame, and the Dock, the menu bar and macOS dialogs are new to
  it.
- **About two decisions per second** over an SSH tunnel, against about three
  when the model is on the same machine. Network round trip adds directly to
  every step.
- Only the main display is captured and controlled, and US key codes are
  assumed.

## Settings

| Setting | Default | |
|---|---|---|
| Hand control back when I touch the mouse or keyboard | On | Leave on. |
| Let the model use the keyboard | On | Off limits it to the pointer. |
| Stop after | 120 s | Time limit for one run. |
| Count down | 3 s | Before taking control. |
| Send Ctrl shortcuts as Command | On | The model learned Ctrl+S on Linux. |
| Actions only, no written thoughts | Off | Faster, but the model cannot say when it is finished. |
| Keep the frames sent to the model | Off | For bug reports. The frames show your screen. |
| Allow local control on this Mac | Off | See below. |

## Where things are kept

Everything is under `~/Library/Application Support/OpenSkydive/`:

- `settings.json`: your settings.
- `runs/<date-time>/trace.jsonl`: one line per decision for each run, in the
  same format as the command line harness. Attach it to a bug report.
- `runs/<date-time>/frame_*.jpg`: only if you turned frame keeping on.

## Control from scripts

Off by default. When you turn on **Allow local control on this Mac**, the app
listens on `127.0.0.1:8897` and accepts requests that carry the token in
`control.token` (same folder as the settings). Anything that can read that
file can start a run, which is why this is opt-in.

```bash
TOKEN=$(cat ~/Library/Application\ Support/OpenSkydive/control.token)
H="X-Skydive-Token: $TOKEN"

curl -s -H "$H" http://127.0.0.1:8897/status
curl -s -H "$H" -d '{"text": "Click the 7 button in the Calculator"}' http://127.0.0.1:8897/intent
curl -s -H "$H" -d '{"text": "Open the Apple menu", "dry_run": true}'  http://127.0.0.1:8897/intent
curl -s -H "$H" -d '{"emergency": true}' http://127.0.0.1:8897/intent        # stop
curl -s -H "$H" -o frame.jpg http://127.0.0.1:8897/frame.jpg                # what the model sees now
```

## How it is put together

```
Sources/
  SkydiveCore/   The contract and the loop. Prompt, action grammar, slice planning,
                 chunk execution, motor client, the run loop, settings. Foundation only.
  SkydiveMac/    This Mac as a desktop: screen capture, input, permissions,
                 takeover detection. No interface code.
  OpenSkydive/   The app: one model object (AppModel) and the views that read it.
  SelfTest/      Assertions that run without Xcode, a screen or a model.
  IconTool/      Draws the app icon from the brand mark at build time.
```

- **One place for each fact.** Settings live in one struct and one file.
  Permissions are read fresh from macOS, never remembered. What the interface
  shows about a run is a fold of that run's events, and the same events are
  what the trace file records.
- **A stop wins.** One object decides that a run is over; the first request is
  the one that counts, and it does not depend on the model or the network.
  Whatever ends a run, held keys and buttons are released.
- **The same contract as the Python harness.** `SkydiveCore` is checked against
  [`spec/vectors/contract.json`](../spec/), which is generated from the Python
  reference, so the two cannot drift apart unnoticed.

Run the checks:

```bash
swift run skydive-selftest
```

## Not there yet

- Running the model on the Mac itself. That needs an Apple Silicon build of
  the model, which has not been released.
- The full runtime with the planner and voice. Today the app drives the motor
  model alone.
- A signed, notarized download.
- More than one display, and keyboard layouts other than US.
