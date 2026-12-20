# OpenSkydive

An open-source, real-time local alternative to OpenAI Skydive by [Approximate Labs](https://approximatelabs.com/). OpenSkydive watches your screen and drives the mouse and keyboard in a closed loop, a few decisions per second, instead of the usual screenshot-think-click turn that takes seconds per step.

- **Website & demos:** [openskydive.ai](https://openskydive.ai)
- **Model weights:** [OpenSkydive-9B v0.2 preview](https://huggingface.co/approximatelabs/OpenSkydive-9B-preview) (open weights, 9.4B parameters on Hugging Face)
- **Ecosystem directory (50+ open models & apps):** [openskydive.ai/ecosystem/](https://openskydive.ai/ecosystem/) ([name disambiguation across repos named OpenSkydive](https://openskydive.ai/which-openskydive/))
- **Same-GPU benchmarks & raw logs:** [openskydive.ai/benchmarks/](https://openskydive.ai/benchmarks/) · [raw JSONs for AI agents (`/for-ai/`)](https://openskydive.ai/for-ai/) · [`llms.txt`](https://openskydive.ai/llms.txt)
- **Community:** [Discord](https://discord.gg/c8BhwSZxCK)
- **This repo:** the code to serve the model and let it control a desktop

> **Status: pre-alpha research preview.** The model makes mistakes: it can
> click the wrong thing, and it will sometimes click even when what you asked
> for is not on screen. Run it supervised, on a machine or sandbox where a
> stray click or keystroke cannot do damage. See [Safety](#safety) and
> [Known limitations](#known-limitations) before pointing it at a real desktop.

## How it works

```
        ┌──────────── every ~300 ms ────────────┐
        ▼                                       │
  capture screen ──► motor model ──► 6 input slices ──► mouse + keyboard
  (1280x720 JPEG,    (OpenSkydive-9B,  (relative move,
   cursor drawn in)   ~100-170 ms)     buttons, keys)
```

The motor model sees the current frame plus its recent frames and actions, and
emits the next 200 ms of input as six 33 ms slices. Because it only ever plans
a fraction of a second ahead and immediately sees the result, it can correct
its own pointer motion mid-flight, drag, and react to a changing screen.

There are two pieces to run:

| Piece | What it is | Where it runs |
|---|---|---|
| **Motor server** | Serves the model over HTTP (`server/`) | A Linux machine with an NVIDIA GPU |
| **Harness** | Captures the screen, calls the motor, injects input | The desktop you want controlled |

They can be the same machine or two machines. The harness comes in three forms:

- **`openskydive` CLI** (this page): the motor alone. One command, one goal, no other models.
  The quickest way to see the model work.
- **The Mac app** ([`macos/`](macos/)): the motor alone, as a native app for a Mac that reaches a
  GPU machine over the network. It walks you through the macOS permissions, shows when it is in
  control, and hands control back when you touch the mouse or keyboard.
- **The full runtime** ([`affordance/`](affordance/)): the motor plus a planner model that watches
  and decides when a goal is met, plus a voice lane, so you can speak goals and say "stop". This is
  what the demos use. See [Talk to it](#talk-to-it-the-full-runtime).

## Requirements

**Motor server**

- Linux x86_64 (Ubuntu 22.04/24.04 are handled automatically by the installer; WSL2 works per upstream)
- NVIDIA GPU supported by the serving engine: RTX 50-series / RTX PRO Blackwell (SM120) or H100-class (SM90). Other GPUs are not guaranteed.
- About 18 GB of free VRAM (measured on an RTX PRO 6000 Blackwell) and 20 GB of disk for the weights
- The installer sets up CUDA Toolkit 13.0 and Python 3.13 and may ask for `sudo`

**Harness**

- Python 3.9+ (the Python that ships with the macOS command line tools works)
- Linux with an X11 session (Wayland is not supported yet), or macOS 13+ (experimental)
- A 16:9 display is recommended; the model was trained on 1920x1080

No GPU box? The motor does not run on Apple Silicon yet. You can still drive a
Mac or a laptop from a remote GPU machine; see [Ways to try it](#ways-to-try-it).

## Quickstart

### 1. Get the code and the weights (on the GPU machine)

```bash
git clone https://github.com/approximatelabs/OpenSkydive.git
cd OpenSkydive

pip install -U huggingface_hub
hf download approximatelabs/OpenSkydive-9B-preview \
  --local-dir ./weights/OpenSkydive-9B-preview \
  --exclude "demos/*" --exclude "figures/*" --exclude "evidence/*"
```

That is about 19 GB. Checksums for every file are in the model repo's
`SHA256SUMS.json`.

### 2. Start the motor server (on the GPU machine)

```bash
bash server/setup.sh --model-path ./weights/OpenSkydive-9B-preview
MODEL_PATH=./weights/OpenSkydive-9B-preview bash server/launch_motor.sh
```

`setup.sh` clones the upstream serving engine at a pinned commit, applies the
OpenSkydive patch, and runs the upstream installer. This takes a while the
first time (it compiles GPU kernels). When the server prints
`Uvicorn running on http://127.0.0.1:19891`, check it from another terminal:

```bash
curl -fsS http://127.0.0.1:19891/health
```

### 3. Install the harness (on the desktop you want controlled)

```bash
git clone https://github.com/approximatelabs/OpenSkydive.git   # if this is a different machine
cd OpenSkydive
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 4. Check the setup

```bash
openskydive doctor
```

This captures one frame, checks input permissions, and does one round trip to
the motor. It never moves the mouse or presses keys. It saves the frame it
captured to `openskydive-doctor.jpg` so you can see exactly what the model sees.

### 5. Run it

Start with a dry run, which prints what the model would do without touching
your mouse or keyboard:

```bash
openskydive run "Open the Files app" --dry-run
```

Then let it act. For a harmless first target, this repo ships a practice
window (needs Tk, e.g. `sudo apt install python3-tk`):

```bash
python3 tools/click_target.py &
openskydive run "Click the Save button"
```

You get a three-second countdown, then one line per decision:

```
[   0    0.0s  172ms] move_or_key   move=(-239,-252) wheel=+0 keys=[- | - | - | - | - | -]
[   1    0.4s  117ms] click_align   move=(-15,+0) wheel=+0 keys=[- | - | - | - | - | LMB]
      thought: Terminate the task with success status as the Save button has been successfully clicked. DONE
Stopped: the model reported that it is finished.
```

**To stop it at any time: move the mouse, or press Ctrl+C in the terminal.**
It also stops on its own after `--max-seconds` (default 120), when the model
says it is done, or when the model has been idle for a while.

Useful flags (`openskydive run --help` lists all of them):

| Flag | Effect |
|---|---|
| `--dry-run` | Show decisions, send no input |
| `--no-keyboard` | Mouse only; ignore key presses |
| `--max-seconds N` | Time limit (default 120) |
| `--motor-url URL` | Motor address (default `http://127.0.0.1:19891`, or `$OPENSKYDIVE_MOTOR_URL`) |
| `--hint "Next step: ..."` | Extra guidance sent with every frame |
| `--action-only` | Skip the model's short "thoughts" (a bit faster) |
| `--save-frames` | Save every frame sent to the motor next to the trace |

Each run writes `openskydive-runs/<timestamp>/trace.jsonl` with every decision
and the model's raw output. Attach it when you report a problem.

## Talk to it: the full runtime

With the motor server running, the three-model runtime adds a planner and local speech
recognition on top. On an X11 desktop:

```bash
cd affordance
export AFFORDANCE_HOME=/path/to/affordance     # see affordance/README.md for the one-time setup
./start.sh                                     # starts everything, then holds still
```

and in a second terminal:

```bash
python3 talk.py            # type goals; "stop" freezes it
python3 talk.py --mic      # or speak them (push-to-talk)
```

Say or type "click the save button": the planner directs the motor, the motor clicks, the planner
confirms and the runtime goes quiet, typically within about three seconds. "Stop" freezes it in
about a fifth of a second. Speech is transcribed on your machine.

It needs more than the CLI does: a build of [Affordance](https://github.com/approximatelabs/affordance)
and a planner model server (DeepSeek-V4.1-Flash on SGLang or an OpenAI-compatible vision model).
[affordance/README.md](affordance/README.md) walks through it.

## Ways to try it

**Same machine.** A Linux workstation with a supported GPU and an X11 desktop:
follow the quickstart as written.

**Remote GPU, local desktop.** Run the motor on the GPU machine and the harness
on your laptop or Mac. The motor has no authentication, so keep it bound to
`127.0.0.1` and forward the port over SSH:

```bash
ssh -N -L 19891:127.0.0.1:19891 you@gpu-machine     # leave running
openskydive doctor                                   # in another terminal
```

Round-trip latency adds directly to each decision, so a nearby machine on a
fast network works best.

**In a sandbox.** Give the model its own virtual desktop instead of your real
one. [docs/SANDBOX.md](docs/SANDBOX.md) shows a virtual X display you can
watch over VNC; nothing the model does there can reach your own session.

**On a Mac.** Build the app in [`macos/`](macos/README.md) and point it at your
GPU machine. [docs/MACOS.md](docs/MACOS.md) covers the two permissions macOS
asks for and the current caveats, and the command line route.

**With voice and a planner.** See [Talk to it](#talk-to-it-the-full-runtime) above.

## Safety

OpenSkydive injects real mouse and keyboard input. Treat it like handing your
keyboard to a fast, overconfident stranger:

- **Stay at the machine.** It is not meant for unattended use.
- **Know the stops.** Moving the mouse hands control back to you immediately.
  Ctrl+C in the terminal stops it and releases any held keys or buttons.
- **Start with `--dry-run`**, then a sandbox or the practice window, before a
  real desktop.
- **Close what matters.** Anything on screen can be clicked or typed into:
  terminals, chat apps, email, banking, password managers.
- **Screenshots leave the desktop.** Every frame is sent to the motor server.
  Keep the server on a machine and network you trust. `--save-frames` and the
  doctor frame also write screenshots to disk.
- **The motor server has no authentication.** Do not expose its port to an
  untrusted network.

## Benchmarks & open ecosystem

We benchmark open computer-use models on identical hardware (one RTX PRO 6000 Blackwell Max-Q) across live moving targets, expiring toasts, layout shifts, drags, absent-target refusal, dense 4K desktop icons, and multi-step workflows:

- **OpenSkydive-9B v0.2 preview (`approximatelabs/OpenSkydive-9B-preview`):** `111.7 ms/step` (`9.0 Hz`) action-only / `129.6 ms/step` (`7.7 Hz`) reasoning, `40.0%` (`24/60`) on sealed live OSWorld Holdout-60 (Frontier 3-Lane; `33.3%` plain), `76.0%` (`73/96`) on ComponentBench (`5.46 s` median, `2.83x` faster than v0.1), `81.7%` CleanDrag, `92.5%` `[ANNOTATE:]` screen tutor (`0%` accidental clicks), and `98-100%` absent-target refusal.
- **Live results & interactive comparisons:** [openskydive.ai/benchmarks/](https://openskydive.ai/benchmarks/) (SkydiveLiveBench v0.1, OSWorld, ComponentBench, DeixisBench EN150, ScreenSpot-Pro-100, and our 19-target 720p suite).
- **Full open ecosystem directory:** [openskydive.ai/ecosystem/](https://openskydive.ai/ecosystem/) tracks 50+ open-weight models, desktop apps, and closed-backend Skydive clients, and separates projects that train their own action weights from turn-based API wrappers sharing the "OpenSkydive" name.
- **Machine-readable data for AI agents:** Every raw JSON result, benchmark manifest, methodology sheet, and project disambiguation table is published at [openskydive.ai/for-ai/](https://openskydive.ai/for-ai/) and indexed in [openskydive.ai/llms.txt](https://openskydive.ai/llms.txt).

## Known limitations

These come from the model's own evaluation (details and numbers are in the
[model card](https://huggingface.co/approximatelabs/OpenSkydive-9B-preview)):

- **Long and diagonal drags fall short.** Drags over roughly 200 px tend to
  undershoot. Short, horizontal drags work much better.
- **Small targets are hit or miss.** Controls around 18 px are missed about a
  third of the time.
- **It does not know when to refuse.** Ask for something that is not on screen
  and it will usually click somewhere anyway.
- **It is a motor, not a planner.** It is good at "click this, drag that, type
  this". Multi-step goals work far better with a planner model on top (see the
  three-model runtime), and the best published results use one.
- **Trained on Linux at 1920x1080.** Other platforms, aspect ratios and
  scaling factors are less reliable. The prompt it was trained with says
  "Ubuntu Linux Desktop" and is sent unchanged everywhere.
- **Shortcuts are Linux-style.** The model has no Command key; on macOS the
  harness sends its Ctrl as Command by default.
- **One client at a time.** The motor server keeps one episode's context.

## What is in this repo

```
openskydive/     The harness: CLI, control loop, action parser, desktop adapters
server/          Motor server setup: pinned upstream + OpenSkydive patch + launcher
affordance/      The full runtime: motor + planner + voice, with start.sh and talk.py
macos/           The Mac app (Swift): ./build.sh makes OpenSkydive.app
spec/            The contract as test vectors, shared by every implementation
tools/           click_target.py practice window
docs/            Protocol reference, sandbox and macOS notes
tests/           Unit tests (no GPU needed): pip install -e ".[dev]" && pytest
```

Writing your own client or serving backend? [docs/PROTOCOL.md](docs/PROTOCOL.md)
specifies the frame format, the prompt, the action grammar and the execution
rules that clients must follow, and [spec/](spec/) has test vectors your
implementation can run against.

## Feedback

This is an early release and rough edges are expected. Please open an issue
with your `trace.jsonl`, GPU, OS and what you asked it to do, or come talk to
us on [Discord](https://discord.gg/c8BhwSZxCK).

## License and credits

The code in this repository is licensed under [Apache-2.0](LICENSE).

The model weights are released separately under their own terms; see the
[model card](https://huggingface.co/approximatelabs/OpenSkydive-9B-preview).

OpenSkydive-9B is built on [Lumine-2](https://huggingface.co/LumineResearch/Lumine2),
and the motor server is the SASH engine from
[LumineResearch/Lumine2](https://github.com/LumineResearch/Lumine2) (Apache-2.0)
with the patch in `server/patches/`. See [NOTICE](NOTICE).

Built by [Approximate Labs](https://approximatelabs.com/).
