# OpenSkydive 3-lane Affordance runtime (advanced)

This directory holds the multi-model orchestration runtime used for the `v0.1-pre-alpha`
three-model demos: a voice lane, an asynchronous planner lane and the fast motor lane, arbitrated
by one root coordinator. It is written as TSX apps for
[Affordance](https://github.com/approximatelabs/affordance), a runtime that runs apps as agents
against model servers and machines.

**This is the advanced path.** It needs four moving parts (an `affordance` build, a motor server, a
planner model server and a desktop agent). If you just want to try the model, start with the
standalone `openskydive` CLI described in the [repository README](../README.md).

> Research preview. The motor model requires supervised operation. Run this against a VM or a
> disposable desktop, not a machine holding anything you care about.

## Quick start

Once the prerequisites below are in place, the whole thing is two commands on the desktop you want
controlled (an X11 session):

```bash
export AFFORDANCE_HOME=/path/to/affordance        # built checkout, see Prerequisites
./start.sh                                        # motor + planner + voice lanes, desktop agent
```

`start.sh` checks that the motor and planner servers answer, starts the desktop agent and the
runtime, and leaves the agent **holding still** until you give it a goal. In a second terminal:

```bash
python3 talk.py                  # type goals; "stop" or an empty line freezes it
python3 talk.py --mic            # push-to-talk (pip install sounddevice numpy)
python3 talk.py --wav cmd.wav    # send a recorded command
```

```text
> click the save button
  understood as goal, mode ACT
> status
[finished, holding still] goal: click the save button
> stop
  understood as kill, mode QUIET_HOLD
```

Speech is transcribed locally by the runtime (faster-whisper `tiny.en` on CPU; install it where
`VOICE_PYTHON` points). Saying "stop" freezes the motor the same way typing it does. Press Ctrl+C
in the `start.sh` terminal to shut everything down and release any held keys or buttons.

What to expect: for a simple goal ("click the save button") the planner tells the motor what to
do, the motor does it, the planner confirms, and the runtime goes quiet (`DONE_QUIET`), typically
about three seconds after you finish speaking. A spoken or typed "stop" freezes the motor in about
0.2 s. Multi-step goals run in order but are rougher: expect an occasional repeated click and the
motor carrying on a little past the end before the planner calls it done.

## What is here

| File | Role |
|---|---|
| `affordance.yaml` | The deployment: model bindings, machines, the root instance and its props. |
| `affordance.sash.yaml` | Overlay that routes the motor lane through the OpenSkydive SASH motor server (`/v1/chat/completions`). This is the path used for the released weights. |
| `affordance.openai.yaml` | Optional Chat Completions planner overlay for the slow brain (see step 4). |
| `openskydive.tsx` | **Root coordinator** (no model). Owns the objective, mode (`ACT` / `QUIET_HOLD` / `DONE_QUIET`), pause state, the control generation counter and the motor lease; applies intents in sequence order; fences planner directives that predate a stop or goal change; serves the HTTP control surface. |
| `voice.tsx`, `voice_bridge.py`, `voice_intent_stream.py` | **Lane 1, voice / intent.** Classifies text or transcribed speech as `kill`, `quiet`, `resume`, `tutor`, `coach`, `reflex` or `goal`. Stop and prohibition phrases are dispatched to the root with immediate priority. `voice_bridge.py` is a persistent command machine; local speech-to-text is optional. |
| `slow_brain.tsx` | **Lane 2, slow brain.** An asynchronous planner that wakes on keyframes, stalls, tutor questions and goal changes, looks at the screenshot, and hands the motor a directive (optionally with a target point, drag target, path, stop condition or `complete`). |
| `motor.tsx`, `motor.tss` | **Lane 3, fast motor.** The closed loop: fetch a frame from the desktop agent, call the motor model, validate the 6-slice action strictly, post it to the desktop agent. |
| `desktop_agent/in_vm_stream_agent.py` | The process that runs on the desktop being controlled (X11): screen capture with the cursor composited in, input injection, pause / release. |
| `start.sh` | One-command launcher: preflight checks, desktop agent, runtime, idle until told. |
| `talk.py` | Client for typing or speaking goals and stopping (standard library only; `--mic` needs `sounddevice`). |
| `smoke_test.py` | GPU-free end-to-end test: the real `affordance` binary against mock desktop, motor and planner servers. |
| `verify_3model_stack.py` | A second verifier that additionally needs a live planner endpoint. |

## Prerequisites

### 1. Build Affordance

```bash
git clone https://github.com/approximatelabs/affordance.git
cd affordance
cargo build --release          # Rust 1.89 or newer
export AFFORDANCE_HOME="$PWD"
export PATH="$AFFORDANCE_HOME/target/release:$PATH"
```

`AFFORDANCE_HOME` is required: `affordance.yaml` reads the TSX library from
`$AFFORDANCE_HOME/views` and tokenizers from `$AFFORDANCE_HOME/ref/tokenizers`. If it is unset,
`affordance` stops with an error naming the variable.

Version: this runtime needs priority and coalesced events, buffered durability, binary HTTP,
persistent command machines and the `deepseek-ai/DeepSeek-V4.1-Flash-1214` template, which landed in
Affordance pull requests #33 to #35 (commit `4eb24b3`); older commits lack them. The smoke test
below was run against `main` at commit `03cfac6`, so use that commit or newer.

### 2. Add tokenizer files

Both backends need the motor tokenizer. The Chat Completions planner reuses it for local layout
and sends messages to the server for tokenization. Only the default planner and the original
`smoke_test.py` suite also need the DeepSeek tokenizer.

```bash
cd "$AFFORDANCE_HOME"

# Motor tokenizer from the model weights, required for both backends.
mkdir -p ref/tokenizers
cp /path/to/OpenSkydive-9B-preview/tokenizer.json \
   ref/tokenizers/LumineResearch__Lumine2.json

# Default DeepSeek planner only. The release file is the same tokenizer under a shorter name.
./tools/fetch-test-tokenizers.sh
cp ref/tokenizers/deepseek-ai__DeepSeek-V4.1-Flash.json \
   ref/tokenizers/deepseek-ai__DeepSeek-V4.1-Flash-1214.json
```

To keep tokenizers somewhere else, override the paths with `--set` or an `affordance.local.yaml`
beside `affordance.yaml` (keys `app.tokenizer`, `model.tokenizer`, `models.lumine2.tokenizer`,
`models.deepseek_v41.tokenizer`).

### 3. A motor endpoint

Serve the OpenSkydive weights with the SASH motor server as described in the
[repository README](../README.md), then use the `affordance.sash.yaml` overlay and point `SASH_URL`
at it (default `http://127.0.0.1:19891`).

`affordance.yaml` on its own binds the motor as `kind: sglang` (token-level `/generate` at
`LUMINE2_URL`). Use that only if you have an SGLang server that serves this model; the released
demos used the SASH overlay.

### 4. A planner endpoint

By default, `./start.sh` uses `deepseek-ai/DeepSeek-V4.1-Flash-1214` on SGLang
(token-level `/generate`) at `DEEPSEEK_URL` (default `http://127.0.0.1:30001`).

#### OpenAI-compatible vision planner

Use an Affordance build from `ff84b2c` or newer for streaming chat bindings. The endpoint must
accept JPEG data URLs and stream structured `handoff` tool calls over Chat Completions. It receives
screenshots, goals, coaching notes and motor history, so use a server you trust with that data.

After setting up the desktop agent below, run this from the OpenSkydive `affordance/` directory.
Use the model ID served by your endpoint and include its API prefix in the base URL. Affordance
appends `/chat/completions`.

```bash
export PLANNER_BACKEND=openai
export PLANNER_BASE_URL=http://127.0.0.1:8080/v1
export PLANNER_MODEL=my-vision-model
# Optional bearer authentication. The file contains a line like PLANNER_API_KEY=your-key.
# export PLANNER_API_KEY_FILE=/run/secrets/planner.env
./start.sh
```

For authenticated endpoints, use a file with one unquoted `PLANNER_API_KEY=value` line.
The launcher sends the bearer token to `/models` and stops on HTTP 401 or 403. Servers that
omit model listing (404 or 405) are checked for reachability only. Affordance reads the same
file for Chat Completions requests. `SASH_URL` still selects the motor server.

The overlay selects a separate `chat_planner` binding so credentials configured for
`deepseek_v41` stay with that server. It disables DeepSeek-specific thinking escalation.
It raises the planner reply budget to 4096 tokens (`PLANNER_MAX_TOKENS`) so reasoning-capable models have room to emit a `handoff` tool call.
The server enforces its context limit and the planner bounds history by `max_slow_turns`.
To return to SGLang, set `PLANNER_BACKEND=deepseek` and restart.

### 5. The desktop agent, on the machine being controlled

The agent needs an X11 session (`DISPLAY`) and Python with Pillow, python-xlib, PyAutoGUI and Flask:

```bash
sudo apt install python3-tk                      # PyAutoGUI needs Tk on Linux
pip install pillow flask pyautogui
pip install --force-reinstall python-xlib        # see the note below
export SKYDIVE_CONTROL_TOKEN="$(openssl rand -hex 16)"
DISPLAY=:0 python3 desktop_agent/in_vm_stream_agent.py --host 127.0.0.1 --port 8000
```

The second `pip` line matters. PyAutoGUI depends on an obsolete package (`python3-xlib`) that
installs over python-xlib and makes screen capture about 30 times slower, which starves the motor
loop. Reinstalling python-xlib afterwards restores the fast one; the agent refuses to start if it
finds the old one.

It serves `GET /health`, `GET /frame.jpg` (1280x720 JPEG with the cursor drawn in), `GET /mjpeg`,
`POST /act`, `POST /pause`, `POST /resume` and `POST /release_held`. When `SKYDIVE_CONTROL_TOKEN`
is set the agent requires it on the control and frame routes, and the runtime forwards the same
variable as the `X-Skydive-Token` header, so export the same value where you launch `affordance`.

The agent injects mouse and keyboard input for whoever can reach it, so it binds `127.0.0.1` by
default. If the runtime is on another machine (for example the agent runs inside a VM and the
runtime on the host), pass `--host` with that interface's address, set the token, and keep it on a
private network.

The cursor is drawn as a vector arrow. To composite a cursor image instead, put a 24x24 RGBA PNG
named `ubuntu_cursor_24.png` beside the agent, or set `SKYDIVE_CURSOR_SPRITE` to its path.

### 6. Optional: local speech-to-text

Text intents work with no extra packages. For spoken input, install one backend where the voice
bridge runs: `pip install faster-whisper numpy` (uses `tiny.en` on CPU), or a package that
provides the `moonshine_onnx` module. `OPENSKYDIVE_ASR_BACKEND` selects `auto` (default),
`faster_whisper` or `moonshine`. Set
`VOICE_PYTHON` to the interpreter that has the backend installed.

## Run

`./start.sh` (see Quick start) is the easy way. It is a thin wrapper around the command below,
plus health checks, the desktop agent, a fresh journal directory per launch, and an immediate
hold so nothing moves until you ask. `start.sh --help` is not needed: every setting is an
environment variable listed at the top of the script.

To launch the runtime by hand: it starts in `ACT` mode and begins working on its objective as soon
as it is up, so set the objective before launching. From this directory:

```bash
export AFFORDANCE_HOME=/path/to/affordance
export SKYDIVE_OBJECTIVE="Open the text editor and type hello"

SASH_URL=http://127.0.0.1:19891 \
DEEPSEEK_URL=http://127.0.0.1:30001 \
VM_AGENT_URL=http://127.0.0.1:8000 \
affordance serve . -f affordance.sash.yaml \
  --listen 127.0.0.1:8896 --control ./openskydive.sock
```

| Variable | Default | Meaning |
|---|---|---|
| `AFFORDANCE_HOME` | required | Affordance checkout (library and tokenizers). |
| `SASH_URL` | `http://127.0.0.1:19891` | SASH motor server (with `affordance.sash.yaml`). |
| `LUMINE2_URL` | `http://127.0.0.1:30002` | SGLang motor server (without the overlay). |
| `DEEPSEEK_URL` | `http://127.0.0.1:30001` | SGLang planner server. |
| `VM_AGENT_URL` | `http://127.0.0.1:8000` | Desktop agent. |
| `SKYDIVE_CONTROL_TOKEN` | empty | Desktop agent token, sent as `X-Skydive-Token`. |
| `SKYDIVE_OBJECTIVE` | a GIMP drawing task | Initial objective. |
| `VOICE_PYTHON` | `python3` | Interpreter for the voice bridge. |
| `VOICE_BRIDGE` | `voice_bridge.py` | Voice bridge script. |

Paths inside the yaml files are resolved relative to the yaml file, but the voice bridge is a
command, so `voice_bridge.py` is resolved relative to the directory you launch `affordance` from.
Launch from this directory, or set `VOICE_BRIDGE` to an absolute path.

The journal goes to `.affordance/` beside `affordance.yaml`. A second launch that finds an earlier
run there asks for `--fresh` (start over) or `--restore` (continue). The deployment stops itself
after an hour (`max_wall_s: 3600`).

## Control surface

With `affordance serve`, the root coordinator answers on the `--listen` address:

```bash
# State: mode, paused, objective, active directive, counters.
curl -s http://127.0.0.1:8896/status

# Latest frame the motor saw.
curl -s http://127.0.0.1:8896/frame.jpg -o frame.jpg

# Give a new goal. The text goes through the same classifier as voice input.
curl -s http://127.0.0.1:8896/intent -H 'content-type: application/json' \
  -d '{"text": "open the calculator"}'

# Stop. "stop", "wait", "don't click" and similar phrases are classified as kill / quiet.
curl -s http://127.0.0.1:8896/intent -H 'content-type: application/json' \
  -d '{"text": "stop"}'

# Stop without relying on the classifier.
curl -s http://127.0.0.1:8896/intent -H 'content-type: application/json' \
  -d '{"emergency": true, "forced_kind": "kill"}'

# Resume after a stop.
curl -s http://127.0.0.1:8896/intent -H 'content-type: application/json' \
  -d '{"text": "resume"}'
```

**Sequence numbers.** Intents from every control surface are ordered by `seq`. The first goal may
omit it, but after that a goal without a `seq` greater than the `last_intent_seq` reported by
`/status` is dropped (see `dropped_intents` in `/status`), on both `/intent` and `/audio`. Stops are
exempt: `kill` and `quiet` always apply. `talk.py` handles this for you; with `curl`, add
`"seq": <last_intent_seq + 1>`.

`POST /intent` also accepts `mode`, `forced_kind` (`kill`, `quiet`, `resume`, `tutor`, `coach`,
`reflex`, `goal`), `seq`, and the spatial hints `point`, `drag_to`, `path` and `until`.
`POST /audio` takes `{"wav_base64": "...", "seq": N}` and runs it through the voice bridge's
speech-to-text; the reply's `asr.pushed` is the transcript.

A stop is handled ahead of queued work: the runtime pauses the desktop agent, asks it to release
held keys and buttons, and moves to `QUIET_HOLD`, where it stays until it is told to resume or
given a new goal. Check `paused` and `mode` in `/status` to confirm.

The control socket (`--control`) speaks JSON lines. `{"type": "status"}` reports the run,
`{"type": "event", "target": "root", "name": "shutdown", "payload": {}}` stops the coordinator
cleanly, and `{"type": "close", "timeout_ms": 2000}` ends the run.

## Smoke test (no GPU)

`smoke_test.py` starts the real `affordance` binary against local mock servers for the desktop
agent, the motor and the planner, and checks the action contract, stop and pause behaviour,
intent ordering, directive fencing, context rollover and replay. It needs only the Python standard
library, the `affordance` binary and the two tokenizer files from step 2.

```bash
export AFFORDANCE_HOME=/path/to/affordance
python3 smoke_test.py
```

`AFFORDANCE_BIN` overrides the binary (default `$AFFORDANCE_HOME/target/release/affordance`), and
`LUMINE2_TOKENIZER` / `DEEPSEEK_TOKENIZER` override the tokenizer files the test loads. It prints a
JSON report and exits 0 when all 10 suites pass, which takes about two minutes.

For the Chat Completions path, run `python3 smoke_test_openai.py` with `AFFORDANCE_HOME` set
and the motor tokenizer installed. It launches `start.sh` against local mocks and checks the
screenshot, streamed tool call, desktop movement, tool history and final pause.

Two components carry their own self-tests, which use mocks and touch no display:

```bash
python3 desktop_agent/in_vm_stream_agent.py --self-test   # needs pillow and flask
python3 voice_intent_stream.py
```

`verify_3model_stack.py` runs the same stack against a live planner at `DEEPSEEK_URL`; it is not
part of the GPU-free check.

## Caveats

- **Supervise it.** The motor model clicks on targets that are not there and undershoots long
  drags; see the model card for measured limitations. Keep a stop within reach (`/intent` above)
  and prefer a VM.
- **It starts acting immediately** on `SKYDIVE_OBJECTIVE`. With no objective set it uses the
  built-in GIMP example.
- **X11 only.** The desktop agent captures and injects through X11. It does not support Wayland
  or macOS.
- **Frame size.** Frames are 1280x720. `motor.tss` pins the image token count (`tok-size: 920`)
  for the SGLang binding because Affordance has no media metrics for this model yet; change it if
  you serve another resolution.
- **Cadence.** `auto_tick_ms: 200` sets a ceiling of about 4 to 5 motor ticks per second before
  inference. Each tick also waits for capture, motor inference and a 132 ms synchronous action
  chunk, so the live loop is slower than the tick rate: the released demo recordings measured
  between about 0.4 and 1.7 motor decisions per second while acting (model card, section 7).
- **Do not bind SASH as `kind: chat`.** Affordance's chat binding dispatches only structured tool
  calls, and SASH returns the action as plain text. The overlay binds SASH as an HTTP machine and
  parses the action in `motor.tsx`.
- **Journals grow.** With `fsync: false` the run still writes full replayable journals and spills
  frames of 64 KiB or more to `.affordance/blobs/`. Clear or archive `.affordance/` between long
  sessions.
- **Restart the desktop agent with the runtime.** The agent remembers the last pause it was given.
  A runtime started against an agent left over from an earlier session comes up paused and stays
  that way until it gets a goal. `start.sh` always starts a fresh agent.
- **It leans on the planner to finish.** The motor decides what to press; the planner decides when
  the goal is met. If the planner server is slow or unreachable the motor keeps working from the
  goal alone and may repeat an action, so be careful with toggles and anything a second click
  undoes, and keep "stop" within reach.

## License

Apache-2.0, as for the rest of this repository.
