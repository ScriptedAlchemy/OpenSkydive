# The OpenSkydive motor protocol

This is the contract between a client (anything that captures a screen and
injects input) and the OpenSkydive-9B motor. The reference implementation is
[`openskydive/protocol.py`](../openskydive/protocol.py), which has no I/O and
can be reused directly. Follow these rules if you write a client for another
platform or serve the weights with a different engine; the model was trained
and evaluated under exactly these conditions and degrades when they change.

## 1. Frames

- Capture the display and resize it to **1280x720** (bilinear).
- **The pointer must be visible in the frame.** Most screen-capture APIs leave
  the OS cursor out, so draw one at the live pointer position after resizing.
  The reference draws a small dark arrow with a white outline, tip at the
  pointer position.
- Encode as JPEG (the reference uses quality 78).
- Send one frame per decision, taken *after* the previous action has finished
  and the screen has had a moment to settle (the reference waits about 45 ms).

## 2. Request

The motor server speaks an OpenAI-style chat completion:

```http
POST /v1/chat/completions
```

```json
{
  "messages": [
    {"role": "system", "content": "<system prompt with the objective filled in>"},
    {"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
      {"type": "text", "text": "Next step: Click Save | Target location: (25% from left, 8% from top)"}
    ]}
  ],
  "max_tokens": 384,
  "stream": false
}
```

- **System prompt:** [`openskydive/system_prompt.txt`](../openskydive/system_prompt.txt),
  used verbatim, with the final `<instruction>` line replaced by the user's
  objective. A unit test pins its SHA-256. Send it with every request.
- **User turn:** the current frame, optionally followed by one short text part
  carrying step guidance (see section 6). Leave the text part out if you have
  none.
- **`"action_only": true`** (optional) makes the server skip the model's
  adaptive thinking and decode an action directly; pair it with
  `"max_tokens": 64`.
- Sampling is configured on the server (`server/launch_motor.sh`); the client
  does not set a temperature.

### The server is stateful

The server keeps the episode in its KV cache: the system prompt, recent frames
and the actions it produced. Each request appends one turn; you do not resend
history. Consequences:

- One client per server. Two clients interleaving requests corrupt each other's
  episode.
- `POST /reset` clears the episode. Call it when a new task starts.
- `GET /health` reports status. In the default configuration it shows
  `"lora_adapter_path": null` and `"router_loaded": false`.

## 3. Reply: one action chunk

The reply is plain text in `choices[0].message.content`:

```text
<|action_start|>dx dy wheel<|action_sep|>S0<|action_sep|>S1<|action_sep|>S2<|action_sep|>S3<|action_sep|>S4<|action_sep|>S5<|action_end|>
```

optionally preceded by a short thought:

```text
<|thought_start|>The dialog is open; click Save.<|thought_end|><|action_start|>...<|action_end|>
```

A chunk covers the next 200 ms as six slices of about 33 ms.

| Field | Meaning |
|---|---|
| `dx dy` | Integer pointer displacement over the whole chunk, in **1280x720 frame pixels**. Positive x is right, positive y is down. |
| `wheel` | Integer scroll amount over the chunk. Positive scrolls up. |
| `S0..S5` | For each slice, the space-separated keys and buttons that are **held down during that slice**. An empty slice means nothing is held. |

Key names:

- Mouse buttons: `LB` `RB` `MB`
- Digits: `Zero` `One` ... `Nine`; letters: `A` ... `Z`; function keys: `F1` ... `F12`
- `Caps` `Esc` `Alt` `Ctrl` `Shift` `RAlt` `RCtrl` `RShift` `Space` `Tab` `Backspace` `Enter`
- `PrintScreen` `Insert` `Delete` `Home` `End` `PageUp` `PageDown` `Left` `Up` `Right` `Down`
- Symbols: `` ; = , - . / ` [ \ ] ' ``

There is no Command/Super/Windows key in the vocabulary.

How common inputs look:

| Input | Chunk |
|---|---|
| Move only | `40 -12 0` with six empty slices |
| Click | `LB` in one or two slices, the rest empty |
| Double click | `LB`, empty, `LB` |
| Drag | `LB` in every slice across several consecutive chunks, with non-zero `dx dy` |
| Shortcut | `Ctrl` across several slices with `S` in one of them |
| Typing | one letter per slice, e.g. `H`, `E`, `L`, empty, `L`, `O` |
| Hold still | `0 0 0` with six empty slices |

### Parse strictly

Reject the reply (and skip the step) unless it has exactly one action block,
exactly six slices, three integer header fields with `|dx|, |dy| <= 10000` and
`|wheel| <= 120`, and only known key names. Do not try to repair malformed
output. In the published evaluation more than 99.9% of replies parsed.

## 4. Executing a chunk

Scale the displacement from frame pixels to your screen:

```
dx_screen = round(dx * screen_width  / 1280)
dy_screen = round(dy * screen_height / 720)
```

Then play the six slices in order. In each slice: release what is no longer
held, move the pointer by that slice's share of the displacement, press what is
newly held, scroll that slice's share of `wheel`, and wait out the slice. The
reference plays slices at 22 ms each (132 ms per chunk).

How the displacement is shared out matters (`plan_chunk` in the reference):

| Situation | Rule |
|---|---|
| **Click** (a button is down for 1-2 slices) | Finish the *entire* move before the slice where the button goes down, then do not move. Otherwise the click lands short of the target. |
| **New drag** (a button is down for 3+ slices and the chunk moves) | Press the button *before* the first slice moves, then spread the move evenly, so the stroke starts where the pointer was. |
| **Drag continuing** from the previous chunk | Spread the move evenly. If the button is released mid-chunk, finish the move while it is still down. |
| **Move or keys only** | Spread the move evenly over all six slices. |

Other rules:

- **Held state carries across chunks.** If the last slice of one chunk and the
  first slice of the next both hold `LB`, the button stays down; do not release
  and re-press it. This is what makes multi-chunk drags work.
- **Repeated letters are separate keystrokes.** If a non-modifier key is held
  at the end of one chunk and appears at the start of the next for fewer than
  three slices, release and press it again (so `L`,`L` types "ll").
- **Press modifiers first and release them last** within a slice.
- **Release everything when you stop**, for any reason.
- Clamp the pointer to the screen.

## 5. When to stop

The motor does not return a structured "done". In practice it ends an episode
by emitting a thought that ends in `DONE` (or `FAIL`) with an idle chunk, and
then stays idle. The reference client stops on that, on a run of idle chunks,
on a time limit, and whenever a human moves the pointer.

## 6. Step guidance (optional)

A planner or the user can steer the motor with a short text part after the
frame. The format the motor saw during evaluation is:

```text
Next step: <short imperative> | Target location: (<x>% from left, <y>% from top) | Until: <condition>
```

`Target location` and `Until` are optional. `format_hint` in the reference
builds this string. The objective in the system prompt stays the same while
guidance changes from step to step.

## 7. Timing

On a current workstation GPU a motor call takes roughly 100-170 ms. With
capture, 132 ms of execution and settling, the reference client makes about
three decisions per second. Report motor latency and closed-loop decision rate
separately; they are different numbers.

## Conformance

[`spec/vectors/contract.json`](../spec/) holds several hundred motor replies
with the exact parse result and per-slice plan each must produce, plus vectors
for the prompt, the hint format and the "finished" rule. It is generated from
the Python reference in this repository, and both the Python harness and the
Mac app run it in their tests. If you write your own client, run it too.
