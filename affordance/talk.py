#!/usr/bin/env python3
"""Talk to a running OpenSkydive runtime: type goals, speak them, or say stop.

    python3 talk.py                       # interactive prompt
    python3 talk.py "open the calculator" # send one goal and exit
    python3 talk.py --mic                 # push-to-talk with your microphone
    python3 talk.py --wav command.wav     # send a recorded command

At the prompt, type what you want done. Special inputs:

    stop        freeze immediately (also: an empty line)
    resume      continue after a stop
    status      show what the runtime is doing
    quit        leave (the runtime keeps running)

Text and typed commands need only the Python standard library. --mic also needs
`pip install sounddevice numpy` and a working input device. Speech is
transcribed by the runtime's local speech-to-text, not by this script.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import urllib.error
import urllib.request
import wave

SAMPLE_RATE = 16000


class Runtime:
    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/")

    def _call(self, path: str, payload=None, timeout: float = 30.0):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.url + path, data=data, headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode() or "{}")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")
            try:
                return json.loads(body)
            except ValueError:
                return {"ok": False, "status": exc.code, "error": body[:200]}

    def status(self):
        return self._call("/status", timeout=5.0)

    def _next_seq(self) -> int:
        # The coordinator orders intents from every control surface by a
        # sequence number and drops goals that arrive without a newer one.
        return int(self.status().get("last_intent_seq") or 0) + 1

    def say(self, text: str):
        return self._call("/intent", {"text": text, "seq": self._next_seq()})

    def stop(self):
        # Needs no sequence number and does not depend on the intent classifier:
        # a stop always wins.
        return self._call("/intent", {"emergency": True, "forced_kind": "kill"})

    def audio(self, wav_bytes: bytes):
        return self._call(
            "/audio",
            {"wav_base64": base64.b64encode(wav_bytes).decode(), "seq": self._next_seq(), "source": "talk.py"},
            timeout=60.0,
        )


def describe(status: dict) -> str:
    mode = status.get("mode", "?")
    state = {"ACT": "working", "QUIET_HOLD": "holding still", "DONE_QUIET": "finished, holding still"}.get(mode, mode)
    line = f"[{state}] goal: {status.get('root_objective', '')!s:.80}"
    directive = str(status.get("active_directive") or "")
    if directive and directive != status.get("root_objective"):
        line += f"\n          now: {directive:.110}"
    return line


def show_reply(reply: dict) -> None:
    if reply.get("ok") is False or reply.get("error"):
        print(f"  ! {reply.get('error') or reply}")
        return
    asr = reply.get("asr") if isinstance(reply.get("asr"), dict) else {}
    heard = reply.get("text") or reply.get("transcript") or asr.get("pushed")
    kind = reply.get("kind")
    if asr and not heard:
        print("  (no speech recognized)")
        return
    bits = []
    if heard:
        bits.append(f'heard "{heard}"')
    if kind:
        bits.append(f"understood as {kind}")
    if reply.get("mode"):
        bits.append(f"mode {reply['mode']}")
    print("  " + (", ".join(bits) if bits else json.dumps(reply)[:200]))


def pcm_to_wav(samples: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples)
    return buf.getvalue()


def record_until_enter() -> bytes:
    try:
        import sounddevice as sd
    except Exception as exc:  # ImportError, or PortAudio missing
        raise SystemExit(f"--mic needs the sounddevice package and a microphone: pip install sounddevice numpy ({exc})")
    chunks = []
    with sd.RawInputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                           callback=lambda data, *_: chunks.append(bytes(data))):
        input("  recording... press Enter to send ")
    return b"".join(chunks)


def mic_loop(rt: Runtime) -> None:
    print('Push-to-talk. Press Enter to start speaking, Enter again to send. Type "q" + Enter to quit.')
    print('Say "stop" (or just press Ctrl+C) to freeze it.')
    while True:
        try:
            if input("> press Enter to talk ").strip().lower() in ("q", "quit", "exit"):
                return
            samples = record_until_enter()
        except KeyboardInterrupt:
            print("\n  stopping")
            show_reply(rt.stop())
            return
        if len(samples) < SAMPLE_RATE // 2:      # under a quarter second of audio
            print("  (too short, nothing sent)")
            continue
        show_reply(rt.audio(pcm_to_wav(samples)))


def text_loop(rt: Runtime) -> None:
    print('Type a goal and press Enter. "stop" (or an empty line) freezes it. "quit" leaves.')
    try:
        print(describe(rt.status()))
    except Exception as exc:
        raise SystemExit(f"cannot reach the runtime at {rt.url}: {exc}")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        low = line.lower()
        if low in ("quit", "exit", "q"):
            return
        if low in ("", "stop", "s"):
            show_reply(rt.stop())
        elif low == "status":
            print(describe(rt.status()))
        else:
            show_reply(rt.say(line))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("text", nargs="*", help="send this as one goal or command and exit")
    ap.add_argument("--url", default="http://127.0.0.1:8896", help="runtime control address (default %(default)s)")
    ap.add_argument("--mic", action="store_true", help="push-to-talk with the microphone")
    ap.add_argument("--wav", help="send a WAV recording (16-bit mono is safest)")
    ap.add_argument("--status", action="store_true", help="print the runtime's state and exit")
    args = ap.parse_args()
    rt = Runtime(args.url)
    try:
        if args.status:
            print(describe(rt.status()))
        elif args.wav:
            with open(args.wav, "rb") as fh:
                show_reply(rt.audio(fh.read()))
        elif args.text:
            words = " ".join(args.text)
            show_reply(rt.stop() if words.strip().lower() == "stop" else rt.say(words))
        elif args.mic:
            mic_loop(rt)
        else:
            text_loop(rt)
    except urllib.error.URLError as exc:
        print(f"cannot reach the runtime at {rt.url}: {exc.reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
