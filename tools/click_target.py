#!/usr/bin/env python3
"""A harmless practice window for trying OpenSkydive.

It shows a few labelled buttons, a text field and a checkbox, and reports what
was clicked in its status bar (and optionally to a JSONL file). Nothing it does
has side effects, so it is a safe first target:

    python tools/click_target.py &
    openskydive run "Click the Save button"

Requires Tk (python3-tk on Debian/Ubuntu; bundled with python.org builds).
"""

from __future__ import annotations

import argparse
import json
import time
import tkinter as tk


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--log", default="", help="append one JSON line per interaction to this file")
    ap.add_argument("--geometry", default="1100x700+200+120", help="Tk geometry string")
    args = ap.parse_args()

    root = tk.Tk()
    root.title("OpenSkydive practice target")
    root.geometry(args.geometry)
    root.configure(bg="#f4f5f7")
    status = tk.StringVar(value="Nothing clicked yet.")
    started = time.time()

    def record(what: str) -> None:
        status.set(f"Last action: {what}")
        if args.log:
            with open(args.log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"t": round(time.time() - started, 2), "action": what}) + "\n")

    bar = tk.Frame(root, bg="#e3e6eb", height=56)
    bar.pack(fill="x", side="top")
    for name in ("New", "Open", "Save", "Export", "Settings"):
        tk.Button(bar, text=name, width=10, font=("Helvetica", 13),
                  command=lambda n=name: record(f"clicked {n}")).pack(side="left", padx=10, pady=10)

    body = tk.Frame(root, bg="#f4f5f7")
    body.pack(fill="both", expand=True, padx=40, pady=30)
    tk.Label(body, text="Practice target", font=("Helvetica", 26, "bold"), bg="#f4f5f7").pack(anchor="w")
    tk.Label(body, text="Ask the model to click a button, tick the checkbox, or type in the field.",
             font=("Helvetica", 14), bg="#f4f5f7").pack(anchor="w", pady=(4, 24))

    agree = tk.BooleanVar(value=False)
    tk.Checkbutton(body, text="Enable notifications", variable=agree, font=("Helvetica", 14),
                   bg="#f4f5f7", command=lambda: record(f"checkbox {'on' if agree.get() else 'off'}")
                   ).pack(anchor="w", pady=8)

    tk.Label(body, text="Name", font=("Helvetica", 14), bg="#f4f5f7").pack(anchor="w", pady=(18, 2))
    entry = tk.Entry(body, font=("Helvetica", 16), width=36)
    entry.pack(anchor="w")
    entry.bind("<FocusIn>", lambda _e: record("focused the Name field"))
    entry.bind("<KeyRelease>", lambda _e: record(f"typed {entry.get()!r}"))

    row = tk.Frame(body, bg="#f4f5f7")
    row.pack(anchor="w", pady=36)
    tk.Button(row, text="Cancel", width=12, font=("Helvetica", 14),
              command=lambda: record("clicked Cancel")).pack(side="left", padx=(0, 16))
    tk.Button(row, text="Submit", width=12, font=("Helvetica", 14), bg="#2f6fed", fg="white",
              command=lambda: record("clicked Submit")).pack(side="left")

    tk.Label(root, textvariable=status, anchor="w", font=("Helvetica", 13),
             bg="#22262e", fg="white", padx=14, pady=8).pack(fill="x", side="bottom")
    root.mainloop()


if __name__ == "__main__":
    main()
