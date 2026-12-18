# The contract, as test vectors

The motor contract (prompt, action grammar, how a chunk is turned into input)
is described in [docs/PROTOCOL.md](../docs/PROTOCOL.md) and implemented more
than once: the Python harness and the Mac app each have their own copy, in
their own language. This folder is what keeps those copies the same.

`vectors/contract.json` is a list of inputs with the exact output the contract
requires:

| Section | What it pins down |
|---|---|
| `system_prompt_sha256`, `prompt` | The system prompt, and how an objective is inserted into it |
| `hint` | How step guidance is formatted |
| `done` | Which thoughts mean the model has finished |
| `parse` | For a motor reply: whether it is valid, and if so the move, wheel, keys per slice, thought, and the per-slice plan for several screen scales and button states |

The vectors are **generated from the Python reference**
(`openskydive/protocol.py`), never written by hand:

```bash
python spec/generate_vectors.py           # rewrite the file
python spec/generate_vectors.py --check   # fail if it is out of date
```

Each implementation runs them in its own tests:

- Python: `pytest tests/test_vectors.py` (also fails if the file is stale).
- Mac app: `cd macos && swift run skydive-selftest`.

To change the contract, change the Python reference, regenerate, and bring the
other implementations back to green. A new implementation (another language,
another platform) starts by passing this file.

What is not covered here yet: the timing and ordering of a chunk's execution
(press and release order, held state across chunks), which each implementation
tests on its own.
