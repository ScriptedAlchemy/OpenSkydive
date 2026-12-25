# The contract, as test vectors

These vectors test the [9B motor protocol](../docs/PROTOCOL.md) used by the
Python harness. The [native Mac client](../macos/README.md) has separate tests
for DeepSeek vision tools.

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

Run `pytest tests/test_vectors.py` to check the Python implementation and detect stale vectors.

To change the contract, change the Python reference, regenerate, and bring the
other implementations back to green. A new implementation (another language,
another platform) starts by passing this file.

What is not covered here yet: the timing and ordering of a chunk's execution
(press and release order, held state across chunks), which each implementation
tests on its own.
