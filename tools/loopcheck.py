#!/usr/bin/env python3
"""Does a generation look like a repetition loop? Prints the reason, or nothing.

  python tools/loopcheck.py answer.txt      # exit 1 when it loops
  python tools/loopcheck.py                 # runs the self-check
"""
import sys


def degenerate(s):
    s = s.strip()
    if len(s) >= 200:
        tail = s[-600:]
        for p in range(1, 81):
            if len(tail) < 3 * p + 20:
                break
            if all(tail[i] == tail[i + p] for i in range(len(tail) - p)):
                return f"loop: the tail repeats every {p} chars ({tail[-p:][:20]!r})"
    w = s.split()
    if len(w) >= 200:
        runs = {" ".join(w[i:i + 4]) for i in range(len(w) - 3)}
        r = len(runs) / (len(w) - 3)
        if r < 0.2:
            return f"loop: only {r * 100:.0f}% of 4-word runs are distinct"
    return ""


if __name__ == "__main__":
    if len(sys.argv) > 1:
        why = degenerate(open(sys.argv[1], encoding="utf-8").read())
        print(why)
        sys.exit(1 if why else 0)
    assert degenerate("2026!" * 200).startswith("loop")
    assert degenerate("the cat sat on the mat. " * 60).startswith("loop")
    assert degenerate(" ".join(f"word{i}" for i in range(400))) == ""
    print("ok")
