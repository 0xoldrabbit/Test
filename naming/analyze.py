#!/usr/bin/env python3
"""Rank TIPO similarity hits per candidate name and class.
A hit counts as a conflict when it is still valid and its Latin text is within
edit distance 1 of the candidate (distance 2 is reported as a caution)."""
import json
import re
import sys

CLASSES = ["009", "016", "018", "025", "028", "030", "035", "041"]


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def words(hit):
    text = (hit.get("latin") or "") + " " + (hit.get("name") or "")
    return {w for w in re.findall(r"[A-Z]{3,}", text.upper().replace("Ó", "O"))}


def main(path, verbose):
    data = json.load(open(path))
    print(f"{'name':8s} " + " ".join(f"{c[1:]:>4s}" for c in CLASSES) + "   verdict")
    for name, res in data.items():
        key = name.upper()
        per = {c: [] for c in CLASSES}
        for h in res["hits"]:
            if h.get("valid") != "Y":
                continue
            best = min((lev(key, w) for w in words(h)), default=99)
            if best <= 2:
                for c in (h.get("classes") or "").replace("、", ",").split(","):
                    c = c.strip()
                    if c in per:
                        per[c].append((best, h.get("latin") or h.get("name") or "", h.get("kind", "")))
        cells, bad, warn = [], 0, 0
        for c in CLASSES:
            d = min((x[0] for x in per[c]), default=None)
            cells.append({None: "  ok", 0: "SAME", 1: "  d1", 2: "  d2"}[d])
            bad += d is not None and d <= 1
            warn += d == 2
        print(f"{name:8s} " + " ".join(cells) + f"   {bad} conflict, {warn} caution")
        if verbose:
            for c in CLASSES:
                for d, text, kind in sorted(set(per[c]))[:6]:
                    print(f"           {c} d{d} {kind} {text[:50]}")


if __name__ == "__main__":
    main(sys.argv[1], "-v" in sys.argv)
