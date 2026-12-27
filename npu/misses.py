"""Count how often Qwen4 wants an expert that is not loaded, for a given number of loaded experts per layer.

usage: python npu/misses.py [--json FILE] ROUTES...

ROUTES are records from capture.py (.bin, with the .json beside them) or logs with `q4route` lines from
mali_routes.py. Each chat is replayed through banks of several sizes. Prompt passes fill the bank but only
reply passes are counted.

fixed    the experts used most in the other chats, never changed
recent   starts the same, then a missing expert replaces the one with the lowest decaying score
perfect  the same start, but evicts what is needed furthest in the future, so no policy can do better
"""

import argparse
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

LAYERS, EXPERTS = 40, 256
SIZES = (
    48,
    64,
    80,
    96,
    128,
    152,
    160,
    192,
    224,
)  # 80 fit in INT4, 152 in the format of huffman.py
DECAY = 0.97


def read_log(path):
    """One chat from `q4route LAYER ROWS MISSES ID:ROWS:TIER ...` lines."""
    passes, reply = [], False
    for line in Path(path).read_text().splitlines():
        if line.startswith("q4test_token "):
            reply = True
        if not line.startswith("q4route "):
            continue
        _, layer, rows, _, *groups = line.split()
        if int(layer) == 0:
            passes.append((reply, int(rows), []))
        passes[-1][2].append(sorted(int(g.split(":")[0]) for g in groups))
    return {Path(path).stem.removeprefix("trace_"): passes}


def read_bin(path):
    """Chats from capture.py. Turns of one conversation stay together."""
    raw, chats = Path(path).read_bytes(), defaultdict(list)
    for turn in json.loads(Path(path).with_suffix(".json").read_text()):
        at = turn["start"]
        while at < turn["end"]:
            _, layer, rows, flags = struct.unpack_from("<4i", raw, at)
            drafts, count = flags & 1, flags >> 8 or 6
            ids = np.frombuffer(raw, np.uint8, count * rows, at + 16)
            at += 16 + count * rows
            if layer == 0:
                chats[turn["chat"]].append((bool(drafts) or rows == 1, rows, []))
            chats[turn["chat"]][-1][2].append(np.unique(ids).tolist())
    return dict(chats)


def check(chats):
    for name, passes in chats.items():
        for _, rows, layers in passes:
            if len(layers) != LAYERS or any(
                not 6 <= len(s) <= 8 * rows or max(s) >= EXPERTS for s in layers
            ):
                raise ValueError(f"Broken record in {name}")


def usage(chats):
    counts = np.zeros((LAYERS, EXPERTS))
    for passes in chats:
        for _, _, layers in passes:
            for index, used in enumerate(layers):
                counts[index, used] += 1
    return counts


def replay(uses, start, size, policy):
    """Return misses for each pass of one layer. `uses` is a list of expert lists."""
    order = np.argsort(-start, kind="stable")
    loaded = np.zeros(EXPERTS, bool)
    loaded[order[:size]] = True
    if policy == "fixed":
        return [int((~loaded[u]).sum()) for u in uses]
    out = []
    if policy == "perfect":
        later = [[] for _ in range(EXPERTS)]
        for t in range(len(uses) - 1, -1, -1):
            for e in uses[t]:
                later[e].append(t)
        following = np.array([x[-1] if x else 1 << 30 for x in later])
    score = start / max(start.max(), 1) * 0.5
    for used in uses:
        missing = [e for e in used if not loaded[e]]
        out.append(len(missing))
        if policy == "perfect":
            for e in used:
                later[e].pop()
                following[e] = later[e][-1] if later[e] else 1 << 30
        else:
            score *= DECAY
            score[used] += 1
        # An expert in use this pass stays. If all slots are in use the rest pass through.
        for e in missing:
            rank = following if policy == "perfect" else -score
            free = loaded.copy()
            free[used] = False
            if not free.any():
                break
            victim = np.flatnonzero(free)[np.argmax(rank[free])]
            if rank[victim] <= rank[e] and policy == "perfect":
                continue
            loaded[victim], loaded[e] = False, True
    return out


def study(chats, sizes=SIZES, policies=("fixed", "recent", "perfect")):
    rows = []
    for name, passes in chats.items():
        start = usage(
            p for other, p in chats.items() if other.split("@")[0] != name.split("@")[0]
        )
        kept = [i for i, p in enumerate(passes) if p[0]]
        width = np.array([passes[i][1] for i in kept])
        for policy in policies:
            for size in sizes:
                misses = np.array(
                    [
                        replay([p[2][n] for p in passes], start[n], size, policy)
                        for n in range(LAYERS)
                    ]
                )[:, kept]
                rows.append((name, policy, size, width, misses))
    return rows


GROUPS = {"1": (1, 1), "2-4": (2, 4), "5+": (5, 99), "all": (1, 99)}


def summary(rows):
    """Pool all chats: misses per pass, layers with a miss per pass, and passes without any."""
    table = {}
    for policy in dict.fromkeys(r[1] for r in rows):
        for size in dict.fromkeys(r[2] for r in rows):
            part = [r for r in rows if r[1:3] == (policy, size)]
            width = np.concatenate([r[3] for r in part])
            misses = np.concatenate([r[4] for r in part], 1)
            for label, (low, high) in GROUPS.items():
                m = misses[:, (width >= low) & (width <= high)]
                if m.shape[1]:
                    table[f"{policy}/{size}/{label}"] = {
                        "passes": m.shape[1],
                        "per_layer": round(float(m.mean()), 4),
                        "per_pass": round(float(m.sum(0).mean()), 2),
                        "median_pass": float(np.median(m.sum(0))),
                        "p90_pass": float(np.percentile(m.sum(0), 90)),
                        "layers_hit": round(float((m > 0).sum(0).mean()), 2),
                        "clean_passes": round(float((m.sum(0) == 0).mean()), 4),
                    }
    return table


def widths(chats):
    """Distinct experts per layer for each number of rows in a reply pass."""
    seen = defaultdict(list)
    for passes in chats.values():
        for reply, rows, layers in passes:
            if reply:
                seen[rows].append([len(s) for s in layers])
    return {
        rows: {
            "passes": len(v),
            "experts": round(float(np.mean(v)), 2),
            "p90": float(np.percentile(v, 90)),
        }
        for rows, v in sorted(seen.items())
    }


def load(paths):
    chats = {}
    for path in map(Path, paths):
        # The same prompt may appear in two records. "@" keeps both out of each other's starting set.
        for name, passes in (read_bin if path.suffix == ".bin" else read_log)(
            path
        ).items():
            chats[name if name not in chats else f"{name}@{path.stem}"] = passes
    check(chats)
    return chats


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("routes", nargs="+")
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    chats = load(a.routes)
    print(
        f"{len(chats)} chats, {sum(p[0] for c in chats.values() for p in c)} reply passes"
    )
    wide = widths(chats)
    for rows, v in wide.items():
        print(
            f"  {rows} tokens: {v['passes']} passes, {v['experts']} distinct experts a layer, 90% below {v['p90']:.0f}"
        )
    table = summary(study(chats))
    print(
        "policy  loaded  tokens  passes  misses/layer  misses/pass  layers with a miss  passes with none"
    )
    for key, v in table.items():
        policy, size, label = key.split("/")
        print(
            f"{policy:8}{size:>5}{label:>8}{v['passes']:>8}{v['per_layer']:>12.3f}{v['per_pass']:>13.1f}"
            f"{v['layers_hit']:>17.1f}{v['clean_passes']:>17.1%}"
        )
    if a.json:
        a.json.write_text(
            json.dumps({"widths": wide, "misses": table}, indent=1) + "\n"
        )


if __name__ == "__main__":
    main()
