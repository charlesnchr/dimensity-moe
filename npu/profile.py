"""What each operation of a network costs: compile it cut off after every few operations, and time all the pieces.

usage: python npu/profile.py PART,TOKENS [STEP]     PART as in layer.cpp, with the constants of compact.py

The time of a piece minus that of the one before is what the operations between them add. Operations overlap where the
compiler puts them on different cores, so a single difference can be small or even negative.
"""

import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import compact
import layer_trial as trial
import phone

NAMES = {0: "ADD", 2: "CONCATENATION", 4: "DEPTHWISE_CONV_2D", 9: "FULLY_CONNECTED", 11: "L2_NORMALIZATION", 14: "LOGISTIC", 18: "MUL"}
NAMES |= {19: "RELU", 22: "RESHAPE", 25: "SOFTMAX", 28: "TANH", 30: "DIV", 36: "SUB", 37: "TRANSPOSE", 38: "ABS", 48: "EXP"}
NAMES |= {83: "RSQRT", 85: "SLICE", 102: "BATCH_MATMUL"}


SDK = next(Path(".venv/lib").glob("python3*/site-packages/ai_edge_litert_sdk_mediatek"))
LIBRARIES = f"{(compact.HOST / 'libs').resolve()}:{(SDK / 'data/v9_0_3/host/lib').resolve()}"


def main(job, step=6):
    part, tokens = job.split(",")
    trial.switch(compact.FOLDER)
    compact.slots(part, int(tokens))
    options = f"{compact.SMALL} {compact.CORES}"

    def make(cut):
        try:
            return cut, compact.network(part, int(tokens), f"cut{cut}", options, CUT=str(cut))
        except RuntimeError as e:
            return cut, "too far" if "does not end" in str(e) else None

    whole = compact.network(part, int(tokens), "cut0", options)
    listed = subprocess.run(
        [compact.HOST / "layer", "ask", part, tokens, compact.FOLDER / trial.tagged(part, int(tokens)), "none"],
        check=False, capture_output=True, text=True, timeout=60,
        env={"LIST": "1", "COMPACT": "1", "LD_LIBRARY_PATH": LIBRARIES}, 
    ).stdout  # fmt: skip
    names = {}
    for n, code, rest in re.findall(r"^(\d+) (\d+)(.*)$", listed, re.MULTILINE):
        names[int(n)] = f"{NAMES.get(int(code), code)}{rest}"
    with ThreadPoolExecutor(4) as pool:
        found = [(c, f) for c, f in pool.map(make, range(step, 200, step)) if f and f.stat().st_size != whole.stat().st_size]
    program, here = Path("build/npu/push/race"), f"{phone.REMOTE}/race"
    phone.library()
    phone.wait_idle()
    phone.shell(f"mkdir -p {here}")
    phone.adb("push", str(program), str(whole), *(str(f) for _, f in found), here + "/", timeout=300)
    files = " ".join(f.name for _, f in found)
    _, text = phone.shell(f"cd {here} && chmod 700 race && awake=2 LD_LIBRARY_PATH=../lib timeout 80 ./race 5 20 {files} {whole.name}", 100)
    phone.shell(f"rm -r {here}")
    times = {m[0]: int(m[1]) for m in re.findall(r"^(\S+): median (\d+)", text, re.MULTILINE)}
    if not times:
        raise RuntimeError(text[-500:])
    before = last = 0
    for cut, f in found:
        for n in range(last + 1, cut + 1):
            print(f"      {n:3} {names.get(n, '')}")
        print(f"{cut:4} operations {times[f.name]:5} us  {times[f.name] - before:+5}")
        before, last = times[f.name], cut
    print(f" all            {times[whole.name]:5} us  {times[whole.name] - before:+5}")
    for _, f in [*found, (0, whole)]:
        f.unlink()


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))
