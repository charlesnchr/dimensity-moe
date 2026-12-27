"""Run compiled networks on the OPPO, one short visit at a time.

Another session benchmarks on the same phone, so a visit waits until no model
server is running there and holds the device only for the length of one batch.
"""

import hashlib
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

ADB = os.environ.get("ADB", "adb")  # Or a script that picks the phone, if several devices are connected.
REMOTE = os.environ.get("REMOTE", "/data/local/tmp/qwen4-npu")
BUSY = 'pgrep -x quanta >/dev/null || pgrep -f "[l]lama-server" >/dev/null'


def shell(script, timeout=60):
    done = subprocess.run(
        [str(ADB), "shell", script], capture_output=True, text=True, timeout=timeout
    )
    return done.returncode, (done.stdout + done.stderr).strip()


def adb(*args, timeout=120):
    subprocess.run([str(ADB), *args], check=True, capture_output=True, timeout=timeout)


def library():
    """Put MediaTek's Neuron library on the phone if it is not there yet."""
    sdk = next(
        Path(".venv/lib").glob("python3*/site-packages/ai_edge_litert_sdk_mediatek")
    )
    lib = sdk / "data/v9_0_3/usdk/lib64/libneuronusdk_adapter.so"
    _, have = shell(f"mkdir -p {REMOTE}/lib {REMOTE}/t; ls {REMOTE}/lib")
    if "libneuronusdk_adapter.so.9" not in have:
        adb("push", str(lib), f"{REMOTE}/lib/libneuronusdk_adapter.so.9")


def heat():
    """The temperature of the phone's skin in degrees. Android slows everything down from 37, and more from 40."""
    _, text = shell("dumpsys thermalservice")
    return max(float(v) for v in re.findall(r"Temperature\{mValue=([\d.]+), mType=3, mName=SKIN", text))


def awake(command):
    """The command with the display on, as in an app, if AWAKE is set. With the display off, Android holds the cores at half
    their speed, so results without it are on the slow side. Turning it on disturbs the first seconds."""
    if not os.environ.get("AWAKE"):
        return command
    return f"input keyevent KEYCODE_WAKEUP; {command}; code=$?; input keyevent KEYCODE_SLEEP; (exit $code)"


def held(command):
    """The command under a partial wake lock, as an app would hold one. A phone that sleeps with its display off tries to
    suspend again and again, and then everything takes up to half longer. The lock goes when the command ends. Android counts
    the locks, so whoever takes one twice must also give it back twice."""
    lock = "cmd power set-wakelock"
    return f"trap '{lock} release PARTIAL_WAKE_LOCK >/dev/null 2>&1' EXIT HUP INT TERM; {lock} acquire PARTIAL_WAKE_LOCK >/dev/null; {command}"


def cool(below=37.0, limit=900):
    """Wait until the phone has cooled down. Returns its temperature."""
    end = time.time() + limit
    while (now := heat()) > below and time.time() < end:
        time.sleep(10)
    return now


def wait_idle(limit=1500):
    """Wait on the phone itself, one check a second, until no model server runs."""
    code, text = shell(
        f"n=0; while {BUSY}; do n=$((n+1)); [ $n -ge {limit} ] && exit 9; sleep 1; done; echo idle",
        limit + 60,
    )
    if code == 9:
        raise TimeoutError("The phone stayed busy with another benchmark")
    if not text.endswith("idle"):
        raise ConnectionError(f"Cannot reach the phone: {text}")


def run(
    networks, inputs, repeats=3, env=("",), work="build/npu/work/phone", limit=1500
):
    """Run {name: blob}. `inputs` is one array, or {name: bytes} covering every network.

    `env` lists environment settings to repeat the whole batch under.
    Returns {name: (float32 array from the last setting or None, log lines)}.
    """
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    for old in work.iterdir():
        old.unlink()
    if not isinstance(inputs, dict):
        inputs = dict.fromkeys(networks, np.asarray(inputs, "<f4").tobytes())
    files = {}
    for name, blob in networks.items():
        if not re.fullmatch(r"[\w.-]+", name):
            raise ValueError(name)
        (work / f"{name}.net").write_bytes(blob)
        path = work / f"{hashlib.sha256(inputs[name]).hexdigest()[:12]}.in"
        path.write_bytes(inputs[name])
        files[name] = path.name
    library()
    wait_idle(limit)
    shell(f"mkdir -p {REMOTE}/t")
    subprocess.run(
        [
            str(ADB),
            "push",
            "build/npu/push/run",
            *map(str, work.iterdir()),
            f"{REMOTE}/t/",
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    args = " ".join(f"{n}.net {files[n]} {n}.out" for n in networks)
    lines = {}
    for setting in env:
        code, log = shell(
            f"cd {REMOTE}/t && chmod 700 run && {setting} LD_LIBRARY_PATH=../lib "
            f"timeout 40 ./run {repeats} {args}; echo exit=$?"
        )
        for ln in log.splitlines():
            if ".net " in ln:
                key = ln.split()[0].removesuffix(".net")
                lines[key] = (
                    lines.get(key, "") + f"\n  [{setting}] " + ln.split(" ", 1)[1]
                )
    subprocess.run(
        [str(ADB), "pull", f"{REMOTE}/t/.", str(work)], capture_output=True, timeout=120
    )
    shell(f"rm -r {REMOTE}/t")
    out = {}
    for name in networks:
        path = work / f"{name}.out"
        out[name] = (
            np.fromfile(path, "<f4") if path.exists() else None,
            lines.get(name, log),
        )
    return out
