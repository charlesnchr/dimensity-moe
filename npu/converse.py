"""Ask the whole model on the phone something, and check its reply against whole.py.

usage: .venv/bin/python npu/converse.py send
       ... npu/converse.py wait                        the same as soon as the phone is on Wi-Fi
       ... npu/converse.py update                      only what changed in files that are there already
       ... npu/converse.py ask PLACES NEW PROMPT...    replies from the phone, each to a text of its own
       ... npu/converse.py bench PLACES NEW            the speed over six questions of different kinds
       ... npu/converse.py scan PLACES NEW SETTINGS... three of them with each of several settings
       ... npu/converse.py theirs PLACES               the speed on the two prompts of the Snapdragon project's benchmark
       ... npu/converse.py check                       the last replies against exact arithmetic with the same weights
       ... npu/converse.py layers PLACES PROMPT        each layer's own error, when it starts from exact values
       ... npu/converse.py clean                       remove everything from the phone

`send` puts the files of join.py, prompt.py, steps.py and grams.py on the phone, about 20 GB. Without a cable it stops when the phone leaves Wi-Fi,
unless `mobile` follows. PLACES is how many experts of each layer to hold at most. With 256 the program takes as many as the phone can spare.
"""

import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

import numpy as np
import phone
from native import library, pointer

FOLDER = Path("build/npu/model")
PHONE, HERE = FOLDER / "phone", f"{phone.REMOTE}/chat"
GRAMS = "grams.records"  # From grams.py.
FLOOR, PIECE, TOKENS = 700, 64 << 20, 4
PAGE, GAP = 4096, 32  # Shorter runs of zero pages than this are sent.
PROGRAM, SENT = Path("build/npu/push/chat"), FOLDER / "sent.json"
THERE = FOLDER / "there"  # The networks as they are on the phone, linked, so that `update` can tell what changed.


def tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(FOLDER / "tokenizer.json"))


def on_wifi():
    """Whether the phone's traffic goes over Wi-Fi now. It can change to mobile data at any time."""
    _, text = phone.shell(
        "dumpsys connectivity 2>/dev/null | grep -E 'Active default network|NetworkAgentInfo'"
    )
    found = re.search(r"Active default network: (\d+)", text)
    return bool(
        found
        and re.search(rf"NetworkAgentInfo\{{network\{{{found[1]}\}}.*?ni\{{WIFI", text)
    )


def by_cable():
    """Whether adb reaches the phone over USB. Then it does not matter what network the phone is on."""
    done = subprocess.run([str(phone.ADB), "get-serialno"], capture_output=True, text=True, timeout=30)
    return done.returncode == 0 and not re.search(r":\d+$|_tcp|unknown", done.stdout.strip())


def filled(data):
    """Where `data` has something other than zeros, as [first, last) in bytes. experts.bits is mostly holes. Written as zeros they
    would take 7 GB on the phone."""
    whole = np.frombuffer(data.ljust(-(-len(data) // PAGE) * PAGE, b"\0"), "<u8").reshape(-1, PAGE // 8)
    some = np.flatnonzero(whole.any(1))
    if not len(some):
        return []
    cuts = np.flatnonzero(np.diff(some) > GAP)
    return [(int(a) * PAGE, min((int(b) + 1) * PAGE, len(data))) for a, b in zip(some[np.append(0, cuts + 1)], some[np.append(cuts, -1)])]


def send(mobile=False, files=None):
    """Copy what is not there yet, four pieces at a time, because one stream is slower. Each piece is checked on arrival
    and noted here, so that a broken transfer goes on where it stopped."""
    mobile = mobile or by_cable()
    phone.library()
    phone.shell(f"mkdir -p {HERE}")
    _, listing = phone.shell(f"cd {HERE} && ls -l | awk '{{print $NF, $5}}'")
    there = {ln.split()[0] for ln in listing.splitlines() if len(ln.split()) == 2}
    noted = json.loads(SENT.read_text()) if SENT.exists() else {}
    jobs, start = [], time.time()
    # A network with a program is never loaded, see steps.py.
    needed = [f for f in sorted(PHONE.iterdir()) if f.suffix != ".net" or not f.with_suffix(".program").exists()]
    for f in files or [*needed, PROGRAM]:
        size, key = f.stat().st_size, f"{f.name} {f.stat().st_mtime_ns}"
        if f.name not in there or key not in noted:
            noted = {k: v for k, v in noted.items() if k.split()[0] != f.name}
            phone.shell(f"rm -f {HERE}/{f.name} && truncate -s {size} {HERE}/{f.name}")
        have = set(noted.setdefault(key, []))
        jobs += [
            (f, key, at, min(PIECE, size - at))
            for at in range(0, size, PIECE)
            if at not in have
        ]
    total = sum(j[3] for j in jobs)
    print(f"{len(jobs)} pieces, {total / 2**30:.2f} GiB", flush=True)

    def put(job):
        f, key, at, size = job
        if not mobile and not on_wifi():
            raise ConnectionError("The phone is not on Wi-Fi, so nothing more is sent. `send mobile` sends it anyway")
        with f.open("rb") as g:
            g.seek(at)
            data = g.read(size)
        for first, last in filled(data):
            part, skip, count = data[first:last], (at + first) // PAGE, -(-(last - first) // PAGE)
            script = (
                f"cd {HERE} && dd of={f.name} bs={PAGE} seek={skip} conv=notrunc 2>/dev/null && "
                f"dd if={f.name} bs={PAGE} skip={skip} count={count} 2>/dev/null | md5sum"
            )
            done = subprocess.run(
                [str(phone.ADB), "shell", script],
                check=False,
                input=part,
                capture_output=True,
                timeout=300,
            )
            if done.stdout.decode().split()[:1] != [hashlib.md5(part).hexdigest()]:
                raise ConnectionError(
                    f"{f.name} at {at + first} did not arrive: {done.stderr[-200:]}"
                )
        return key, at, size

    sent = 0
    with ThreadPoolExecutor(4) as pool:
        waiting = [pool.submit(put, j) for j in jobs]
        try:
            for one in as_completed(waiting):
                key, at, size = one.result()
                noted[key].append(at)
                SENT.write_text(json.dumps(noted))
                sent += size
                print(
                    f"{sent / 2**30:.2f} GiB, {sent / 2**20 / (time.time() - start):.1f} MiB/s",
                    flush=True,
                )
        finally:
            for one in waiting:
                one.cancel()
    phone.shell(f"chmod 700 {HERE}/{PROGRAM.name}")
    for f in {j[0] for j in jobs if j[0].suffix == ".net"}:
        link(f)


def label(f):
    return f"{f.name} {f.stat().st_mtime_ns}"


def differ():
    make = library("patch").difference
    make.restype = ctypes.c_int64
    size = ctypes.c_int64
    make.argtypes = [ctypes.c_char_p, size, ctypes.c_char_p, size, ctypes.c_void_p]
    return make


def update():
    """Send new versions of the networks as patches, about 0.2 MB each, and the other files that changed."""
    noted = json.loads(SENT.read_text())
    THERE.mkdir(exist_ok=True)
    nets = [
        f
        for f in sorted(PHONE.glob("*.net"))
        if label(f) not in noted and (THERE / f.name).exists()
    ]
    work = FOLDER / "patches"
    work.mkdir(exist_ok=True)
    for old in work.iterdir():
        old.unlink()

    make = differ()  # Before the threads start, because it may have to be built.

    def difference(f):
        old, new = ((d / f.name).read_bytes() for d in (THERE, f.parent))
        out = np.empty(len(new) + 4096, np.uint8)
        n = make(old, len(old), new, len(new), pointer(out))
        out[:n].tofile(work / f"{f.name}.patch")
        return hashlib.md5(new).hexdigest()

    with ThreadPoolExecutor(4) as pool:
        want = list(pool.map(difference, nets))
    if nets:
        files = sorted(work.iterdir())
        print(f"{len(nets)} patches, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB", flush=True)
        send(files=[PROGRAM.with_name("patch"), *files])
        noted = json.loads(SENT.read_text())
        names = " ".join(f.name for f in nets)
        code, text = phone.shell(
            f"cd {HERE} && chmod 700 patch && LD_LIBRARY_PATH=../lib ./patch {names} && rm -f *.from* && md5sum {names}", 300
        )
        got = [ln.split()[0] for ln in text.splitlines() if len(ln.split()) == 2]
        if code or got != want:
            raise RuntimeError(f"The patched networks are not right: {text[:300]}")
        for f in nets:
            noted = {k: v for k, v in noted.items() if k.split()[0] != f.name}
            noted[label(f)] = list(range(0, f.stat().st_size, PIECE))
            link(f)
        SENT.write_text(json.dumps(noted))
    send()


def link(f):
    THERE.mkdir(exist_ok=True)
    (THERE / f.name).unlink(missing_ok=True)
    os.link(f, THERE / f.name)


def wait():
    """Send everything as soon as the phone is on Wi-Fi, however often it leaves."""
    while True:
        try:
            if on_wifi():
                send()
                print("ALL SENT", flush=True)
                return
        except (ConnectionError, subprocess.SubprocessError, OSError) as e:
            print(f"stopped: {e}", flush=True)
        time.sleep(15)


def layers(places, prompt):
    """Start every layer from the exact residual and compare what it adds, so that one layer's error is not another's."""
    import whole

    ids = tokens(tokenizer(), prompt)
    _, _, middles = whole.follow(ids)
    passes = -(-len(ids) // TOKENS)
    exact = np.zeros((whole.LAYERS, TOKENS * passes, 4, whole.H), "<f2")
    exact[:, : len(ids)] = middles
    exact.reshape(whole.LAYERS, passes, -1).transpose(1, 0, 2).tofile(FOLDER / "force.bin")
    phone.adb("push", str(FOLDER / "force.bin"), f"{HERE}/force.bin", timeout=300)
    ask(places, 1, prompt, trace="LOTS=0 FORCE=force.bin TRACE=1 ")
    compare(middles, forced=True)


def tokens(words, prompt):
    """The prompt as Qwen4's own template (tokenizer-compat/chat_template.jinja) puts it with thinking off. It is not that of
    Qwen3. With the older form, blank lines between the tags and no system line, some replies never ended."""
    text = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    return words.encode(text, add_special_tokens=False).ids


QUESTIONS = {
    "sky": "Why is the sky blue?",
    "code": "Write a Python class for a least recently used cache with get and put, and a short test.",
    "maths": "A shop sells pens at 1.20 each and notebooks at 3.50 each. Anna buys 4 pens and 3 notebooks and pays with a 20 "
    "note. How much change does she get? Show the steps.",
    "trip": "Suggest a two-day plan for Copenhagen with a toddler.",
    "story": "Write a short story about a lighthouse keeper who befriends a crow.",
    "email": "Rewrite this email so that it is polite and short: Hi, you still have not sent me the report that you promised "
    "last Tuesday, and my boss is angry with me. Send it today or I will escalate this to your manager.",
}


def theirs(places):
    """The app's own benchmark, 64 words of a numbered summary, and the question about rain in the same repository."""
    import theirs as work

    base = f"https://raw.githubusercontent.com/IPADS-SAI/Mobiinfer-Android/{work.REV}/"
    found = []
    for path in (work.RUNNER, work.RAIN):
        raw = subprocess.run(["curl", "-sfL", base + path], check=True, capture_output=True, timeout=60).stdout
        if hashlib.sha256(raw).hexdigest() != work.HASHES[path]:
            raise ValueError(f"{path} is not the version that was benchmarked")
        found.append(raw.decode())
    prompts = {p["id"]: p["request"]["messages"][0]["content"] for p in work.workload(*found)[:2]}
    bench(places, 65, prompts)


def scan(places, new, *settings):
    """The same questions with each of several settings, such as "SURE=0.1 PIECES=2", and then again in the other order. The
    first round fills the bank and does not count."""
    order = ["", *settings, *settings[::-1]]
    names = ("code", "trip", "email")
    log = ask(places, new, *(f"{s} {QUESTIONS[n]}".strip() for s in order for n in names), quiet=True, settings=True)
    replies = [ln for ln in log.splitlines() if ln.startswith("reply:")]
    for s in settings:
        rows = [re.findall(r"\d+\.?\d*", replies[k * len(names) + j])[:3] for k, o in enumerate(order) if o == s for j in range(len(names))]
        count, passes, rate = np.array(rows, float).T
        spent = (count / rate).sum()
        late = [re.search(r"for ([\d.]+) missing", ln)[1] for ln in log.splitlines() if "a pass" in ln and "networks" in ln][1::2]
        late = [float(late[k * len(names) + j]) for k, o in enumerate(order) if o == s for j in range(len(names))]
        print(f"{s:30} {np.mean(late):4.1f} missing, {count.sum() / spent:5.1f} tokens/s, {count.sum() / passes.sum():.2f} a pass of {spent / passes.sum() * 1e3:.1f} ms")


def bench(places, new, questions=QUESTIONS):
    """All questions in one run. Prints the speed of each and of all together, and where the time goes."""
    start = phone.cool()
    log = ask(places, new, *questions.values(), quiet=True)
    print(f"the phone's skin was at {start:.1f} degrees before and {phone.heat():.1f} after")
    print(next(ln for ln in log.splitlines() if "in place" in ln))
    total, parts = np.zeros(3), 0
    lines = log.splitlines()
    replies = [i for i, ln in enumerate(lines) if ln.startswith("reply:")]
    for name, i in zip(questions, replies, strict=True):
        count, passes, rate = (float(x) for x in re.findall(r"\d+\.?\d*", lines[i])[:3])
        total += count, passes, count / rate
        spent = {k: float(v) for k, v in re.findall(r"([a-zA-Z ]+?) (\d+\.?\d*)", lines[i + 1].replace(" and in that", ","))}
        parts = np.array(list(spent.values())) * passes + parts
        print(f"{name:9} {rate:5.1f} tokens/s, {count / passes:.2f} a pass of {passes and count / rate / passes * 1e3:.1f} ms")
        if os.environ.get("DETAIL"):
            print("          " + ", ".join(f"{k.strip()} {v:.1f}" for k, v in spent.items()))
    print(f"all       {total[0] / total[2]:5.1f} tokens/s, {total[0] / total[1]:.2f} a pass of {total[2] / total[1] * 1e3:.1f} ms")
    print("          " + ", ".join(f"{k.strip()} {v:.1f}" for k, v in zip(spent, parts / total[1])))
    print("prompts:  " + ", ".join(re.search(r"(\d+ tokens) in .*? passes, ([\d.]+ tokens/s)", ln).expand(r"\1 at \2") for ln in lines if ln.startswith("prompt:")))


def ask(places, new, *prompts, trace=None, quiet=False, settings=False):
    """The environment may hold settings for the phone in SET, such as "WIDTH=2 SURE=0.1"."""
    if trace is None:
        trace = "TRACE=1 " if os.environ.get("TRACE") else ""
    words = tokenizer()
    before = [re.match(r"(\S+=\S+ )*", p)[0] if settings else "" for p in prompts]
    ids = [tokens(words, p.removeprefix(b)) for p, b in zip(prompts, before)]
    (FOLDER / "asked.ids").write_text("".join(b + " ".join(map(str, i)) + "\n" for b, i in zip(before, ids)))
    phone.adb("push", str(FOLDER / "asked.ids"), f"{HERE}/asked.ids")
    phone.wait_idle()
    run = f"{trace}{os.environ.get('SET', '')} LD_LIBRARY_PATH=../lib timeout 110 ./chat {GRAMS} {places} {FLOOR} {new} asked.ids"
    code, log = phone.shell(phone.held(f"cd {HERE} && {phone.awake(run)}"), 140)
    replies = []
    for ln in log.splitlines():
        if ln.startswith("IDS"):
            replies.append([int(x) for x in ln.split()[1:]])
            if not quiet:
                print(f"\n{words.decode(replies[-1])}\n", flush=True)
        elif not ln.startswith("note:") and (code or not quiet):
            print(ln, flush=True)
    if code:
        raise RuntimeError(f"chat ended with code {code}")
    found = [{"prompt": i, "reply": r, "text": p} for i, r, p in zip(ids, replies, prompts, strict=True)]
    (FOLDER / "asked.json").write_text(json.dumps(found))
    if trace:
        phone.adb("pull", f"{HERE}/trace.bin", str(FOLDER / "trace.bin"), timeout=300)
    return log


def check():
    for k, asked in enumerate(json.loads((FOLDER / "asked.json").read_text())):
        examine(asked["prompt"], asked["reply"], k == 0 and (FOLDER / "trace.bin").exists())


def examine(prompt, reply, traced):
    import whole

    best, lead, middles = whole.follow(prompt + reply)
    at = np.arange(len(prompt) - 1, len(prompt) + len(reply) - 1)
    same = best[at] == np.array(reply)
    print(
        f"{same.sum()} of {len(reply)} words are the first choice of exact arithmetic with the same weights"
    )
    for i in np.flatnonzero(~same):
        print(
            f"  word {i}: the phone chose {reply[i]}, exact arithmetic {best[at[i]]} with a lead of {lead[at[i]]:.3f}"
        )
    if traced:
        compare(middles[:, : len(prompt)])


def compare(want, forced=False):
    """The phone's residual in the middle of every layer, [layer, token, stream, channel], against the exact one. If it was
    forced to the exact one after every layer, what a layer added since then is what counts."""
    import whole

    got = np.fromfile(FOLDER / "trace.bin", "<f2").astype(np.float32)
    some = [t for t in range(want.shape[1]) if t % 16 == 15 or t + 1 == want.shape[1]]
    if not forced:  # Only these tokens. A prompt read at once is saved layer by layer, and otherwise pass by pass.
        want = want[:, some]
        by_pass = "LOTS=0" in os.environ.get("SET", "")
        got = got.reshape(len(some), whole.LAYERS, 4, whole.H).swapaxes(0, 1) if by_pass else got.reshape(want.shape)
    else:
        got = got.reshape(-1, whole.LAYERS, TOKENS, 4, whole.H).transpose(1, 0, 2, 3, 4).reshape(whole.LAYERS, -1, 4, whole.H)
    size = lambda a: np.sqrt((a * a).sum((2, 3)))
    added = np.diff(want, axis=0, prepend=want[:1] * 0) if forced else want
    error = size(got[:, : want.shape[1]] - want) / size(added)
    print("layer  median  worst   error of what it added" if forced else "layer  median  worst   error of the residual")
    for n, e in enumerate(error):
        print(f"{n:5} {np.median(e):7.4f} {e.max():6.3f}   token {e.argmax()}")


if __name__ == "__main__":
    mode, *args = sys.argv[1:] or ["help"]
    if mode == "send":
        try:
            send(args == ["mobile"])
        except ConnectionError as e:
            raise SystemExit(f"stopped: {e}\nThe same command goes on where it stopped.") from None
    elif mode == "wait":
        wait()
    elif mode == "ask":
        ask(int(args[0]), int(args[1]), *args[2:])
    elif mode == "bench":
        bench(*map(int, args))
    elif mode == "scan":
        scan(int(args[0]), int(args[1]), *args[2:])
    elif mode == "theirs":
        theirs(int(args[0]))
    elif mode == "update":
        update()
    elif mode == "layers":
        layers(int(args[0]), args[1])
    elif mode == "check":
        check()
    elif mode == "clean":
        print(phone.shell(f"rm -rf {phone.REMOTE}; ls /data/local/tmp"))
    else:
        raise SystemExit(__doc__)
