"""The engine as a server for programs on the phone.

usage: uv run --no-project --with numpy python npu/app.py start     start it, and wait until it answers
       ... npu/app.py stop | state

A small keeper runs as a program of the adb shell and goes on after adb has left. It listens on 127.0.0.1:4190, where only
programs on the phone reach it. It starts the engine when somebody asks, which takes about 15 seconds, and the engine leaves after IDLE
seconds without a question, 600 if nothing else is said, or when the app says so, and keeps the last chats in files. While it is there it
takes most of the phone's memory, but gives experts back when other apps need it. PLACES sets how many experts a layer keeps in
memory at most, and FLOOR + 250 the MiB that others have, until the app asks for more. 64 experts of a layer always stay (MAIN).
CONTEXT sets how many tokens a chat may have, 32,768 if nothing else is said.
"""

import os
import sys
import time

import converse
import phone

PORT = 4190
LOG = f"{converse.HERE}/serve.log"
RUNS = f"pgrep -f '[c]hat .* serve {PORT // 10}[01]'"  # The keeper, and the engine on the next port.


def start():
    phone.wait_idle()
    if phone.shell(RUNS)[1]:
        return state()
    e = os.environ.get
    settings = f"KEEP=1 IDLE={e('IDLE', 600)} CONTEXT={e('CONTEXT', 32768)} MAIN=64 LEFT=1000 {e('SET', '')}"
    command = f"{settings} LD_LIBRARY_PATH=../lib exec ./chat {converse.GRAMS} {e('PLACES', 256)} {e('FLOOR', 1250)} serve {PORT}"
    phone.shell(f"cd {converse.HERE} && chmod 700 chat && (nohup setsid sh -c '{command}' > {LOG} 2>&1 < /dev/null &)")
    for _ in range(20):
        text = phone.shell(f"tail -5 {LOG}")[1]
        if f"keeping port {PORT}" in text:
            return print("the engine starts when somebody asks")
        time.sleep(0.5)
    sys.exit(f"The keeper did not start:\n{text}")


def stop():
    # Its memory comes back a moment after the signal, and a new one must not start before.
    phone.shell(f"kill $({RUNS}) 2>/dev/null; for i in $(seq 40); do {RUNS} >/dev/null || break; sleep 0.25; done")
    state()


def state():
    pids = phone.shell(RUNS)[1].split()
    print(f"runs as {', '.join(pids)}" if pids else "does not run")
    print(phone.shell(f"tail -4 {LOG} 2>/dev/null")[1])


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what in ("start", "stop", "state"):
        globals()[what]()
    else:
        sys.exit(__doc__)
