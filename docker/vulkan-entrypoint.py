#!/usr/bin/env python3
"""Run whisper.cpp Vulkan and WLK as one fail-fast container service."""

import os
import signal
import socket
import subprocess
import sys
import time


children = []


def stop_children(signum, _frame):
    for child in children:
        if child.poll() is None:
            child.send_signal(signum)


def wait_for_port(process, host="127.0.0.1", port=8080, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"whisper-server exited with code {process.returncode}")
        try:
            with socket.create_connection((host, port), timeout=1):
                return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(f"whisper-server did not listen on {host}:{port} within {timeout}s")


def main():
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, stop_children)

    server = subprocess.Popen([
        "whisper-server",
        "--host", "127.0.0.1",
        "--port", "8080",
        "--model", os.environ["WHISPER_VULKAN_MODEL"],
        "--language", os.getenv("WHISPER_VULKAN_LANGUAGE", "sk"),
        "--no-language-probabilities",
        "--max-len", os.getenv("WHISPER_VULKAN_MAX_LEN", "-1"),
        "--word-thold", os.getenv("WHISPER_VULKAN_WORD_THOLD", "0.01"),
    ])
    children.append(server)

    try:
        wait_for_port(server, timeout=float(os.getenv("WHISPER_VULKAN_START_TIMEOUT", "120")))
        wlk = subprocess.Popen([
            "wlk",
            *sys.argv[1:],
            "--backend", "whisper-vulkan",
            "--backend-policy", "localagreement",
            # WLK's default VAC implementation imports torch.  This image is
            # intentionally Vulkan-only and must not pull in a second ML
            # runtime solely for VAC; keep WLK's supported non-VAC path.
            "--no-vac",
        ])
        children.append(wlk)

        while True:
            for child in children:
                code = child.poll()
                if code is not None:
                    stop_children(signal.SIGTERM, None)
                    return code
            time.sleep(0.5)
    finally:
        stop_children(signal.SIGTERM, None)
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()


if __name__ == "__main__":
    raise SystemExit(main())
