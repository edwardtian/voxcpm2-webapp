#!/usr/bin/env python3
"""One-off validation: TTS with the saved "TY cn" voice (ultimate cloning).

Uses the web job flow: submit, poll the status endpoint, report progress.
Run inside the venv:  .venv/bin/python scripts/validate_ty.py
"""
import json
import sys
import time
import urllib.parse
import urllib.request
import http.cookiejar

BASE = "http://127.0.0.1:8808"

TEXT = "今天的天气真好，适合出门散步。"
MODE = "ultimate"
VOICE_ID = "2"


def main() -> int:
    cj = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))

    # login as admin
    login_data = urllib.parse.urlencode({"email": "admin@example.com", "password": "admin123"}).encode()
    opener.open(BASE + "/login", data=login_data)
    print("logged in", flush=True)

    # submit the TTS form
    form = urllib.parse.urlencode({
        "text": TEXT,
        "mode": MODE,
        "voice_id": VOICE_ID,
        "normalize": "true",
        "denoise": "true",
    }).encode()
    req = urllib.request.Request(BASE + "/tts", data=form)
    resp = opener.open(req)
    location = resp.geturl() if resp.url != BASE + "/tts" else ""
    if not location or "/tts/jobs/" not in location:
        print("unexpected redirect:", location, flush=True)
        return 1
    job_id = location.rstrip("/").split("/")[-1]
    print("job:", job_id, flush=True)

    deadline = time.time() + 1200
    while time.time() < deadline:
        snap = json.loads(opener.open(BASE + "/tts/jobs/" + job_id + "/status").read())
        print("status:", snap["state"], "elapsed:", snap["elapsed_seconds"], "s", flush=True)
        if snap["state"] == "done":
            print("DONE generation_id:", snap["generation_id"], "duration_ms:", snap["duration_ms"], flush=True)
            return 0
        if snap["state"] == "failed":
            print("FAILED:", snap["error"], flush=True)
            return 1
        time.sleep(10)
    print("TIMED OUT waiting for job", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
