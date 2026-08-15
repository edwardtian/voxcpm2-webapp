"""Helpers for exporting generation history (text, CSV, ZIP with audio)."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path
from typing import Iterable


def text_export(generations: Iterable) -> str:
    return "\n".join(gen.input_text for gen in generations)


def csv_export(generations: Iterable) -> bytes:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["id", "input_text", "voice_id", "duration_ms", "created_at"])
    for gen in generations:
        writer.writerow([
            gen.id,
            gen.input_text,
            gen.voice_id,
            gen.duration_ms,
            gen.created_at.isoformat() if gen.created_at else "",
        ])
    return output.getvalue().encode("utf-8")


def zip_export(generations: Iterable) -> bytes:
    """Build a ZIP archive containing manifest.json and the generated WAV files.

    manifest.json is structured as::

        {
          "generations": [
            {
              "id": 1,
              "text": "...",
              "wav_file": "audio/generation_1.wav",
              "voice_id": null,
              "duration_ms": 1234,
              "created_at": "..."
            }
          ]
        }
    """
    buf = io.BytesIO()
    manifest: list[dict] = []
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for gen in generations:
            wav_name = "audio/generation_" + str(gen.id) + ".wav"
            manifest.append({
                "id": gen.id,
                "text": gen.input_text,
                "wav_file": wav_name,
                "voice_id": gen.voice_id,
                "duration_ms": gen.duration_ms,
                "created_at": gen.created_at.isoformat() if gen.created_at else None,
            })
            path = Path(gen.audio_path)
            if path.exists():
                zf.write(path, arcname=wav_name)
        zf.writestr(
            "manifest.json",
            json.dumps({"generations": manifest}, ensure_ascii=False, indent=2),
        )
    return buf.getvalue()
