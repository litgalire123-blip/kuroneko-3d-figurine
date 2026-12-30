"""Generate a high-detail PBR textured 3D GLB from orthogonal multi-view figurine photos via Tripo3D H3.1."""

import os
import sys
import time
import json
import traceback
from pathlib import Path
import requests

ROOT = Path(r"d:\Gemini\kuroneko_3d")
REFS = ROOT / "refs"
RAW = ROOT / "raw"
RAW.mkdir(parents=True, exist_ok=True)
OUT_GLB = RAW / "tripo_h31_mv_raw.glb"

V2_BASE = "https://api.tripo3d.ai/v2/openapi"
V3_BASE = "https://openapi.tripo3d.ai/v3"

API_KEY = os.environ.get("TRIPO_API_KEY", "").strip()
if not API_KEY:
    print("ERROR: TRIPO_API_KEY env var is missing.")
    sys.exit(1)

HEADERS = {"Authorization": f"Bearer {API_KEY}"}

# Orthogonal views: [front (0°), left (90°), back (180°), right (270° omitted)]
VIEWS = [
    ("front", REFS / "01_front.jpg"),
    ("left", REFS / "03_left.jpg"),
    ("back", REFS / "05_back.jpg"),
]


def upload_v2(path: Path) -> str:
    with open(path, "rb") as f:
        r = requests.post(
            f"{V2_BASE}/upload",
            headers=HEADERS,
            files={"file": (path.name, f, "image/jpeg")},
            timeout=60,
        )
    print(f"Upload {path.name}: HTTP {r.status_code}")
    data = r.json()
    if not r.ok or data.get("code") not in (0, None):
        raise RuntimeError(f"Upload failed for {path.name}: {data}")
    tok = data["data"]["image_token"]
    return tok


def create_task_v2(tokens: list[str]) -> str:
    # Order: [front, left, back, right]
    files_arr = [
        {"type": "jpg", "file_token": tokens[0]},
        {"type": "jpg", "file_token": tokens[1]},
        {"type": "jpg", "file_token": tokens[2]},
        {},
    ]
    candidates = [
        {
            "type": "multiview_to_model",
            "model_version": "v3.1-20260211",
            "files": files_arr,
            "texture": True,
            "pbr": True,
            "texture_quality": "detailed",
            "geometry_quality": "detailed",
            "texture_alignment": "original_image",
        },
        {
            "type": "multiview_to_model",
            "model_version": "v3.1-20260211",
            "files": files_arr,
            "texture": True,
            "pbr": True,
            "texture_quality": "detailed",
            "texture_alignment": "original_image",
        },
        {
            "type": "multiview_to_model",
            "model_version": "v3.1-20260211",
            "files": files_arr,
            "texture": True,
            "pbr": True,
            "texture_quality": "detailed",
        },
        {
            "type": "multiview_to_model",
            "model_version": "v3.0-20250812",
            "files": files_arr,
            "texture": True,
            "pbr": True,
            "texture_quality": "detailed",
        },
        {
            "type": "multiview_to_model",
            "files": files_arr,
            "texture": True,
            "pbr": True,
        },
    ]
    last_err = None
    for idx, payload in enumerate(candidates, 1):
        print(f"Trying v2 payload #{idx}: model={payload.get('model_version')} tex_q={payload.get('texture_quality')} geo_q={payload.get('geometry_quality')}")
        r = requests.post(
            f"{V2_BASE}/task",
            headers={**HEADERS, "Content-Type": "application/json"},
            json=payload,
            timeout=60,
        )
        print(f"  HTTP {r.status_code}: {r.text[:300]}")
        try:
            body = r.json()
        except Exception:
            last_err = r.text
            continue
        if r.ok and body.get("code") == 0 and body.get("data", {}).get("task_id"):
            return body["data"]["task_id"]
        last_err = body
    raise RuntimeError(f"All v2 task payloads failed: {last_err}")


def poll_and_download_v2(task_id: str):
    t0 = time.time()
    while time.time() - t0 < 360:
        r = requests.get(f"{V2_BASE}/task/{task_id}", headers=HEADERS, timeout=30)
        body = r.json()
        data = body.get("data", {})
        st = data.get("status")
        prog = data.get("progress")
        print(f"[{int(time.time()-t0):3d}s] task={task_id} status={st} progress={prog}")
        if st == "success":
            out = data.get("output") or {}
            print("Output keys:", list(out.keys()))
            url = out.get("pbr_model") or out.get("model") or out.get("model_url")
            if not url:
                raise RuntimeError(f"Task succeeded but no model URL found: {out}")
            print("Downloading GLB from:", url[:100], "...")
            dl = requests.get(url, stream=True, timeout=180)
            dl.raise_for_status()
            with open(OUT_GLB, "wb") as f:
                for chunk in dl.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
            return
        if st in ("failed", "cancelled", "banned", "expired", "unknown"):
            raise RuntimeError(f"Task ended with status={st}: {data}")
        time.sleep(5)
    raise TimeoutError(f"Task {task_id} timed out after 360s")


def print_balance():
    try:
        r = requests.get(f"{V2_BASE}/user/balance", headers=HEADERS, timeout=15)
        print("Balance:", r.text)
    except Exception as e:
        print("Balance check failed:", e)


def main():
    print("=== Tripo3D H3.1 Multi-View Generation ===")
    print_balance()
    tokens = []
    for label, p in VIEWS:
        tok = upload_v2(p)
        print(f"  {label}: uploaded OK")
        tokens.append(tok)
    task_id = create_task_v2(tokens)
    print(f"=== Created task {task_id}, polling... ===")
    poll_and_download_v2(task_id)
    sz = OUT_GLB.stat().st_size
    with open(OUT_GLB, "rb") as f:
        magic = f.read(4)
    print(f"Downloaded: {OUT_GLB} | size={sz:,} bytes ({sz/1024/1024:.2f} MB) | magic={magic}")
    if magic != b"glTF" or sz < 100_000:
        raise RuntimeError("Downloaded file is not a valid GLB!")
    print_balance()
    print("SUCCESS: Tripo3D H3.1 multi-view GLB ready!")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
