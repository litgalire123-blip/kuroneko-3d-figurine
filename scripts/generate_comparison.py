"""Try microsoft/TRELLIS.2 (2048px PBR texture) or tencent/Hunyuan3D-2.1 as a comparison."""

import os
import shutil
import sys
import traceback
from pathlib import Path
from gradio_client import Client, handle_file

ROOT = Path(r"d:\Gemini\kuroneko_3d")
FRONT_IMG = ROOT / "refs" / "01_front.jpg"
RAW_DIR = ROOT / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def is_valid_glb(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 100_000:
        return False
    with open(path, "rb") as f:
        return f.read(4) == b"glTF"


def extract_filepath(obj):
    if isinstance(obj, str) and os.path.exists(obj):
        return obj
    if isinstance(obj, dict):
        for k in ("path", "name", "url"):
            v = obj.get(k)
            if isinstance(v, str) and os.path.exists(v):
                return v
    return None


def try_trellis2():
    out_glb = RAW_DIR / "trellis2_raw.glb"
    print("=== Trying microsoft/TRELLIS.2 ===")
    client = Client("microsoft/TRELLIS.2")
    client.predict(api_name="/start_session")
    pre = client.predict(input=handle_file(str(FRONT_IMG)), api_name="/preprocess_image")
    pre_fp = extract_filepath(pre) or str(FRONT_IMG)
    print("Preprocessed image:", pre_fp)
    res = client.predict(
        image=handle_file(pre_fp),
        seed=42,
        resolution="1024",
        ss_guidance_strength=7.5,
        ss_guidance_rescale=0.7,
        ss_sampling_steps=12,
        ss_rescale_t=5.0,
        shape_slat_guidance_strength=7.5,
        shape_slat_guidance_rescale=0.5,
        shape_slat_sampling_steps=12,
        shape_slat_rescale_t=3.0,
        tex_slat_guidance_strength=1.0,
        tex_slat_guidance_rescale=0.0,
        tex_slat_sampling_steps=12,
        tex_slat_rescale_t=3.0,
        decimation_target=100000,
        texture_size=2048,
        api_name="/generate_glb",
    )
    print("TRELLIS.2 result:", res)
    items = res if isinstance(res, (list, tuple)) else [res]
    for item in reversed(items):
        fp = extract_filepath(item)
        if fp and fp.lower().endswith(".glb"):
            shutil.copy2(fp, out_glb)
            if is_valid_glb(out_glb):
                print(f"SUCCESS TRELLIS.2: {out_glb} ({out_glb.stat().st_size} bytes)")
                return True
    return False


def try_hunyuan21():
    out_glb = RAW_DIR / "hunyuan21_raw.glb"
    print("=== Trying tencent/Hunyuan3D-2.1 ===")
    client = Client("tencent/Hunyuan3D-2.1")
    res = client.predict(
        image=handle_file(str(FRONT_IMG)),
        mv_image_front=None,
        mv_image_back=None,
        mv_image_left=None,
        mv_image_right=None,
        steps=30,
        guidance_scale=5.0,
        seed=42,
        octree_resolution=320,
        check_box_rembg=True,
        num_chunks=8000,
        randomize_seed=False,
        api_name="/generation_all",
    )
    print("Hunyuan3D-2.1 result:", res)
    items = res if isinstance(res, (list, tuple)) else [res]
    for item in items:
        fp = extract_filepath(item)
        if fp and fp.lower().endswith(".glb"):
            shutil.copy2(fp, out_glb)
            if is_valid_glb(out_glb):
                print(f"SUCCESS Hunyuan3D-2.1: {out_glb} ({out_glb.stat().st_size} bytes)")
                return True
    return False


if __name__ == "__main__":
    ok = False
    try:
        ok = try_trellis2()
    except Exception:
        print("TRELLIS.2 failed:")
        traceback.print_exc()
    if not ok:
        try:
            ok = try_hunyuan21()
        except Exception:
            print("Hunyuan3D-2.1 failed:")
            traceback.print_exc()
    if not ok:
        print("Both comparison models failed; will proceed with trellis_mv_raw.glb")
        sys.exit(2)
