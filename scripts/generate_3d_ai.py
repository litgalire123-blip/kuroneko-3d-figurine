"""Generate a textured 3D GLB from 5 multi-view figurine photos via TRELLIS Space."""

import os
import shutil
import sys
import traceback
from pathlib import Path
from gradio_client import Client, handle_file

ROOT = Path(r"d:\Gemini\kuroneko_3d")
REFS_DIR = ROOT / "refs"
RAW_DIR = ROOT / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

REF_FILES = [
    REFS_DIR / "01_front.jpg",
    REFS_DIR / "02_front_right.jpg",
    REFS_DIR / "03_left.jpg",
    REFS_DIR / "04_back_left.jpg",
    REFS_DIR / "05_back.jpg",
]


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


def main():
    out_glb = RAW_DIR / "trellis_mv_raw.glb"
    print("=== Connecting to trellis-community/TRELLIS ===")
    client = Client("trellis-community/TRELLIS")

    print("=== Calling /start_session ===")
    client.predict(api_name="/start_session")

    print("=== Preprocessing 5 multi-view images ===")
    gallery_input = [{"image": handle_file(str(p)), "caption": None} for p in REF_FILES]
    processed_gallery = client.predict(images=gallery_input, api_name="/preprocess_images")
    print(f"Preprocessed gallery type={type(processed_gallery)}, len={len(processed_gallery) if isinstance(processed_gallery, list) else 'N/A'}")
    print("Sample processed item:", processed_gallery[0] if isinstance(processed_gallery, list) and processed_gallery else processed_gallery)

    # Convert returned gallery entries to file handles for /generate_and_extract_glb
    multi_input = []
    if isinstance(processed_gallery, list):
        for item in processed_gallery:
            fp = extract_filepath(item.get("image") if isinstance(item, dict) else item)
            if fp:
                multi_input.append({"image": handle_file(fp), "caption": None})
            else:
                multi_input.append(item)

    front_img = handle_file(str(REF_FILES[0]))
    if multi_input and isinstance(multi_input[0], dict) and "image" in multi_input[0]:
        front_img = multi_input[0]["image"]

    print(f"=== Running /generate_and_extract_glb with {len(multi_input)} views (algo=multidiffusion) ===")
    try:
        result = client.predict(
            image=front_img,
            multiimages=multi_input,
            seed=42,
            ss_guidance_strength=7.5,
            ss_sampling_steps=16,
            slat_guidance_strength=3.0,
            slat_sampling_steps=16,
            multiimage_algo="multidiffusion",
            mesh_simplify=0.90,
            texture_size=1024,
            api_name="/generate_and_extract_glb",
        )
    except Exception as e:
        print("First attempt failed, retrying with stochastic & default 12 steps:", e)
        result = client.predict(
            image=front_img,
            multiimages=multi_input,
            seed=42,
            ss_guidance_strength=7.5,
            ss_sampling_steps=12,
            slat_guidance_strength=3.0,
            slat_sampling_steps=12,
            multiimage_algo="stochastic",
            mesh_simplify=0.92,
            texture_size=1024,
            api_name="/generate_and_extract_glb",
        )

    print("Result tuple:", result)
    saved = False
    for idx in (2, 1, 0):
        if isinstance(result, (list, tuple)) and len(result) > idx:
            fp = extract_filepath(result[idx])
            if fp and fp.lower().endswith(".glb"):
                shutil.copy2(fp, out_glb)
                saved = True
                print(f"Saved GLB from return[{idx}]: {out_glb} ({out_glb.stat().st_size} bytes)")
                break

    if not saved or not is_valid_glb(out_glb):
        print("ERROR: Failed to obtain a valid GLB file!")
        sys.exit(2)

    print("SUCCESS: Valid glTF binary ready at", out_glb)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
