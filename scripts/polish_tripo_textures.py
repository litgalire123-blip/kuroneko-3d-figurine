"""Surgical PBR texture polisher for Tripo H3.1 anime PVC figurine."""

from pathlib import Path
import numpy as np
import cv2
from PIL import Image

RAW = Path(r"d:\Gemini\kuroneko_3d\blender\textures_tripo_raw")
OUT = Path(r"d:\Gemini\kuroneko_3d\blender\textures_polished")
OUT.mkdir(parents=True, exist_ok=True)
SIZE = 2048


def load_rgb(path: Path, size: int = SIZE) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.uint8)
    if arr.shape[0] != size or arr.shape[1] != size:
        arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_AREA)
    return arr


def load_gray(path: Path, size: int = SIZE) -> np.ndarray:
    im = Image.open(path).convert("L")
    arr = np.asarray(im, dtype=np.uint8)
    if arr.shape[0] != size or arr.shape[1] != size:
        arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_AREA)
    return arr


def main():
    print("Loading raw 4K maps & UV Z-height mask...")
    alb = load_rgb(RAW / "raw_albedo.png", SIZE)
    orm = load_rgb(RAW / "raw_orm.png", SIZE)
    nrm = load_rgb(RAW / "raw_normal.png", SIZE)
    z_u8 = load_gray(RAW / "uv_z_mask.png", SIZE)
    z = (z_u8.astype(np.float32) / 255.0) * 1.60  # meters

    af = alb.astype(np.float32) / 255.0
    r, g, b = af[..., 0], af[..., 1], af[..., 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b

    # Region masks
    white_mask = np.clip((luma - 0.68) / 0.16, 0.0, 1.0) * np.clip(1.0 - (np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])) * 5.0, 0.0, 1.0)
    skin_mask = np.clip((luma - 0.56) / 0.12, 0.0, 1.0) * np.clip((r - b - 0.03) * 6.0, 0.0, 1.0) * np.clip((z - 0.95) * 4.0, 0.0, 1.0)
    eye_red_mask = np.clip((r - g * 1.6) * 3.0, 0.0, 1.0) * np.clip((z - 1.32) * 8.0, 0.0, 1.0)
    dark_mask = np.clip((0.26 - luma) / 0.18, 0.0, 1.0)
    hair_mask = dark_mask * np.clip((z - 0.85) * 5.0, 0.0, 1.0)
    shoe_mask = dark_mask * np.clip((0.25 - z) * 10.0, 0.0, 1.0)

    # Protect fine details (eyes, eyelashes, sharp lace borders) from bilateral smoothing
    gray_u8 = cv2.cvtColor(alb, cv2.COLOR_RGB2GRAY)
    grad_x = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.clip(np.hypot(grad_x, grad_y) / 110.0, 0.0, 1.0)
    protect = np.clip(np.maximum(edge, eye_red_mask), 0.0, 1.0)
    protect = cv2.GaussianBlur(protect, (5, 5), 1.0)

    # 1. Polished Albedo: bilateral smooth flat areas, preserve sharp eyes/lace
    bgr = cv2.cvtColor(alb, cv2.COLOR_RGB2BGR)
    bgr_smooth = cv2.bilateralFilter(bgr, d=7, sigmaColor=24, sigmaSpace=10)
    alb_smooth = cv2.cvtColor(bgr_smooth, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    alb_pol = alb_smooth * (1.0 - protect[..., None]) + af * protect[..., None]

    # Subtle PVC studio color calibration (cleaner porcelain white blouse & warm skin)
    alb_pol[..., 0] = np.clip(alb_pol[..., 0] * 1.02 + skin_mask * 0.012, 0.0, 1.0)
    alb_pol[..., 1] = np.clip(alb_pol[..., 1] * 1.015 + white_mask * 0.015, 0.0, 1.0)
    alb_pol[..., 2] = np.clip(alb_pol[..., 2] * 1.015 + white_mask * 0.022, 0.0, 1.0)
    alb_pol_u8 = np.clip(alb_pol * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(alb_pol_u8, mode="RGB").save(OUT / "kuroneko_albedo_polished.jpg", quality=96, subsampling=0)
    print("Saved kuroneko_albedo_polished.jpg")

    # 2. True Dielectric PVC ORM (R=clean AO, G=crafted roughness, B=0.0 strictly!)
    ao_raw = orm[..., 0].astype(np.float32)
    ao_clean = cv2.GaussianBlur(ao_raw, (9, 9), 2.5)
    ao_out = np.clip(225.0 + (ao_clean / 255.0) * 30.0, 225, 255).astype(np.uint8)

    rough = np.full((SIZE, SIZE), 0.58, dtype=np.float32)  # satin-matte skirt/tights default
    rough = rough * (1.0 - white_mask) + 0.78 * white_mask  # soft matte white blouse/lace
    rough = rough * (1.0 - skin_mask) + 0.65 * skin_mask    # soft matte porcelain skin
    rough = rough * (1.0 - hair_mask) + 0.42 * hair_mask    # silky black-indigo hair
    rough = rough * (1.0 - shoe_mask) + 0.20 * shoe_mask    # glossy patent Mary Jane heels
    rough = rough * (1.0 - eye_red_mask) + 0.18 * eye_red_mask  # crisp eye catchlight sheen
    rough = cv2.GaussianBlur(rough, (9, 9), 2.4)
    rough_out = np.clip(rough * 255.0, 0, 255).astype(np.uint8)

    metal_out = np.zeros((SIZE, SIZE), dtype=np.uint8)  # 100% dielectric PVC
    orm_out = np.stack([ao_out, rough_out, metal_out], axis=-1)
    Image.fromarray(orm_out, mode="RGB").save(OUT / "kuroneko_orm_polished.png", optimize=True)
    print("Saved kuroneko_orm_polished.png")

    # 3. Porcelain-Smooth Lossless Normal Map (NO JPEG ringing!)
    n_bgr = cv2.cvtColor(nrm, cv2.COLOR_RGB2BGR)
    n_smooth = cv2.bilateralFilter(n_bgr, d=7, sigmaColor=22, sigmaSpace=8)
    n_smooth = cv2.GaussianBlur(n_smooth, (5, 5), 1.5)
    nf = cv2.cvtColor(n_smooth, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 * 2.0 - 1.0

    # Attenuate XY micro-grain aggressively on skin & blouse; keep subtle cloth/hair flow elsewhere
    strength = np.full((SIZE, SIZE), 0.28, dtype=np.float32)
    flat_smooth = np.clip(np.maximum(skin_mask, white_mask), 0.0, 1.0)
    strength = strength * (1.0 - flat_smooth) + 0.06 * flat_smooth
    nf[..., 0] *= strength
    nf[..., 1] *= strength
    nf[..., 2] = np.maximum(nf[..., 2], 0.25)
    length = np.linalg.norm(nf, axis=-1, keepdims=True)
    nf = nf / np.maximum(length, 1e-6)
    nrm_out = np.clip((nf * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(nrm_out, mode="RGB").save(OUT / "kuroneko_normal_polished.png", optimize=True)
    print("Saved kuroneko_normal_polished.png")


if __name__ == "__main__":
    main()
