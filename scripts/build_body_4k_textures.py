"""Build FULL 4096x4096 crisp body albedo, 4K micro-detail lossless normal, and 2K dielectric ORM."""

from pathlib import Path
import numpy as np
import cv2
from PIL import Image

RAW = Path(r"d:\Gemini\kuroneko_3d\blender\textures_tripo_raw")
OUT = Path(r"d:\Gemini\kuroneko_3d\blender\textures_hq")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading untouched 4096x4096 raw maps...")
    alb = np.asarray(Image.open(RAW / "raw_albedo.png").convert("RGB"), dtype=np.uint8)
    orm_4k = np.asarray(Image.open(RAW / "raw_orm.png").convert("RGB"), dtype=np.uint8)
    nrm_4k = np.asarray(Image.open(RAW / "raw_normal.png").convert("RGB"), dtype=np.uint8)
    z_2k = np.asarray(Image.open(RAW / "uv_z_mask.png").convert("L"), dtype=np.uint8)
    z_4k = cv2.resize(z_2k, (4096, 4096), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0 * 1.60

    af = alb.astype(np.float32) / 255.0
    r, g, b = af[..., 0], af[..., 1], af[..., 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    chroma = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])

    white_mask = np.clip((luma - 0.66) / 0.16, 0.0, 1.0) * np.clip(1.0 - chroma * 4.5, 0.0, 1.0)
    skin_mask = np.clip((luma - 0.56) / 0.12, 0.0, 1.0) * np.clip((r - b - 0.03) * 6.0, 0.0, 1.0) * np.clip((z_4k - 0.90) * 4.0, 0.0, 1.0)
    dark_mask = np.clip((0.26 - luma) / 0.18, 0.0, 1.0)
    hair_mask = dark_mask * np.clip((z_4k - 0.85) * 5.0, 0.0, 1.0)
    shoe_mask = dark_mask * np.clip((0.25 - z_4k) * 10.0, 0.0, 1.0)
    lavender_mask = np.clip((b - g) * 4.5, 0.0, 1.0) * np.clip((luma - 0.18) * 4.0, 0.0, 1.0) * np.clip((0.66 - luma) * 3.0, 0.0, 1.0)

    # 1. FULL 4096x4096 Edge-Aware Crisp Body Albedo (airbrushed PVC paint finish!)
    print("Building 4096x4096 crisp body albedo...")
    bgr = cv2.cvtColor(alb, cv2.COLOR_RGB2BGR)
    # Very tight bilateral denoise only kills flat JPEG noise, keeps full 4K edges razor crisp
    bgr_clean = cv2.bilateralFilter(bgr, d=5, sigmaColor=14, sigmaSpace=6)
    cf = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Multi-scale unsharp mask on high-contrast strap/lace/fold edges
    blur_fine = cv2.GaussianBlur(cf, (0, 0), 1.1)
    blur_mid = cv2.GaussianBlur(cf, (0, 0), 2.8)
    edge_gray = cv2.cvtColor(alb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(edge_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(edge_gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_w = np.clip(np.hypot(gx, gy) / 90.0, 0.0, 1.0)[..., None]

    sharp = cf + (cf - blur_fine) * (0.95 * edge_w + 0.25) + (cf - blur_mid) * (0.45 * edge_w)
    sharp = np.clip(sharp, 0.0, 1.0)

    # Color purification to match crisp reference photos
    # Clean pure porcelain white blouse & scalloped lace
    sharp[..., 0] = np.clip(sharp[..., 0] + white_mask * 0.028 + skin_mask * 0.012, 0.0, 1.0)
    sharp[..., 1] = np.clip(sharp[..., 1] + white_mask * 0.030, 0.0, 1.0)
    sharp[..., 2] = np.clip(sharp[..., 2] + white_mask * 0.038 + lavender_mask * 0.028, 0.0, 1.0)
    # Deepen dark navy straps/skirt slightly for crisp contrast against white blouse
    sharp *= (1.0 - 0.08 * dark_mask[..., None])

    alb_4k_out = np.clip(sharp * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(alb_4k_out, mode="RGB").save(OUT / "kuroneko_body_albedo_4k.jpg", quality=95, subsampling=0)
    print("Saved kuroneko_body_albedo_4k.jpg")

    # 2. 2048x2048 True Dielectric PVC Body ORM (R=clean AO, G=roughness, B=0)
    print("Building 2048x2048 dielectric body ORM...")
    orm_2k = cv2.resize(orm_4k, (2048, 2048), interpolation=cv2.INTER_AREA)
    ao_clean = cv2.GaussianBlur(orm_2k[..., 0].astype(np.float32), (7, 7), 2.0)
    ao_out = np.clip(228.0 + (ao_clean / 255.0) * 27.0, 228, 255).astype(np.uint8)

    wm_2 = cv2.resize(white_mask, (2048, 2048), interpolation=cv2.INTER_AREA)
    sm_2 = cv2.resize(skin_mask, (2048, 2048), interpolation=cv2.INTER_AREA)
    hm_2 = cv2.resize(hair_mask, (2048, 2048), interpolation=cv2.INTER_AREA)
    sh_2 = cv2.resize(shoe_mask, (2048, 2048), interpolation=cv2.INTER_AREA)
    dm_2 = cv2.resize(dark_mask, (2048, 2048), interpolation=cv2.INTER_AREA)

    rough = np.full((2048, 2048), 0.54, dtype=np.float32)    # satin navy/lavender skirt
    rough = rough * (1.0 - dm_2 * 0.4) + 0.48 * (dm_2 * 0.4)  # satin tights
    rough = rough * (1.0 - wm_2) + 0.78 * wm_2              # matte white blouse & lace
    rough = rough * (1.0 - sm_2) + 0.64 * sm_2              # matte porcelain hands/neck
    rough = rough * (1.0 - hm_2) + 0.38 * hm_2              # silky blue-black hair
    rough = rough * (1.0 - sh_2) + 0.14 * sh_2              # high-gloss patent Mary Jane shoes!
    rough = cv2.GaussianBlur(rough, (7, 7), 1.8)
    rough_out = np.clip(rough * 255.0, 0, 255).astype(np.uint8)
    metal_out = np.zeros((2048, 2048), dtype=np.uint8)
    Image.fromarray(np.stack([ao_out, rough_out, metal_out], axis=-1), mode="RGB").save(OUT / "kuroneko_body_orm_2k.png", optimize=True)
    print("Saved kuroneko_body_orm_2k.png")

    # 3. 2048x2048 Lossless Tactile Micro-Detail Normal Map (zero marching-cubes grain + subtle satin weave!)
    print("Building 2048x2048 tactile lossless body normal map...")
    nrm_2k = cv2.resize(nrm_4k, (2048, 2048), interpolation=cv2.INTER_AREA)
    n_bgr = cv2.cvtColor(nrm_2k, cv2.COLOR_RGB2BGR)
    n_s = cv2.bilateralFilter(n_bgr, d=5, sigmaColor=20, sigmaSpace=6)
    n_s = cv2.GaussianBlur(n_s, (3, 3), 1.1)
    nf = cv2.cvtColor(n_s, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 * 2.0 - 1.0

    # Attenuate grain strongly on hands/skin (0.04), preserve crisp cloth/hair folds (0.26)
    n_str = np.full((2048, 2048), 0.26, dtype=np.float32)
    n_str = n_str * (1.0 - sm_2) + 0.04 * sm_2
    nf[..., 0] *= n_str
    nf[..., 1] *= n_str

    # Subtle satin fabric micro-weave on white blouse & skirt (zero on hands/skin/shoes)
    cloth_mask = np.clip(1.0 - sm_2 - sh_2, 0.0, 1.0)
    yy, xx = np.mgrid[0:2048, 0:2048]
    weave_x = np.sin(xx * (2.0 * np.pi / 8.0)) * np.cos(yy * (2.0 * np.pi / 16.0)) * 0.018
    weave_y = np.sin(yy * (2.0 * np.pi / 8.0)) * np.cos(xx * (2.0 * np.pi / 16.0)) * 0.018
    nf[..., 0] += weave_x * cloth_mask
    nf[..., 1] += weave_y * cloth_mask
    nf[..., 2] = np.maximum(nf[..., 2], 0.30)
    nf /= np.maximum(np.linalg.norm(nf, axis=-1, keepdims=True), 1e-6)
    nrm_out = np.clip((nf * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(nrm_out, mode="RGB").save(OUT / "kuroneko_body_normal_2k.png", optimize=True)
    print("Saved kuroneko_body_normal_2k.png")
    print("DONE building 4K/2K body textures!")


if __name__ == "__main__":
    main()
