"""Sub-pixel align generated 2K anime face UV texture onto face_bake_raw.png and build face ORM."""

from pathlib import Path
import numpy as np
import cv2
from PIL import Image

HQ = Path(r"d:\Gemini\kuroneko_3d\blender\textures_hq")
SIZE = 2048


def find_crimson_eyes_and_mouth(img_rgb: np.ndarray, is_bake: bool = False):
    af = img_rgb.astype(np.float32) / 255.0
    r, g, b = af[..., 0], af[..., 1], af[..., 2]
    h, w = r.shape
    red = (r > 0.25) & (r > g * 1.45) & (r > b * 1.35)
    if is_bake:
        # Mask out black outside bake canvas
        red &= ((r + g + b) > 0.2)

    def centroid(mask_slice, x0, y0):
        ys, xs = np.nonzero(mask_slice)
        if len(xs) < 40:
            return None
        return np.array([x0 + xs.mean(), y0 + ys.mean()], dtype=np.float32)

    left_eye = centroid(red[int(h*0.28):int(h*0.58), int(w*0.08):int(w*0.48)], int(w*0.08), int(h*0.28))
    right_eye = centroid(red[int(h*0.26):int(h*0.56), int(w*0.50):int(w*0.90)], int(w*0.50), int(h*0.26))
    mouth = centroid(red[int(h*0.62):int(h*0.84), int(w*0.30):int(w*0.72)], int(w*0.30), int(h*0.62))
    return left_eye, right_eye, mouth


def main():
    bake = np.asarray(Image.open(HQ / "face_bake_raw.png").convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS), dtype=np.uint8)
    gen_path = HQ / "face_gen_raw.png"
    gen = np.asarray(Image.open(gen_path).convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS), dtype=np.uint8)

    # Sample clean porcelain cheek skin color median from bake
    bf = bake.astype(np.float32) / 255.0
    skin_sample = bf[int(SIZE*0.52):int(SIZE*0.66), int(SIZE*0.38):int(SIZE*0.62)]
    luma_s = 0.2126*skin_sample[...,0] + 0.7152*skin_sample[...,1] + 0.0722*skin_sample[...,2]
    valid = skin_sample[luma_s > 0.45]
    target_skin = np.median(valid, axis=0) if len(valid) > 100 else np.array([0.89, 0.79, 0.73], dtype=np.float32)
    print("Target porcelain skin RGB:", np.round(target_skin * 255).astype(int))

    l_b, r_b, m_b = find_crimson_eyes_and_mouth(bake, is_bake=True)
    l_g, r_g, m_g = find_crimson_eyes_and_mouth(gen, is_bake=False)
    print("Bake landmarks:", l_b, r_b, m_b)
    print("Gen  landmarks:", l_g, r_g, m_g)

    if l_b is not None and r_b is not None and l_g is not None and r_g is not None:
        if m_b is not None and m_g is not None:
            src_pts = np.vstack([l_g, r_g, m_g])
            dst_pts = np.vstack([l_b, r_b, m_b])
            M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts)
        else:
            src_pts = np.vstack([l_g, r_g])
            dst_pts = np.vstack([l_b, r_b])
            M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts)
        border_val = tuple(int(c) for c in np.round(target_skin * 255))
        aligned = cv2.warpAffine(gen, M, (SIZE, SIZE), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=border_val)
        print("Applied sub-pixel similarity alignment!")
    else:
        print("WARNING: Fallback without landmark warp (landmarks missing)")
        aligned = gen.copy()

    # Color-match outer skin tone softly to Kuroneko's neck/cheek skin so ZERO seam shows
    af = aligned.astype(np.float32) / 255.0
    g_skin_patch = af[int(SIZE*0.54):int(SIZE*0.64), int(SIZE*0.40):int(SIZE*0.60)]
    g_med = np.median(g_skin_patch.reshape(-1, 3), axis=0)
    gain = np.clip(target_skin / np.maximum(g_med, 0.2), 0.85, 1.15)
    print("Skin color match gain:", np.round(gain, 3))
    af = np.clip(af * gain[None, None, :], 0.0, 1.0)

    # Smooth feather outer edge perimeter (keep core eyes/nose/mouth 100% crisp) to exact skin tone
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    nx = (xx / SIZE - 0.5) / 0.44
    ny = (yy / SIZE - 0.54) / 0.42
    rad = np.sqrt(nx * nx + ny * ny)
    edge_blend = np.clip((rad - 0.82) / 0.24, 0.0, 1.0)[..., None]
    edge_blend = cv2.GaussianBlur(edge_blend, (31, 31), 8.0)[..., None] if edge_blend.ndim == 3 else edge_blend
    final_rgb = af * (1.0 - edge_blend) + target_skin[None, None, :] * edge_blend
    final_u8 = np.clip(final_rgb * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(final_u8, mode="RGB").save(HQ / "kuroneko_face_albedo_2k.png", optimize=True)
    print("Saved kuroneko_face_albedo_2k.png")

    # Build dedicated Face ORM (R=255, B=0 dielectric, G=0.62 skin / 0.38 lips / 0.12 glossy enamel eyes!)
    fr, fg, fb = final_rgb[..., 0], final_rgb[..., 1], final_rgb[..., 2]
    fluma = 0.2126*fr + 0.7152*fg + 0.0722*fb
    eye_band = (yy > SIZE * 0.24) & (yy < SIZE * 0.60)
    mouth_band = (yy > SIZE * 0.62) & (yy < SIZE * 0.86)
    eye_red = np.clip((fr - fg * 1.45) * 3.0, 0.0, 1.0) * eye_band
    eye_dark = np.clip((0.35 - fluma) * 3.0, 0.0, 1.0) * eye_band
    eye_gloss = np.clip(np.maximum(eye_red, eye_dark * 0.7), 0.0, 1.0)
    lip_mask = np.clip((fr - fg * 1.25) * 3.0, 0.0, 1.0) * mouth_band

    rough = np.full((SIZE, SIZE), 0.62, dtype=np.float32)
    rough = rough * (1.0 - lip_mask) + 0.38 * lip_mask
    rough = rough * (1.0 - eye_gloss) + 0.12 * eye_gloss
    rough = cv2.GaussianBlur(rough, (7, 7), 1.6)
    orm_out = np.stack([
        np.full((SIZE, SIZE), 255, dtype=np.uint8),
        np.clip(rough * 255.0, 0, 255).astype(np.uint8),
        np.zeros((SIZE, SIZE), dtype=np.uint8),
    ], axis=-1)
    Image.fromarray(orm_out, mode="RGB").save(HQ / "kuroneko_face_orm_2k.png", optimize=True)
    print("Saved kuroneko_face_orm_2k.png")

    # Side-by-side + 50% overlay alignment verification image
    overlay = cv2.addWeighted(bake, 0.45, final_u8, 0.55, 0)
    check = np.hstack([cv2.resize(bake, (512, 512)), cv2.resize(final_u8, (512, 512)), cv2.resize(overlay, (512, 512))])
    Image.fromarray(check, mode="RGB").save(HQ / "face_align_check.jpg", quality=92)
    print("Saved face_align_check.jpg")


if __name__ == "__main__":
    main()
