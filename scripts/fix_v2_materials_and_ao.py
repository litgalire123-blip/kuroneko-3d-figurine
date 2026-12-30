"""
Kuroneko 3D Figurine - v2.1 Hotfix Pipeline
Fixes two issues discovered during v2 audit:
  1. Repacks real baked 2K Cycles AO maps (kuroneko_body_orm_2k.png & kuroneko_face_orm_2k.png)
     from blender/textures_hq/ by removing stale packed buffers before reloading and re-packing.
  2. Eliminates KHR_materials_sheen=[1,1,1] white fog/chalk washout in glTF/Three.js:
     - Disables sheen on Mat_Body_4K, Mat_Face, and Mat_Pedestal_Indigo
     - Sets deep crimson Sheen Tint on Mat_Crimson_Rose so velvet highlights stay rich crimson
  3. Adds clean 35-degree sharp edge split on the 4 pedestal meshes so flat caps stay crisp
     while cylindrical rims remain smooth.
  4. Saves .blend, re-exports web/assets/kuroneko_refined.glb, and syncs local model-data.js.
"""

import base64
import math
from pathlib import Path

import bmesh
import bpy
import numpy as np

ROOT = Path(r"D:\Gemini\kuroneko_3d")
BLEND_PATH = ROOT / "blender" / "kuroneko_refined.blend"
HQ_DIR = ROOT / "blender" / "textures_hq"
WEB_DIR = ROOT / "web" / "assets"
GLB_PATH = WEB_DIR / "kuroneko_refined.glb"
JS_PATH = WEB_DIR / "model-data.js"

EXPORT_OBJECTS = [
    "Kuroneko_Figurine",
    "Detail_Collar_Rose",
    "Detail_Head_Rose",
    "Pedestal_Base",
    "Pedestal_Gold_Ring",
    "Pedestal_Medallion",
    "Pedestal_Lavender_Ring",
]


def repack_baked_orm_maps():
    print("\n=== 1. REPACKING BAKED 2K CYCLES AO ORM MAPS ===")
    for name in ("kuroneko_body_orm_2k.png", "kuroneko_face_orm_2k.png"):
        disk_path = HQ_DIR / name
        if not disk_path.exists():
            raise FileNotFoundError(f"Expected baked ORM map not found on disk: {disk_path}")

        img = bpy.data.images.get(name)
        if img is None:
            raise KeyError(f"Image datablock not found in .blend: {name}")

        # Remove stale internal packed buffer WITHOUT overwriting the updated disk file
        if img.packed_file is not None:
            img.unpack(method='REMOVE')

        img.filepath = str(disk_path)
        img.reload()
        img.colorspace_settings.name = 'Non-Color'
        img.pack()

        w, h = img.size
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        r = px.reshape((h, w, 4))[:, :, 0]
        print(
            f"  Repacked {name}: size=({w}x{h}), packed={len(img.packed_file.data):,} B, "
            f"AO R-channel min={r.min():.3f}, mean={r.mean():.3f}, max={r.max():.3f}"
        )


def fix_material_sheen_and_pbr():
    print("\n=== 2. FIXING KHR_MATERIALS_SHEEN & PBR PARAMETERS ===")

    def get_bsdf(mat_name):
        mat = bpy.data.materials.get(mat_name)
        if not mat or not mat.node_tree:
            return None
        return next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)

    # PVC figurine body & face: disable sheen completely so black hair / navy skirt / skin stay crisp
    bsdf_body = get_bsdf("Mat_Body_4K")
    if bsdf_body:
        if "Sheen Weight" in bsdf_body.inputs:
            bsdf_body.inputs["Sheen Weight"].default_value = 0.0
        if "Specular IOR Level" in bsdf_body.inputs:
            bsdf_body.inputs["Specular IOR Level"].default_value = 0.42
        print("  Mat_Body_4K: Sheen Weight -> 0.0, Specular IOR Level -> 0.42")

    bsdf_face = get_bsdf("Mat_Face")
    if bsdf_face:
        if "Sheen Weight" in bsdf_face.inputs:
            bsdf_face.inputs["Sheen Weight"].default_value = 0.0
        if "Specular IOR Level" in bsdf_face.inputs:
            bsdf_face.inputs["Specular IOR Level"].default_value = 0.38
        if "Subsurface Weight" in bsdf_face.inputs:
            bsdf_face.inputs["Subsurface Weight"].default_value = 0.04
        print("  Mat_Face: Sheen Weight -> 0.0, Specular IOR Level -> 0.38")

    # Crimson velvet roses: use deep crimson sheen tint instead of pure white
    bsdf_rose = get_bsdf("Mat_Crimson_Rose")
    if bsdf_rose:
        if "Sheen Weight" in bsdf_rose.inputs:
            bsdf_rose.inputs["Sheen Weight"].default_value = 0.30
        if "Sheen Roughness" in bsdf_rose.inputs:
            bsdf_rose.inputs["Sheen Roughness"].default_value = 0.55
        if "Sheen Tint" in bsdf_rose.inputs:
            bsdf_rose.inputs["Sheen Tint"].default_value = (0.28, 0.025, 0.055, 1.0)
        if "Specular IOR Level" in bsdf_rose.inputs:
            bsdf_rose.inputs["Specular IOR Level"].default_value = 0.32
        print("  Mat_Crimson_Rose: Sheen Weight -> 0.30, Sheen Tint -> deep crimson (0.28, 0.025, 0.055)")

    # Pedestal indigo medallion: disable white sheen washout, keep sleek dark satin-lacquer indigo
    bsdf_indigo = get_bsdf("Mat_Pedestal_Indigo")
    if bsdf_indigo:
        if "Sheen Weight" in bsdf_indigo.inputs:
            bsdf_indigo.inputs["Sheen Weight"].default_value = 0.0
        if "Roughness" in bsdf_indigo.inputs:
            bsdf_indigo.inputs["Roughness"].default_value = 0.40
        if "Metallic" in bsdf_indigo.inputs:
            bsdf_indigo.inputs["Metallic"].default_value = 0.05
        if "Coat Weight" in bsdf_indigo.inputs:
            bsdf_indigo.inputs["Coat Weight"].default_value = 0.22
        if "Coat Roughness" in bsdf_indigo.inputs:
            bsdf_indigo.inputs["Coat Roughness"].default_value = 0.18
        print("  Mat_Pedestal_Indigo: Sheen Weight -> 0.0, Roughness -> 0.40, Coat -> 0.22")


def sharpen_pedestal_edges():
    print("\n=== 3. APPLYING 35-DEGREE SHARP EDGE SPLIT TO PEDESTAL ===")
    ped_names = [
        "Pedestal_Base",
        "Pedestal_Gold_Ring",
        "Pedestal_Medallion",
        "Pedestal_Lavender_Ring",
    ]
    angle_rad = math.radians(35.0)
    for name in ped_names:
        obj = bpy.data.objects.get(name)
        if not obj or obj.type != 'MESH':
            continue
        me = obj.data
        bm = bmesh.new()
        bm.from_mesh(me)
        sharp_count = 0
        for e in bm.edges:
            if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > angle_rad:
                e.smooth = False
                sharp_count += 1
            else:
                e.smooth = True
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        me.update()

        mod = obj.modifiers.get("SharpEdgeSplit")
        if mod is None:
            mod = obj.modifiers.new(name="SharpEdgeSplit", type='EDGE_SPLIT')
        mod.use_edge_angle = True
        mod.split_angle = angle_rad
        mod.use_edge_sharp = True
        print(f"  {name}: marked {sharp_count} sharp edges + EdgeSplit(35 deg)")


def save_and_export():
    print("\n=== 4. SAVING .BLEND & EXPORTING .GLB / MODEL-DATA.JS ===")
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    print(f"  Saved {BLEND_PATH} ({BLEND_PATH.stat().st_size:,} bytes)")

    bpy.ops.object.select_all(action='DESELECT')
    selected = []
    for name in EXPORT_OBJECTS:
        obj = bpy.data.objects.get(name)
        if obj:
            obj.hide_viewport = False
            obj.select_set(True)
            selected.append(name)

    bpy.ops.export_scene.gltf(
        filepath=str(GLB_PATH),
        export_format='GLB',
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials='EXPORT',
        export_image_format='AUTO',
    )
    glb_bytes = GLB_PATH.read_bytes()
    print(f"  Exported {GLB_PATH} ({len(glb_bytes):,} bytes / {len(glb_bytes)/1048576:.2f} MB)")

    if JS_PATH.exists():
        b64 = base64.b64encode(glb_bytes)
        JS_PATH.write_bytes(b'window.KURONEKO_GLB_BASE64="' + b64 + b'";\n')
        print(f"  Synced {JS_PATH} ({JS_PATH.stat().st_size:,} bytes)")


def main():
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    repack_baked_orm_maps()
    fix_material_sheen_and_pbr()
    sharpen_pedestal_edges()
    save_and_export()
    print("\nV2.1 HOTFIX COMPLETE!")


if __name__ == "__main__":
    main()
