"""
Kuroneko (Gokou Ruri) 3D Figurine - Detail Inspection & Polish Pipeline (v2)
Refines:
  1. Welds 500 UV-split islands into 1 connected mesh (preserving loop UVs & Mat_Face)
  2. Smooths 729 AI-mesh folded micro-spikes (>126 deg) outside Mat_Face + recomputes clean normals
  3. Bakes real Cycles Ambient Occlusion (2K) into kuroneko_body_orm_2k.png & kuroneko_face_orm_2k.png
     and wires glTF Material Output Occlusion for both Blender & Three.js/glTF viewers
  4. Calibrates Detail_Head_Rose & Detail_Collar_Rose scale/placement against 5-view refs,
     unwraps UVs, bakes 1K velvet crimson gradient + petal AO texture & velvet PBR shader
  5. Rebuilds Pedestal N-gon caps into clean beveled quad/tri geometry with UVs & refined PBR materials
  6. Cleans up Temp_Head_Focus empty, packs all textures, saves .blend, exports .glb & updates model-data.js
"""

import base64
import math
import shutil
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(r"D:\Gemini\kuroneko_3d")
BLEND_PATH = ROOT / "blender" / "kuroneko_refined.blend"
BACKUP_PATH = ROOT / "blender" / "kuroneko_refined_backup_pre_polish.blend"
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


def backup_blend():
    if not BACKUP_PATH.exists():
        shutil.copy2(BLEND_PATH, BACKUP_PATH)
        print(f"[Backup] Saved backup to {BACKUP_PATH}")
    else:
        print(f"[Backup] Backup already exists at {BACKUP_PATH}")


def refine_figurine_mesh(fig):
    print("\n=== 1. REFINING KURONEKO_FIGURINE MESH ===")
    me = fig.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    orig_verts = len(bm.verts)
    orig_boundary = sum(1 for e in bm.edges if e.is_boundary)
    orig_wire = sum(1 for e in bm.edges if e.is_wire)

    # 1a. Weld coincident UV-split vertices (preserves loop UVs in Blender bmesh!)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-4)

    # 1b. Remove stray wire edges and loose vertices
    wire_edges = [e for e in bm.edges if e.is_wire]
    if wire_edges:
        bmesh.ops.delete(bm, geom=wire_edges, context='EDGES')
    loose_verts = [v for v in bm.verts if len(v.link_edges) == 0]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context='VERTS')

    bm.normal_update()

    # 1c. Identify vertices belonging to Mat_Face (index 1) so we NEVER distort facial pad-printing
    face_verts = set()
    for f in bm.faces:
        if f.material_index == 1:
            for v in f.verts:
                face_verts.add(v)

    # 1d. Targeted micro-spike smoothing: only vertices touching severely folded edges (>126 deg)
    #     outside Mat_Face and not on mesh boundaries
    spike_verts = set()
    for e in bm.edges:
        if len(e.link_faces) == 2 and not e.is_boundary:
            ang = e.calc_face_angle(0.0)
            if ang > 2.2:  # > 126 degrees
                for v in e.verts:
                    if v not in face_verts and not v.is_boundary:
                        spike_verts.add(v)

    print(f"  Targeted spike vertices to relax: {len(spike_verts)}")
    # Two gentle Taubin-like / Laplacian relaxation passes on spike vertices only
    for _ in range(2):
        new_pos = {}
        for v in spike_verts:
            nbrs = [e.other_vert(v).co for e in v.link_edges]
            if nbrs:
                avg = sum(nbrs, Vector((0, 0, 0))) / len(nbrs)
                new_pos[v] = v.co.lerp(avg, 0.35)
        for v, pos in new_pos.items():
            v.co = pos

    bm.normal_update()

    after_verts = len(bm.verts)
    after_boundary = sum(1 for e in bm.edges if e.is_boundary)
    after_wire = sum(1 for e in bm.edges if e.is_wire)
    after_folded = sum(1 for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > 2.2)

    bm.to_mesh(me)
    bm.free()

    # Clear stale split custom normals from pre-welded Tripo mesh & set clean smooth shading
    if me.has_custom_normals:
        try:
            bpy.context.view_layer.objects.active = fig
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
        except Exception as exc:
            print(f"  Note clearing custom normals: {exc}")

    for p in me.polygons:
        p.use_smooth = True
    me.update()

    print(f"  Verts: {orig_verts} -> {after_verts} (welded {orig_verts - after_verts})")
    print(f"  Boundary edges: {orig_boundary} -> {after_boundary} | Wire edges: {orig_wire} -> {after_wire}")
    print(f"  Remaining folded edges (>126 deg): {after_folded}")


def ensure_gltf_ao_node(mat, orm_sep_node):
    """Create or reuse glTF Material Output node and link SeparateColor.Red -> Occlusion."""
    nt = mat.node_tree
    # Standard glTF 2.0 Blender exporter recognizes a NodeGroup named "glTF Material Output"
    # with an input socket named "Occlusion".
    ng = bpy.data.node_groups.get("glTF Material Output")
    if ng is None:
        ng = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        ng.interface.new_socket(name="Occlusion", in_out='INPUT', socket_type='NodeSocketFloat')

    gltf_node = next((n for n in nt.nodes if n.type == 'GROUP' and n.node_tree == ng), None)
    if gltf_node is None:
        gltf_node = nt.nodes.new('ShaderNodeGroup')
        gltf_node.node_tree = ng
        gltf_node.name = "glTF Material Output"
        gltf_node.location = (300, -250)

    # Link Separate Color.Red -> glTF Material Output.Occlusion
    red_out = orm_sep_node.outputs.get("Red") or orm_sep_node.outputs[0]
    occ_in = gltf_node.inputs.get("Occlusion") or gltf_node.inputs[0]
    nt.links.new(red_out, occ_in)


def bake_ao_into_orm(fig):
    print("\n=== 2. BAKING REAL CYCLES AMBIENT OCCLUSION INTO ORM MAPS ===")
    scene = bpy.context.scene
    orig_engine = scene.render.engine
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 24
    scene.cycles.use_denoising = False
    scene.world.light_settings.distance = 0.22 if hasattr(scene.world, "light_settings") else 0.22

    # Temporarily hide roses & pedestal? Keep roses & pedestal visible so contact shadows bake naturally!
    # Create temporary 2K AO bake target images
    ao_body_img = bpy.data.images.new("Temp_AO_Body_2K", width=2048, height=2048, alpha=False)
    ao_face_img = bpy.data.images.new("Temp_AO_Face_2K", width=2048, height=2048, alpha=False)

    mat_body = bpy.data.materials["Mat_Body_4K"]
    mat_face = bpy.data.materials["Mat_Face"]

    # Add active unlinked Image Texture node in each material for Cycles AO bake
    temp_nodes = []
    for mat, img in [(mat_body, ao_body_img), (mat_face, ao_face_img)]:
        nt = mat.node_tree
        for n in nt.nodes:
            n.select = False
        tn = nt.nodes.new('ShaderNodeTexImage')
        tn.image = img
        tn.select = True
        nt.nodes.active = tn
        temp_nodes.append((nt, tn))

    bpy.ops.object.select_all(action='DESELECT')
    fig.select_set(True)
    bpy.context.view_layer.objects.active = fig

    scene.render.bake.margin = 8
    scene.render.bake.use_clear = True
    bpy.ops.object.bake(type='AO')
    print("  Cycles AO bake complete (24 samples, 2048x2048).")

    # Remove temporary bake nodes
    for nt, tn in temp_nodes:
        nt.nodes.remove(tn)

    # Merge baked AO into R channel of kuroneko_body_orm_2k.png & kuroneko_face_orm_2k.png
    def merge_ao(orm_img_name, ao_img, save_path, ao_floor, ao_gamma):
        orm_img = bpy.data.images[orm_img_name]
        w, h = orm_img.size
        orm_px = np.empty(w * h * 4, dtype=np.float32)
        orm_img.pixels.foreach_get(orm_px)
        orm_px = orm_px.reshape((h, w, 4))

        ao_px = np.empty(w * h * 4, dtype=np.float32)
        ao_img.pixels.foreach_get(ao_px)
        ao_px = ao_px.reshape((h, w, 4))[:, :, 0]

        # Shape AO so crevices have rich depth without turning midtones muddy
        ao_shaped = np.clip(ao_px, 0.0, 1.0) ** ao_gamma
        ao_shaped = ao_floor + (1.0 - ao_floor) * ao_shaped
        orm_px[:, :, 0] = np.clip(ao_shaped, 0.0, 1.0)
        orm_px[:, :, 3] = 1.0

        orm_img.pixels.foreach_set(orm_px.ravel())
        orm_img.filepath_raw = str(save_path)
        orm_img.file_format = 'PNG'
        orm_img.save()
        if orm_img.packed_file is not None:
            orm_img.unpack(method='REMOVE')
        orm_img.filepath = str(save_path)
        orm_img.reload()
        orm_img.colorspace_settings.name = 'Non-Color'
        orm_img.pack()
        print(f"  Updated & repacked {orm_img_name}: AO min={ao_shaped.min():.3f}, mean={ao_shaped.mean():.3f}, p10={np.percentile(ao_shaped, 10):.3f}")

    merge_ao("kuroneko_body_orm_2k.png", ao_body_img, HQ_DIR / "kuroneko_body_orm_2k.png", ao_floor=0.38, ao_gamma=1.15)
    merge_ao("kuroneko_face_orm_2k.png", ao_face_img, HQ_DIR / "kuroneko_face_orm_2k.png", ao_floor=0.72, ao_gamma=0.90)

    bpy.data.images.remove(ao_body_img)
    bpy.data.images.remove(ao_face_img)

    # Wire glTF Material Output Occlusion + fine-tune PBR Principled BSDF parameters
    # Note: keep Sheen Weight = 0.0 on PVC figurine materials so Blender's glTF exporter
    # does not emit KHR_materials_sheen with white [1,1,1] grazing haze.
    for mat_name, spec_val, sheen_val, sss_val, norm_str in [
        ("Mat_Body_4K", 0.42, 0.0, 0.0, 0.90),
        ("Mat_Face", 0.38, 0.0, 0.04, None),
    ]:
        mat = bpy.data.materials[mat_name]
        nt = mat.node_tree
        sep = next((n for n in nt.nodes if n.type == 'SEPARATE_COLOR'), None)
        if sep:
            ensure_gltf_ao_node(mat, sep)
        bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf:
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = spec_val
            if "Sheen Weight" in bsdf.inputs:
                bsdf.inputs["Sheen Weight"].default_value = sheen_val
            if "Subsurface Weight" in bsdf.inputs:
                bsdf.inputs["Subsurface Weight"].default_value = sss_val
            if sss_val > 0 and "Subsurface Scale" in bsdf.inputs:
                bsdf.inputs["Subsurface Scale"].default_value = 0.004
        if norm_str is not None:
            nmap = next((n for n in nt.nodes if n.type == 'NORMAL_MAP'), None)
            if nmap:
                nmap.inputs["Strength"].default_value = norm_str

    scene.render.engine = orig_engine


def refine_roses():
    print("\n=== 3. REFINING 3D VELVET ROSES (SCALE, PLACEMENT, UVs, VELVET GRADIENT TEXTURE) ===")
    # Calibrate rose scale & placement to match 5-view reference proportions
    # Head rose was slightly oversized and poked out on 04_back_left; tuck gently forward & scale down
    head_rose = bpy.data.objects.get("Detail_Head_Rose")
    collar_rose = bpy.data.objects.get("Detail_Collar_Rose")

    if head_rose:
        head_rose.scale = (0.74, 0.74, 0.74)
        # Move slightly forward (-Y) and slightly inward (-X) so it nestles into the headdress cleanly
        head_rose.location = (0.036, -0.017, 1.544)
        print(f"  Calibrated Detail_Head_Rose: loc={tuple(round(x,4) for x in head_rose.location)}, scale={tuple(head_rose.scale)}")

    if collar_rose:
        collar_rose.scale = (0.72, 0.72, 0.72)
        collar_rose.location = (-0.0354, -0.0685, 1.2784)
        print(f"  Calibrated Detail_Collar_Rose: loc={tuple(round(x,4) for x in collar_rose.location)}, scale={tuple(collar_rose.scale)}")

    # Generate radial UV map on each rose (U = angle around center, V = radial distance from rose core 0..1)
    # This gives a physically authentic inner-to-outer velvet crimson petal gradient!
    for rose in [head_rose, collar_rose]:
        if not rose:
            continue
        me = rose.data
        bm = bmesh.new()
        bm.from_mesh(me)
        uv_layer = bm.loops.layers.uv.verify()

        # Find local center & max radius
        coords = np.array([v.co[:] for v in bm.verts], dtype=np.float32)
        center = coords.mean(axis=0)
        rel = coords - center
        radii = np.linalg.norm(rel, axis=1)
        max_r = max(float(radii.max()), 1e-5)

        for f in bm.faces:
            for loop in f.loops:
                p = loop.vert.co - Vector(center)
                r_norm = min(1.0, p.length / max_r)
                ang = (math.atan2(p.y, p.x) / (2.0 * math.pi)) % 1.0
                loop[uv_layer].uv = (ang, r_norm)

        bm.normal_update()
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = True
        me.update()

    # Synthesize 1024x1024 Velvet Crimson Rose Albedo + ORM textures
    sz = 1024
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    u = xx / sz          # angle 0..1
    v = yy / sz          # radius 0 (inner core) -> 1 (outer petal tips)

    # Organic petal vein & velvet micro-grain
    vein = 0.5 + 0.5 * np.sin(u * 2.0 * math.pi * 24.0 + np.sin(v * 12.0) * 0.4)
    micro = 0.5 + 0.5 * np.sin(u * 2.0 * math.pi * 96.0) * np.cos(v * 80.0)

    # Deep dark burgundy core -> rich reference crimson velvet mid/outer -> slightly brighter silky rim
    t = np.clip(v ** 0.85, 0.0, 1.0)
    core_col = np.array([0.11, 0.006, 0.014], dtype=np.float32)
    mid_col = np.array([0.44, 0.032, 0.062], dtype=np.float32)
    tip_col = np.array([0.56, 0.068, 0.115], dtype=np.float32)

    albedo = np.where(
        t[..., None] < 0.65,
        core_col + (mid_col - core_col) * (t[..., None] / 0.65),
        mid_col + (tip_col - mid_col) * ((t[..., None] - 0.65) / 0.35),
    )
    # Subtle petal vein modulation (+/- 6%)
    albedo *= (0.94 + 0.08 * vein[..., None] + 0.03 * micro[..., None])
    albedo = np.clip(albedo, 0.0, 1.0)

    # ORM: R=AO (dark inner rose core 0.32 -> bright outer petals 0.98), G=Roughness (0.50 -> 0.68 velvet), B=0
    ao = np.clip(0.32 + 0.66 * (v ** 0.7), 0.0, 1.0)
    rough = np.clip(0.48 + 0.20 * v + 0.04 * (1.0 - vein), 0.0, 1.0)
    metal = np.zeros_like(ao)

    def save_tex(name, rgb_arr, path, colorspace):
        img = bpy.data.images.get(name)
        if img is not None:
            bpy.data.images.remove(img)
        img = bpy.data.images.new(name, width=sz, height=sz, alpha=False)
        rgba = np.ones((sz, sz, 4), dtype=np.float32)
        rgba[:, :, :3] = rgb_arr
        img.pixels.foreach_set(rgba.ravel())
        img.filepath_raw = str(path)
        img.file_format = 'PNG'
        img.save()
        img.colorspace_settings.name = colorspace
        return img

    rose_alb = save_tex("kuroneko_rose_albedo_1k.png", albedo, HQ_DIR / "kuroneko_rose_albedo_1k.png", "sRGB")
    rose_orm = save_tex("kuroneko_rose_orm_1k.png", np.stack([ao, rough, metal], axis=-1), HQ_DIR / "kuroneko_rose_orm_1k.png", "Non-Color")

    # Rebuild Mat_Crimson_Rose shader graph
    mat = bpy.data.materials["Mat_Crimson_Rose"]
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new('ShaderNodeOutputMaterial')
    out.location = (500, 0)
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.location = (180, 0)
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.30
    if "Sheen Roughness" in bsdf.inputs:
        bsdf.inputs["Sheen Roughness"].default_value = 0.55
    if "Sheen Tint" in bsdf.inputs:
        bsdf.inputs["Sheen Tint"].default_value = (0.28, 0.025, 0.055, 1.0)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.32

    tex_alb = nt.nodes.new('ShaderNodeTexImage')
    tex_alb.image = rose_alb
    tex_alb.location = (-350, 180)

    tex_orm = nt.nodes.new('ShaderNodeTexImage')
    tex_orm.image = rose_orm
    tex_orm.location = (-350, -140)

    sep = nt.nodes.new('ShaderNodeSeparateColor')
    sep.location = (-60, -140)

    nt.links.new(tex_alb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    ensure_gltf_ao_node(mat, sep)
    print("  Built 1K Velvet Crimson Rose PBR texture & shader.")


def refine_pedestal():
    print("\n=== 4. REFINING PEDESTAL GEOMETRY (ZERO N-GONS, CLEAN UVs, REFINED PBR) ===")
    ped_names = ["Pedestal_Base", "Pedestal_Gold_Ring", "Pedestal_Medallion", "Pedestal_Lavender_Ring"]
    for name in ped_names:
        obj = bpy.data.objects.get(name)
        if not obj:
            continue
        me = obj.data
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()

        ngons = [f for f in bm.faces if len(f.verts) > 4]
        if ngons:
            # Inset large circular N-gon caps slightly for clean rim shading, then poke the inner cap
            res_in = bmesh.ops.inset_individual(bm, faces=ngons, thickness=0.008, depth=0.0, use_even_offset=True)
            # Any remaining N-gons get cleanly poked (center fan of uniform radial triangles)
            bm.faces.ensure_lookup_table()
            rem_ngons = [f for f in bm.faces if len(f.verts) > 4]
            if rem_ngons:
                bmesh.ops.poke(bm, faces=rem_ngons)

        # Generate clean cylindrical/planar UV map so glTF export has valid UVs
        uv_layer = bm.loops.layers.uv.verify()
        coords = np.array([v.co[:] for v in bm.verts], dtype=np.float32)
        max_r = max(float(np.hypot(coords[:, 0], coords[:, 1]).max()), 1e-5)
        for f in bm.faces:
            for loop in f.loops:
                co = loop.vert.co
                u = 0.5 + 0.48 * (co.x / max_r)
                v = 0.5 + 0.48 * (co.y / max_r)
                loop[uv_layer].uv = (u, v)

        bm.normal_update()
        bm.to_mesh(me)
        bm.free()

        # Keep sharp rim transitions clean using auto-smooth / smooth shading on curved sides
        for p in me.polygons:
            p.use_smooth = True
        me.update()
        final_ngons = sum(1 for p in me.polygons if len(p.vertices) > 4)
        print(f"  {name}: polys={len(me.polygons)}, ngons={final_ngons}, UVs={[u.name for u in me.uv_layers]}")

    # Polish pedestal PBR shaders
    pbr_tweaks = {
        "Mat_Pedestal_Obsidian": {"Roughness": 0.18, "Metallic": 0.10, "Coat Weight": 0.85, "Coat Roughness": 0.08},
        "Mat_Pedestal_Gold": {"Roughness": 0.20, "Metallic": 0.95},
        "Mat_Pedestal_Indigo": {"Roughness": 0.40, "Metallic": 0.05, "Coat Weight": 0.22, "Coat Roughness": 0.18, "Sheen Weight": 0.0},
        "Mat_Pedestal_Lavender": {"Roughness": 0.24, "Metallic": 0.18},
    }
    for mname, props in pbr_tweaks.items():
        mat = bpy.data.materials.get(mname)
        if not mat:
            continue
        bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf:
            for k, v in props.items():
                if k in bsdf.inputs:
                    bsdf.inputs[k].default_value = v


def cleanup_scene():
    print("\n=== 5. SCENE CLEANUP ===")
    temp_empty = bpy.data.objects.get("Temp_Head_Focus")
    if temp_empty:
        bpy.data.objects.remove(temp_empty, do_unlink=True)
        print("  Removed leftover Temp_Head_Focus empty.")

    # Enable subtle GTAO in Eevee for crisp viewport/render preview
    scene = bpy.context.scene
    if hasattr(scene.eevee, "use_gtao"):
        scene.eevee.use_gtao = True


def save_and_export():
    print("\n=== 6. PACKING, SAVING .BLEND & EXPORTING .GLB ===")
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

    print("  Exporting GLB objects:", selected)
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
    print(f"  Exported {GLB_PATH} ({len(glb_bytes):,} bytes / {len(glb_bytes)/1024/1024:.2f} MB)")

    if JS_PATH.exists():
        b64 = base64.b64encode(glb_bytes)
        JS_PATH.write_bytes(b'window.KURONEKO_GLB_BASE64="' + b64 + b'";\n')
        print(f"  Synced {JS_PATH} ({JS_PATH.stat().st_size:,} bytes)")


def main():
    backup_blend()
    bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    fig = bpy.data.objects["Kuroneko_Figurine"]
    refine_figurine_mesh(fig)
    bake_ao_into_orm(fig)
    refine_roses()
    refine_pedestal()
    cleanup_scene()
    save_and_export()
    print("\nALL REFINEMENTS COMPLETE!")


if __name__ == "__main__":
    main()
