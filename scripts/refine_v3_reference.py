"""v3 reference-matching pass.

1. Swap in the palette-corrected 4K body albedo (unpack -> reload -> pack).
2. Reassign the disconnected right-hand Mat_Face island (201 polys) back to
   Mat_Body_4K and restore its original Tripo body UVs from semantic_uv_data.npz.
3. Harmonically flatten the bulbous Tripo sculpted red bumps beneath both 3D
   roses (keeping boundary vertices locked & watertight) and re-seat both 3D
   crimson roses flush on the bow knot and headband.

Usage:
  blender -b kuroneko_refined.blend --python refine_v3_reference.py -- <albedo.jpg> preview <outdir>
  blender -b kuroneko_refined.blend --python refine_v3_reference.py -- <albedo.jpg> commit
"""
import base64
from collections import defaultdict
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
ALBEDO, MODE = Path(argv[0]), argv[1]
ROOT = Path(r"d:\Gemini\kuroneko_3d")
BLEND = ROOT / "blender" / "kuroneko_refined.blend"
HQ = ROOT / "blender" / "textures_hq"
NPZ = HQ / "semantic_uv_data.npz"
WEB = ROOT / "web" / "assets"
FIG = bpy.data.objects["Kuroneko_Figurine"]
EXPORT = ["Kuroneko_Figurine", "Detail_Collar_Rose", "Detail_Head_Rose", "Pedestal_Base",
          "Pedestal_Gold_Ring", "Pedestal_Medallion", "Pedestal_Lavender_Ring"]


def bbox(o):
    pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
    mn = Vector(tuple(min(p[i] for p in pts) for i in range(3)))
    mx = Vector(tuple(max(p[i] for p in pts) for i in range(3)))
    return mn, mx


def swap_albedo():
    img = bpy.data.images["kuroneko_body_albedo_4k.jpg"]
    if img.packed_file:
        img.unpack(method="REMOVE")
    img.filepath = str(ALBEDO)
    img.reload()
    img.colorspace_settings.name = "sRGB"
    if MODE == "commit":
        img.pack()
    print("albedo ->", ALBEDO, img.size[:])


def fix_hand_mat_face():
    """Return any disconnected Mat_Face islands (right hand edge) to Mat_Body_4K
    using their original Tripo source UVs stored in semantic_uv_data.npz."""
    me = FIG.data
    face_polys = [p.index for p in me.polygons if p.material_index == 1]
    v2p = defaultdict(list)
    for pi in face_polys:
        for v in me.polygons[pi].vertices:
            v2p[v].append(pi)
    unseen = set(face_polys)
    comps = []
    while unseen:
        s = unseen.pop()
        comp = [s]
        q = [s]
        while q:
            cur = q.pop()
            for v in me.polygons[cur].vertices:
                for nb in v2p[v]:
                    if nb in unseen:
                        unseen.remove(nb)
                        comp.append(nb)
                        q.append(nb)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    if len(comps) <= 1:
        print("fix_hand_mat_face: already 1 Mat_Face component, skipped")
        return
    npz = np.load(str(NPZ))
    orig_map = {int(pi): idx for idx, pi in enumerate(npz["original"])}
    src_uv = npz["source"]
    uv_layer = me.uv_layers["UVMap"].data
    reassigned = 0
    for comp in comps[1:]:
        for pi in comp:
            p = me.polygons[pi]
            p.material_index = 0
            uv3 = src_uv[orig_map[pi]]
            for li, uv_val in zip(p.loop_indices, uv3):
                uv_layer[li].uv = (float(uv_val[0]), float(uv_val[1]))
            reassigned += 1
    me.update()
    print(f"fix_hand_mat_face: reassigned {reassigned} polys from {len(comps) - 1} island(s) back to Mat_Body_4K "
          f"(Mat_Face remaining={len(comps[0])})")


def albedo_pixels():
    img = bpy.data.images["kuroneko_body_albedo_4k.jpg"]
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4), w, h


def find_red_region(px, w, h, near, radius=0.06):
    me = FIG.data
    uv = me.uv_layers.active.data
    mw = FIG.matrix_world
    nm = mw.inverted().transposed().to_3x3()
    red_polys, red_verts, other_verts = [], set(), set()
    cs, ns, ar = [], [], []
    for p in me.polygons:
        if p.material_index != 0:
            continue
        c = mw @ p.center
        if (c - near).length > radius:
            continue
        u = sum(uv[i].uv[0] for i in p.loop_indices) / p.loop_total
        v = sum(uv[i].uv[1] for i in p.loop_indices) / p.loop_total
        r, g, b, _ = px[min(int(v * h), h - 1), min(int(u * w), w - 1)]
        if r > 0.06 and r > 1.4 * g and r > 1.15 * b:
            red_polys.append(p.index)
            for vi in p.vertices:
                red_verts.add(vi)
            if r > 0.22 and r > 2.0 * g and r > 1.6 * b:
                cs.append(c[:])
                ns.append((nm @ p.normal).normalized()[:])
                ar.append(p.area)
        else:
            for vi in p.vertices:
                other_verts.add(vi)
    boundary = red_verts & other_verts
    interior = red_verts - boundary
    return red_polys, boundary, interior, np.array(cs), np.array(ns), np.array(ar)


def flatten_bump(interior, boundary, facing, iterations=220, recess=0.003):
    """Harmonically flatten interior vertices to a smooth minimal surface
    spanning the locked boundary loop (using SOR Gauss-Seidel for fast exact
    convergence), with a gentle inward recess along -facing."""
    me = FIG.data
    mw = FIG.matrix_world
    inv_mw = mw.inverted()
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()

    # Build neighbor table for interior vertices
    nbrs = {}
    for vi in interior:
        v = bm.verts[vi]
        nbrs[vi] = [e.other_vert(v).index for e in v.link_edges]

    # SOR Gauss-Seidel harmonic smoothing on interior vertices, boundary locked
    pos = {vi: (mw @ bm.verts[vi].co).copy() for vi in (interior | boundary)}
    int_list = list(interior)
    omega = 1.5
    for _ in range(iterations):
        for vi in int_list:
            ns = nbrs[vi]
            if ns:
                acc = Vector((0.0, 0.0, 0.0))
                for ni in ns:
                    acc += pos[ni] if ni in pos else (mw @ bm.verts[ni].co)
                avg = acc / len(ns)
                pos[vi] = pos[vi] + (avg - pos[vi]) * omega

    # Gentle distance-from-boundary recess so flattened red skin sits cleanly behind petals
    b_pts = np.array([pos[vi][:] for vi in boundary])
    b_center = b_pts.mean(0)
    b_rad = float(np.median(np.linalg.norm(b_pts - b_center, axis=1)))
    N_vec = Vector(facing[:]).normalized()
    for vi in int_list:
        p = pos[vi]
        d_b = float(np.min(np.linalg.norm(b_pts - np.array(p[:]), axis=1)))
        t = min(d_b / max(b_rad * 0.45, 1e-4), 1.0)
        t = t * t * (3.0 - 2.0 * t)
        p_final = p - N_vec * (recess * t)
        bm.verts[vi].co = inv_mw @ p_final

    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.update()


def seat_rose(name, px, w, h, cover=1.10, embed=0.35, keep_facing=False, recess=0.0025,
              use_plane_normal=False, z_boost=1.0, flatten_footprint=False):
    o = bpy.data.objects[name]
    mn, mx = bbox(o)
    near = (mn + mx) / 2
    _, boundary, interior, cs, ns, ar = find_red_region(px, w, h, near)
    C0 = (cs * ar[:, None]).sum(0) / ar.sum()
    N = (ns * ar[:, None]).sum(0)
    N /= np.linalg.norm(N)
    if keep_facing:
        f = o.matrix_world.to_quaternion() @ Vector((0, 0, 1))
        N = np.array(f[:], float)
        N /= np.linalg.norm(N)

    # Flatten the sculpted bump under the rose. When flatten_footprint=True,
    # include any non-red vertices (e.g. navy-stained left edge of the collar
    # bump) lying inside the rose's circular footprint so nothing pokes through.
    me = FIG.data
    mw = FIG.matrix_world
    if flatten_footprint:
        c_tmp = C0
        n_tmp = N
        # Radius matching the rose disc
        d_tmp = cs - c_tmp
        perp_tmp = d_tmp - np.outer(d_tmp @ n_tmp, n_tmp)
        rad_fp = float(np.percentile(np.linalg.norm(perp_tmp, axis=1), 94)) * 1.08
        bm_tmp = bmesh.new()
        bm_tmp.from_mesh(me)
        bm_tmp.verts.ensure_lookup_table()
        fp_verts = set(interior) | set(boundary)
        for v in bm_tmp.verts:
            p = np.array((mw @ v.co)[:])
            dv = p - c_tmp
            h_n = float(dv @ n_tmp)
            r_p = float(np.linalg.norm(dv - h_n * n_tmp))
            if r_p <= rad_fp and -0.012 <= h_n <= 0.035:
                fp_verts.add(v.index)
        # Recompute exact topological boundary of fp_verts
        fp_boundary = set()
        for vi in fp_verts:
            v = bm_tmp.verts[vi]
            if any(e.other_vert(v).index not in fp_verts for e in v.link_edges):
                fp_boundary.add(vi)
        bm_tmp.free()
        boundary = fp_boundary
        interior = fp_verts - fp_boundary

    flatten_bump(interior, boundary, N, iterations=220, recess=recess)

    # Fit exact plane normal to the boundary loop when use_plane_normal=True
    b_pts = np.array([(mw @ me.vertices[vi].co)[:] for vi in boundary])
    i_pts = np.array([(mw @ me.vertices[vi].co)[:] for vi in interior])
    if use_plane_normal:
        bc = b_pts.mean(0)
        _, _, vt = np.linalg.svd(b_pts - bc, full_matrices=False)
        N_plane = vt[-1]
        if float(N_plane @ N) < 0:
            N_plane = -N_plane
        # Blend 45% plane normal + 55% forward so it stays flush on sides AND clean from front
        N = 0.45 * N_plane + 0.55 * N
        N /= np.linalg.norm(N)
        flatten_bump(interior, boundary, N, iterations=120, recess=recess)
        b_pts = np.array([(mw @ me.vertices[vi].co)[:] for vi in boundary])
        i_pts = np.array([(mw @ me.vertices[vi].co)[:] for vi in interior])

    all_pts = np.vstack([b_pts, i_pts])
    C = all_pts.mean(0)
    a = np.cross(N, [0.0, 0.0, 1.0])
    a /= np.linalg.norm(a)
    b = np.cross(N, a)
    d = b_pts - C
    ca = (np.percentile(d @ a, 5) + np.percentile(d @ a, 95)) / 2
    cb = (np.percentile(d @ b, 5) + np.percentile(d @ b, 95)) / 2
    C = C + ca * a + cb * b
    base_h = float(np.median(b_pts @ N))
    C = C + (base_h - float(C @ N)) * N
    d_all = all_pts - C
    perp = d_all - np.outer(d_all @ N, N)
    D = 2.0 * float(np.percentile(np.linalg.norm(perp, axis=1), 92))
    apex = float(np.percentile(i_pts @ N - base_h, 95))

    verts = np.array([v.co[:] for v in o.data.vertices])
    local_d = float(max(np.ptp(verts[:, 0]), np.ptp(verts[:, 1])))
    thick = float(np.ptp(verts[:, 2]))
    k = D * cover / local_d
    kz = k * z_boost

    q_old = o.matrix_world.to_quaternion()
    z_world = (q_old @ Vector((0, 0, 1))).normalized()
    q_new = z_world.rotation_difference(Vector(N)) @ q_old
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = q_new
    o.scale = (k, k, kz)
    o.location = Vector(C) + Vector(N) * max(embed * thick * kz, apex + 0.35 * thick * kz)
    bpy.context.view_layer.update()
    mn2, mx2 = bbox(o)
    print(f"{name}: N={tuple(round(float(x), 3) for x in N)} flattened {len(interior)} verts (boundary={len(boundary)}), "
          f"D={D:.4f} flat_apex={apex:.4f} -> scale={k:.3f} width={mx2.x - mn2.x:.4f}")


def fix_roses():
    px, w, h = albedo_pixels()
    seat_rose("Detail_Collar_Rose", px, w, h, cover=1.14, embed=0.36, keep_facing=True,
              recess=0.007, use_plane_normal=True, z_boost=1.25, flatten_footprint=True)
    seat_rose("Detail_Head_Rose", px, w, h, cover=1.10, embed=0.30, keep_facing=False,
              recess=0.003, use_plane_normal=False, z_boost=1.0, flatten_footprint=False)


def preview(outdir):
    sys.argv = [sys.argv[0], "--", outdir, "none"]
    g = {}
    exec(open(r"C:\Users\mix\.gemini\antigravity\brain\8c04af1d-abe9-49f9-aed2-ce1c9db3f3e8\scratch\render_review.py").read(), g)
    bpy.context.scene.view_settings.view_transform = "Khronos PBR Neutral"
    shoot = g["shoot"]
    shoot("v3_full_front", 0, Vector((0, 0, 0.80)), 5.2, 85)
    shoot("v3_full_r35", 35, Vector((0, 0, 0.80)), 5.2, 85)
    shoot("v3_face_front", 0, Vector((0, 0, 1.40)), 1.6, 85)
    shoot("v3_face_r35", 35, Vector((0, 0, 1.40)), 1.6, 85)
    shoot("v3_back", 180, Vector((0, 0, 0.80)), 5.2, 85)
    shoot("v3_collar_zoom", 0, Vector((-0.03, 0, 1.26)), 0.7, 85)
    shoot("v3_collar_side_l", -60, Vector((-0.03, 0, 1.26)), 0.7, 85)
    shoot("v3_collar_side_r", 55, Vector((-0.03, 0, 1.26)), 0.7, 85)
    shoot("v3_head_zoom", 20, Vector((0.036, 0, 1.54)), 0.7, 85)
    shoot("v3_head_zoom_top", 60, Vector((0.036, 0, 1.54)), 0.7, 85, elev=0.3)
    # Also render Mat_Face green mask check to confirm right hand is clean
    m = bpy.data.materials["Mat_Face"]
    nt = m.node_tree
    bsdf = [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"][0]
    for l in list(bsdf.inputs["Base Color"].links):
        nt.links.remove(l)
    bsdf.inputs["Base Color"].default_value = (0.0, 0.8, 0.2, 1.0)
    shoot("v3_mask_r35", 35, Vector((0, 0, 1.40)), 1.2, 85)


def commit():
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND))
    bpy.ops.object.select_all(action="DESELECT")
    for n in EXPORT:
        bpy.data.objects[n].select_set(True)
    bpy.context.view_layer.objects.active = FIG
    glb = WEB / "kuroneko_refined.glb"
    bpy.ops.export_scene.gltf(filepath=str(glb), export_format="GLB", use_selection=True,
                              export_yup=True, export_apply=True, export_texcoords=True,
                              export_normals=True, export_materials="EXPORT",
                              export_image_format="AUTO")
    (WEB / "model-data.js").write_bytes(b'window.KURONEKO_GLB_BASE64="' +
                                         base64.b64encode(glb.read_bytes()) + b'";\n')
    print("saved", BLEND.stat().st_size, "glb", glb.stat().st_size)


swap_albedo()
fix_hand_mat_face()
fix_roses()
if MODE == "preview":
    preview(argv[2])
else:
    commit()
