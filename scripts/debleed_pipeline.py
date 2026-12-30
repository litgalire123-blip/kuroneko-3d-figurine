"""Repair the figurine in Blender, then rebuild the packed and web assets."""
import base64
from collections import defaultdict, deque
import math
import os
from pathlib import Path
import subprocess
import traceback

import bmesh
import bpy
from mathutils import Matrix
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLEND = ROOT / 'blender/kuroneko_refined.blend'
HQ = BLEND.parent / 'textures_hq'
DATA = HQ / 'semantic_uv_data.npz'
WEB = ROOT / 'web/assets'
FIG = 'Kuroneko_Figurine'
OBJECTS = [FIG, 'Detail_Collar_Rose', 'Detail_Head_Rose', 'Pedestal_Base',
           'Pedestal_Gold_Ring', 'Pedestal_Medallion', 'Pedestal_Lavender_Ring']


def python(script, *args):
    env = dict(os.environ, UV_CACHE_DIR=str(ROOT / '.codex-tasks/uv_cache'))
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    subprocess.run(['uv', 'run', '--with', 'pillow', '--with', 'numpy', '--with',
                    'opencv-python-headless', 'python', str(ROOT / 'scripts' / script),
                    *args], cwd=ROOT, env=env, check=True)


def read_uv(mesh):
    uv = np.empty((len(mesh.loops), 2), np.float32)
    mesh.uv_layers['UVMap'].data.foreach_get('uv', uv.ravel())
    return uv


def donor_uv(fig):
    groups = [bpy.data.objects, bpy.data.meshes, bpy.data.materials,
              bpy.data.images, bpy.data.collections, bpy.data.textures]
    before = [set(group) for group in groups]
    bpy.ops.import_scene.gltf(filepath=str(ROOT / 'raw/tripo_h31_mv_raw.glb'))
    raw, = [o for o in set(bpy.data.objects)-before[0] if o.type == 'MESH']
    raw.rotation_mode = 'XYZ'
    raw.rotation_euler = raw.location = (0, 0, 0)
    raw.scale = (1, 1, 1)
    m = raw.data
    m.transform(Matrix.Rotation(-math.pi / 2, 4, 'Z'))
    zs = [v.co.z for v in m.vertices]
    m.transform(Matrix.Scale(1.60 / (max(zs)-min(zs)), 4))
    x, y, z = zip(*(v.co[:] for v in m.vertices))
    m.transform(Matrix.Translation((-(min(x)+max(x))/2, -(min(y)+max(y))/2, -min(z))))
    m.update()
    donor = fig.copy()
    donor.data = fig.data.copy()
    bpy.context.scene.collection.objects.link(donor)
    bpy.context.view_layer.objects.active = donor
    mod = donor.modifiers.new('Tripo UV', 'DATA_TRANSFER')
    mod.object = raw
    mod.use_loop_data = True
    mod.data_types_loops = {'UV'}
    mod.loop_mapping = 'POLYINTERP_NEAREST'
    bpy.context.view_layer.update()
    bpy.ops.object.modifier_apply(modifier=mod.name)
    result = read_uv(donor.data)
    bpy.data.batch_remove(ids=[item for group, old in zip(groups, before)
                               for item in set(group)-old])
    return result


def sample(uv):
    image = bpy.data.images.load(str(HQ.parent / 'textures_tripo_raw/raw_albedo.png'))
    image.colorspace_settings.name = 'Non-Color'
    pixels = np.empty((4096, 4096, 4), np.float32)
    image.pixels.foreach_get(pixels.ravel())
    # Blender exposes image rows bottom first.
    u, v = (uv.mean(axis=1)*4096).astype(int).clip(0, 4095).T
    rgb = pixels[v, u, :3].copy()
    bpy.data.images.remove(image)
    return rgb


def surface(c, n, face):
    x, y, z = c.T
    nx, ny, nz = n.T
    basis = np.column_stack((np.ones_like(x), x, z, x*x, x*z, z*z))
    keep = face & (z >= 1.325) & (z <= 1.405) & (x >= -.112) & (x <= .002)
    keep &= (ny < -.58) & (abs(nz) < .32)
    for _ in range(2):
        fit = basis @ np.linalg.lstsq(basis[keep], y[keep], rcond=None)[0]
        residual = abs(fit-y)
        keep &= residual <= np.quantile(residual[keep], .85)
    nose = (x >= -.074) & (x <= -.038) & (z >= 1.338) & (z <= 1.384)
    return fit-y, nose


def tighten(mesh, face, c, n, lum):
    x, y, z = c.T
    nx, ny, nz = n.T
    depth, nose = surface(c, n, face)
    eye = (z >= 1.364) & (z <= 1.412) & (x >= -.118) & (x <= .010) & (depth <= .0032)
    rules = dict(ledge=(z > 1.378) & (nz < -.22),
                 wall=((z > 1.386) & (abs(nx) > .55)) | ((z > 1.392) & (ny > -.32)),
                 forward=(depth > .0038) & ~nose,
                 margins=((x > .005) | (x < -.124)) & (z < 1.418),
                 dark=((z > 1.404) & (lum < .42)) | ((z > 1.380) & (lum < .25) & ~eye))
    print('Original face', face.sum(), 'overlapping hits',
          {k:int((v & face).sum()) for k,v in rules.items()}, flush=True)
    # The eye sockets slope down under the lashes. The raw mesh also
    # includes the jaw in the outer x margins. Gate the broad candidate
    # tests by the sculpted hairline, preserving the painted socket.
    candidate = np.logical_or.reduce(list(rules.values()))
    # Upper eye sockets turn inward then rise again toward the hairline.
    # Use the measured brow profile to separate the two overlapping sheets.
    brow = np.interp(x,[-.14,-.12,-.10,-.08,-.06,-.04,-.02,0,.02,.04],
                     [-.017,-.029,-.042,-.052,-.059,-.060,-.056,-.050,-.042,-.032])
    fringe = (z > 1.397) & (y < brow-.003)
    locks = ((x < -.130) & (z > 1.35) & (y < -.012)) | ((x > .027) & (z > 1.354) & (y < -.023))
    keep = face & ~(candidate & (fringe | locks))
    # Weld by position for connectivity only, including split UV seams.
    incident = defaultdict(list)
    for i in np.flatnonzero(keep):
        for v in mesh.polygons[int(i)].vertices:
            incident[mesh.vertices[v].co[:]].append(i)
    unseen = set(np.flatnonzero(keep))
    while unseen:
        group = [unseen.pop()]
        for i in group:
            for v in mesh.polygons[int(i)].vertices:
                for j in incident.pop(mesh.vertices[v].co[:], ()):
                    if j in unseen:
                        unseen.remove(j)
                        group.append(j)
        if len(group) < 35:
            keep[group] = False
    print('Retained', keep.sum(), 'removed', (face & ~keep).sum(),
          'refit outliers', (keep & ~nose & (surface(c,n,keep)[0] > .004)).sum(), flush=True)
    return keep


def geometry(m):
    return (np.array([p.center[:] for p in m.polygons]),
            np.array([p.normal[:] for p in m.polygons]))


def prepare():
    bpy.ops.wm.open_mainfile(filepath=str(BLEND))
    fig = bpy.data.objects[FIG]
    m = fig.data
    assert m.materials.keys() == ['Mat_Body_4K', 'Mat_Face']
    assert len(m.loops) == 3*len(m.polygons) and all(len(p.vertices)==3 for p in m.polygons)
    c, n = geometry(m)
    current = np.array([p.material_index == 1 for p in m.polygons])
    original = current.copy()
    uv = read_uv(m).reshape(-1,3,2)
    if DATA.exists() and current.sum() < 3338:
        with np.load(DATA) as a:
            original[a['original']] = True
            uv[a['original']] = a['projection']
    assert original.sum() == 3338
    projection = uv[original].copy()
    # Only projected faces need transfer. Leave all other islands exactly
    # as authored and use the source loop order to scatter the result.
    subset = fig.copy()
    subset.data = m.copy()
    bpy.context.scene.collection.objects.link(subset)
    bm = bmesh.new()
    bm.from_mesh(subset.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if not original[f.index]], context='FACES')
    bm.to_mesh(subset.data)
    bm.free()
    assert np.array_equal(geometry(subset.data)[0], c[original])
    uv[original] = donor_uv(subset).reshape(-1,3,2)
    bpy.data.batch_remove(ids=[subset,subset.data])
    source = uv[original].copy()
    rgb = sample(uv)
    lum = rgb @ [.2126,.7152,.0722]
    keep = tighten(m, original, c, n, lum)
    uv[keep] = projection[keep[original]]
    for i in np.flatnonzero((original & ~keep) | (keep ^ current)):
        p = m.polygons[int(i)]
        p.material_index = int(keep[i])
        for l, value in zip(p.loop_indices, uv[i]):
            m.uv_layers['UVMap'].data[l].uv = value
    assert np.array_equal(read_uv(m).reshape(-1,3,2)[keep], uv[keep])
    return m, c, n, rgb, lum, keep, uv, original, projection, source


def adjacency(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    index = bm.faces.layers.int.new('source_index')
    for i,f in enumerate(bm.faces):
        f[index] = i
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
    bm.normal_update()
    graph = [[] for _ in mesh.polygons]
    for e in bm.edges:
        if e.is_manifold:
            a,b = e.link_faces
            angle = math.degrees(e.calc_face_angle())
            graph[a[index]].append((b[index],angle))
            graph[b[index]].append((a[index],angle))
    bm.free()
    return graph


def semantic(mesh, c, n, rgb, lum, keep, original):
    graph = adjacency(mesh)
    x,y,z = c.T
    nx,ny,nz = n.T
    r,g,b = rgb.T
    warm = (r-b > .035) & (lum > .45)
    red = (r > 1.65*g) & (r > .22)
    labels = np.full(len(c),99,np.uint8)

    def grow(seed, domain, angle, radius=np.inf):
        found = seed & domain
        q = deque((i,i) for i in np.flatnonzero(found))
        while q:
            i,source = q.popleft()
            for j,slope in graph[i]:
                if found[j] or not domain[j] or slope >= angle:
                    continue
                if radius != np.inf and math.dist(c[j],c[source]) > radius:
                    continue
                found[j] = True
                q.append((j,source))
        return found

    def band(v,lo,hi):
        return (v >= lo) & (v <= hi)

    back = grow((z > 1.34) & (y > .04) & (lum < .45),
                (z >= .95) & (y > .035) & ((y > .125) | (z > 1.32) | (lum < .19)),65)
    ear = (x > .030) & band(y,-.038,.048) & band(z,1.335,1.425)
    chin = (z < 1.345) & band(x,-.105,.030) & (y < .035) & (lum > .42)
    head = (z >= 1.318) & ~ear & ~chin & ~(red & (z > 1.49))
    head &= (z > 1.46) | (lum < .40) | ((z > 1.36) & (y > .06))
    # Avoid painting cheek skin in the opening between the side lock and ear.
    head |= (x > .029) & (y < -.014) & (z > 1.354) & (z < 1.43)
    head |= (z > 1.397) & (y < -.066)
    head |= (z > 1.418) & (x > .014) & (y < -.046)
    head |= original & ~keep & (z > 1.397) & (y < -.03)
    head &= ~((x > -.126) & (x < .023) & (z < 1.398) & (y < .015))
    head |= (x < -.131) & band(z,1.372,1.412) & (y < .006) & (nx > .3)
    labels[back | head] = 1

    hand_area = (x > .19) & band(y,-.21,.02) & band(z,.80,.915)
    hand = grow(band(z,.845,.908) & (x > .225) & warm & (lum > .50),
                hand_area & (z < .914) & (warm | (nz < .28)),40,.008)
    # At the pinch, the exposed skirt ridge points up between the digits.
    ridge = (nz > .42) & (y > -.165) & (z < .876) & (x > .286) & (x < .31)
    hand &= ~ridge
    hand |= hand_area & (y < -.168) & (z > .861) & (nz < .16)
    hand |= hand_area & band(x,.274,.284) & band(y,-.151,-.131) & band(z,.878,.896)
    labels[hand] = 2
    skirt = band(x,.15,.31) & band(y,-.20,0) & band(z,.81,.895) & ~hand
    navy = (lum < .19) & (b-g < .15)
    labels[grow(navy,skirt & ((lum < .19) | (nz > .47)),55,.007) | (skirt & ridge)] = 3
    cuffs = ((x > .19) & band(z,.905,.985)) | ((x < -.15) & (y < -.03) & band(z,1.18,1.305))
    cuffs &= ~hand & (labels==99)
    ribbon = grow((lum < .29) & (b > r), cuffs & (lum < .52),50,.006)
    labels[cuffs & ~ribbon & (~warm | ((x > .19) & (z > .923)) | (z < 1.28) & (x < 0))] = 4
    labels[ribbon] = 5
    frill = band(z,1.135,1.295) & band(abs(x),.045,.190) & (labels==99)
    bow = band(z,1.185,1.302) & (abs(x)<.096) & (y<-.048) & ~red & ~warm
    labels[grow(lum < .21,frill & ~warm & (y < .14) & ((lum < .48) | (abs(ny) < .67)),55,.0028)] = 6
    labels[grow(lum < .21,bow & ((lum < .45) | (abs(ny) < .62)),55,.0025)] = 7
    # Fold crests isolated from their seed by a fully white projection.
    # These landmarks were located by tracing the close-up camera rays.
    def patch(center, radii):
        return np.sum(((c-center)/radii)**2,axis=1) < 1
    labels[frill & (patch((.089,-.037,1.241),(.005,.005,.006)) |
                    patch((-.15,.014,1.284),(.005,.005,.004)))] = 6
    labels[patch((-.044,-.098,1.216),(.005,.006,.006)) & ~red] = 7
    labels[patch((.258,-.132,.916),(.006,.007,.006)) & ~hand] = 4
    blouse = band(z,1.05,1.29) & (labels == 99) & ~red & (lum > .36)
    labels[grow(~warm & (lum > .58), blouse,55,.009)] = 8
    lace = band(z,.54,.86) & (np.hypot(x,y) > .17)
    white = (lum > .56) & (np.ptp(rgb,axis=1) < .12)
    # Stop at the first smooth skirt panel even inside the 35 mm rim.
    rim = grow(white,lace,48,.035)
    curl = (nz < -.45) | (lum > .38)
    labels[grow(white,rim & curl,48,.009) | grow(white,rim & ((lum > .29) | (nz < .1)),48,.002)] = 9
    support = (x > -.10) & (z < .195)
    raised = (x < -.10) & (y > .08) & band(z,.18,.435)
    strap = (support & band(z,.114,.145)) | (raised & band(z,.31,.41))
    shoe = (support & ((z < .042) | ((z < .112) & (lum < .145)))) | (raised & (z < .25))
    shoe |= grow((lum < .12) | ((abs(nz) > .34) & (lum < .15)), strap,38,.004)
    shoe |= support & band(z,.121,.133) & (y < .05)
    shoe |= (support | raised) & (lum < .125)
    labels[shoe] = 10
    labels[keep] = 99
    return labels


def check_images(mesh):
    for slot, names in enumerate((['body_albedo_4k.jpg','body_orm_2k.png','body_normal_2k.png'],
                                  ['face_albedo_2k.png','face_orm_2k.png'])):
        images = {node.image.name:node.image for node in mesh.materials[slot].node_tree.nodes
                  if node.type == 'TEX_IMAGE' and node.image}
        for name in names:
            path = HQ / ('kuroneko_'+name)
            image = images[path.name]
            assert image.packed_file and image.packed_file.data == path.read_bytes(), name


def publish(mesh):
    for suffix in ('albedo_4k.jpg','orm_2k.png','normal_2k.png'):
        path = HQ / ('kuroneko_body_'+suffix)
        image = bpy.data.images[path.name]
        if image.packed_file:
            image.unpack(method='REMOVE')
        image.filepath = str(path)
        image.reload()
        image.colorspace_settings.name = 'sRGB' if 'albedo' in suffix else 'Non-Color'
    bpy.ops.file.pack_all()
    check_images(mesh)
    bpy.ops.object.select_all(action='DESELECT')
    for name in OBJECTS:
        bpy.data.objects[name].select_set(True)
    bpy.context.view_layer.objects.active = bpy.data.objects[FIG]
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND))
    glb = WEB/'kuroneko_refined.glb'
    bpy.ops.export_scene.gltf(filepath=str(glb), export_format='GLB', use_selection=True,
        export_yup=True, export_apply=True, export_texcoords=True, export_normals=True,
        export_materials='EXPORT', export_image_format='AUTO')
    (WEB/'model-data.js').write_bytes(b'window.KURONEKO_GLB_BASE64="'+
                                      base64.b64encode(glb.read_bytes())+b'";\n')


def main():
    mesh,c,n,rgb,lum,keep,uv,original,projection,source = prepare()
    labels = semantic(mesh,c,n,rgb,lum,keep,original)
    print('Polygons per label:',np.bincount(labels)[:11],flush=True)
    np.savez_compressed(DATA,uv=uv[~keep],labels=labels[~keep],
                        original=np.flatnonzero(original),projection=projection,source=source)
    python('clean_textures_4k.py')
    publish(mesh)


def run(entry):
    try:
        entry()
    except Exception:
        traceback.print_exc()
        os._exit(1)


if __name__ == '__main__':
    run(main)
