"""Run with Blender. The uv child checks decoded 4K and 2K output pixels."""
import base64
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))


def textures():
    import clean_textures_4k as t
    grid = t.raster()
    before = t.read(t.RAW/'raw_albedo.png')
    after = t.read(t.ALBEDO)
    assert before.shape == after.shape == (4096,4096,3)
    failures = []
    for i in range(1,11):
        inside,_ = t.masks(grid,i)
        assert inside.any()
        a,b = (int(t.classify(im[inside],i)[0].sum()) for im in (before,after))
        print(f'{t.NAMES[i]}: {a:,} -> {b:,} of {inside.sum():,}',flush=True)
        if i in (1,2,6,7,9,10) and a > 50 and b*10 > a:
            failures.append(t.NAMES[i])
    orm, normal = t.read(t.ORM), t.read(t.NORMAL)
    assert orm.shape == normal.shape == (2048,2048,3)
    shoe = (grid==10).reshape(2048,2,2048,2).any(axis=(1,3))
    assert not orm[:,:,2].any() and (orm[shoe,1] == round(.12*255)).all()
    norms = np.linalg.norm(normal.astype(np.float32)/127.5-1,axis=2)
    assert abs(norms-1).max() < .007
    print('Metallic zero, shoe roughness 31/255, normalized normals',flush=True)
    assert not failures, failures


def verify():
    import debleed_pipeline as p
    p.bpy.ops.wm.open_mainfile(filepath=str(p.BLEND))
    m = p.bpy.data.objects[p.FIG].data
    p.check_images(m)
    assert m.materials.keys() == ['Mat_Body_4K','Mat_Face']
    c,n = p.geometry(m)
    x,y,z = c.T
    face = np.array([f.material_index==1 for f in m.polygons])
    uv = p.read_uv(m).reshape(-1,3,2)
    with np.load(p.DATA) as data:
        ids = data['original']
        original = np.zeros_like(face)
        original[ids] = True
        assert len(ids)==3338 and not (face & ~original).any()
        assert np.array_equal(uv[face], data['projection'][face[ids]])
        restored = ids[~face[ids]]
        assert np.array_equal(uv[restored], data['source'][~face[ids]])
        assert np.array_equal(uv[~face],data['uv'])
        labels = data['labels']
        print('Label polygon counts',np.bincount(labels)[:11],flush=True)
    xyz = np.array([[m.vertices[v].co[:] for v in m.polygons[int(i)].vertices] for i in restored])
    projected = .5+(xyz[:,:,[0,2]]+[.0516,-1.3804])/.2212
    stale = (abs(projected-uv[restored]).max(axis=(1,2)) < .0003).sum()
    print('Restored',len(restored),'stale projection',stale,'retained UVs bit-identical',flush=True)
    assert stale == 0
    depth,nose = p.surface(c,n,original)
    ledge = face & (z > 1.378) & (n[:,2] < -.22)
    forward = face & (depth > .004) & ~nose
    print('Face',face.sum(),'underside',ledge.sum(),'protruding',forward.sum(),flush=True)
    assert face.sum() >= 1500
    for cx,cz in [(-.104,1.388),(.0,1.394),(-.053,1.332)]:
        assert (face & (abs(x-cx)<.01) & (abs(z-cz)<.008)).any()
    glb = (p.WEB/'kuroneko_refined.glb').read_bytes()
    js = (p.WEB/'model-data.js').read_bytes()
    payload = base64.b64encode(glb)
    assert glb[:4] == b'glTF' and 8_000_000 < len(glb) < 20_000_000
    assert js == b'window.KURONEKO_GLB_BASE64="'+payload+b'";\n'
    print('GLB bytes',len(glb),'base64 bytes',len(payload),'JS bytes',len(js),flush=True)
    p.python('verify_debleed.py','--pixels')
    assert not ledge.any() and not forward.any(), 'Geometric tests intersect the face artwork'


if __name__ == '__main__':
    if '--pixels' in sys.argv:
        textures()
    else:
        import debleed_pipeline
        debleed_pipeline.run(verify)
