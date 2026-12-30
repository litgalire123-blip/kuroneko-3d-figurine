"""Run python scripts/optimize_v4_model.py (NumPy, Pillow, OpenCV, Blender 5.3).
Always rebuild from pre_v4 backups. Set BLENDER to override executable.
--render alone regenerates views from the saved master.
"""
from pathlib import Path
from collections import defaultdict
import os, sys, shutil, subprocess, tempfile, math, base64
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HQ = ROOT/'blender/textures_hq'
MASTER = HQ.parent/'kuroneko_refined.blend'
GLB = ROOT/'web/assets/kuroneko_refined.glb'
OUT = ROOT/'renders/v4_verify'
FILES = [HQ/('kuroneko_'+s) for s in ('body_albedo_4k.jpg','body_normal_2k.png','body_orm_2k.png','face_orm_2k.png')]
FIG = 'Kuroneko_Figurine'
WORK = Path(os.environ.get('K4_WORK',tempfile.gettempdir()))

def backup(p):
    return p.with_stem(p.stem+'_pre_v4')

def geometry():
    import bpy
    m = bpy.data.objects[FIG].data
    a = dict(np.load(HQ/'semantic_uv_data.npz'))
    v = np.array([p.co[:] for p in m.vertices])
    t = np.array([p.vertices[:] for p in m.polygons])
    f = np.array([p.material_index for p in m.polygons])
    uv = np.array([p.uv[:] for p in m.uv_layers.active.data]).reshape(-1,3,2)
    src = dict(zip(a['original'],a['source']))
    labels = np.zeros(len(t),np.uint8)
    j = 0
    for i in np.flatnonzero(f==0):
        if j<len(a['uv']) and np.max(abs(uv[i]-a['uv'][j]))<1e-6:
            labels[i] = a['labels'][j]
            j += 1
        else:
            assert np.allclose(uv[i],src[i])
            labels[i] = 11
    assert j==len(a['uv']) and (labels==11).sum()==201
    # Only shared edges incident to the original face patch can be editable.
    near = np.flatnonzero((v[t,2].max(1)>1.28)&(v[t,2].min(1)<1.48))
    edges = defaultdict(list)
    for i in near:
        for k in m.polygons[int(i)].edge_keys:
            edges[k].append(i)
    fv = set(t[f==1].flat)
    pairs = {k:p for k,p in edges.items() if len(p)==2 and set(k)<=fv}
    face_uv = {u:q for i in np.flatnonzero(f) for u,q in zip(t[i],uv[i])}
    def border():
        return {k for k,(i,j) in pairs.items() if f[i]!=f[j]}
    def teeth(b):
        adj = defaultdict(list)
        for x,y in b:
            adj[x].append(y)
            adj[y].append(x)
        out = []
        for u,ns in adj.items():
            if len(ns)!=2 or v[u,2]>=1.41:
                continue
            x,y = v[ns]-v[u]
            if x@y>.5*np.linalg.norm(x)*np.linalg.norm(y):
                out.append(u)
        return sorted(out,key=lambda u:(v[u,2],u))
    def score(b):
        return sum(5 if v[u,2]<1.35 else 1 for u in teeth(b))
    changed = set()
    while True:
        b = border()
        old = score(b)
        for u in teeth(b):
            p,q = [pairs[k] for k in sorted(b) if u in k]
            common = set(p)&set(q)
            if not common:
                continue
            i = int(min(common))
            tri = t[i]
            x,y,z = v[tri].mean(0)
            if (i in changed or labels[i] in (1,11) or z>1.405 or
                (z>1.35 and (-.108<x<.015 or y>0)) or
                (z>1.337 and -.062<x<-.018 and y<-.05)):
                continue
            keys = m.polygons[i].edge_keys
            if any(k not in pairs for k in keys) or not all(w in face_uv for w in tri):
                continue
            new = b.symmetric_difference(keys)
            if score(new)>=old:
                continue
            if f[i]:
                uv[i] = src[i]
                labels[i] = 11
            else:
                uv[i] = [face_uv[w] for w in tri]
                labels[i] = 0
            f[i] ^= 1
            m.polygons[i].material_index = int(f[i])
            for l,s in zip(m.polygons[i].loop_indices,uv[i]):
                m.uv_layers.active.data[l].uv = s
            changed.add(i)
            break
        else:
            break
    assert sum(v[u,2]<1.35 for u in teeth(border()))<=4
    print('edited',sorted(changed),'chin',sum(v[u,2]<1.35 for u in teeth(border())),flush=True)
    # Two boundary slivers account for all three reversed adjacencies.
    for i in (199996,199998):
        m.polygons[i].flip()
    m.update()
    # Save both UV traces for the seam correction, in the same edge direction.
    traces = []
    for k in sorted(border()):
        if max(v[list(k),2])>1.41:
            continue
        traces.append([[uv[i,list(t[i]).index(w)] for w in k] for i in sorted(pairs[k],key=lambda i:f[i])])
    np.savez(WORK/'mesh.npz',uv=uv,labels=labels,xyz=v[t].mean(1),traces=traces)
    profiles = {'Gold':[(.419,-.064),(.424,-.059),(.424,-.051),(.410,-.047),(.405,-.052),(.405,-.060),(.410995,-.064)],
                'Lavender':[(.350,-.001),(.350,.0025),(.340,.0025),(.340,-.001)]}
    for name,profile in profiles.items():
        o = bpy.data.objects['Pedestal_'+name+'_Ring']
        mesh = o.data
        mesh.clear_geometry()
        n = 88
        verts = [(r*math.cos(a),r*math.sin(a),z) for r,z in profile for a in np.arange(n)*math.tau/n]
        faces = []
        for j in range(len(profile)):
            for i in range(n):
                u,w = j*n+i,j*n+(i+1)%n
                faces.append((u,w,(w+n)%len(verts),(u+n)%len(verts)))
        mesh.from_pydata(verts,[],faces,shade_flat=False)
        mesh.update()
    for o in bpy.context.scene.objects:
        if o.name.startswith('Pedestal'):
            for layer in list(o.data.uv_layers):
                o.data.uv_layers.remove(layer)

def bake():
    import bpy
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    s.cycles.device = 'CPU'
    s.cycles.samples = 32
    s.cycles.use_adaptive_sampling = False
    s.world.light_settings.distance = .18
    s.view_settings.view_transform = 'Khronos PBR Neutral'
    bpy.ops.object.select_all(action='DESELECT')
    fig = bpy.data.objects[FIG]
    fig.select_set(True)
    bpy.context.view_layer.objects.active = fig
    targets = []
    for o in s.objects:
        if o.type=='MESH':
            o.hide_render = False
    for mat in fig.data.materials:
        nodes = mat.node_tree.nodes
        node = nodes.new('ShaderNodeTexImage')
        node.image = bpy.data.images.new(mat.name+'_AO',2048,2048,float_buffer=True)
        node.image.colorspace_settings.name = 'Non-Color'
        nodes.active = node
        targets.append((nodes,node))
    bpy.ops.object.bake(type='AO',margin=12,margin_type='EXTEND',use_clear=True,uv_layer='UVMap')
    for nodes,node in targets:
        im = node.image
        px = np.empty(2048*2048*4,np.float32)
        im.pixels.foreach_get(px)
        np.save(WORK/(im.name+'.npy'),px.reshape(2048,2048,4)[::-1,:,0])
        nodes.remove(node)
        bpy.data.images.remove(im)
    bpy.ops.wm.save_as_mainfile(filepath=str(WORK/'baked.blend'),copy=True)


def textures():
    from PIL import Image
    try:
        import cv2
    except ImportError:
        # Optional isolated local wheel directory for the Windows workstation.
        sys.path.insert(0,os.getenv("K4_OPENCV",str(Path(tempfile.gettempdir())/"kuro4")))
        import cv2
    a = dict(np.load(WORK/'mesh.npz'))
    uv = a['uv']*[1,-1]+[0,1]
    ids = a['labels']
    x,y,z = a['xyz'].T
    ids[(ids==99)&(x<-.20)&(abs(z-1.238)<.008)&(abs(y-.146)<.01)] = 1
    # Generic triangles immediately below the grip belong to the cloth.
    ids[(ids==99)&(x>.305)&(x<.325)&(y<-.157)&(abs(z-.856)<.007)] = 3
    # Use triangle IDs to retain both original semantic and spatial information.
    tri = np.zeros((4096,4096),np.int32)
    for i,p in enumerate(np.rint((uv*4096-.5)*16).astype(np.int32)):
        if ids[i]:
            cv2.fillConvexPoly(tri,p,i+1,shift=4)
    grid = np.r_[np.uint8(0),ids][tri]
    rgb = np.array(Image.open(backup(FILES[0])).convert('RGB'))
    lum = rgb.mean(2,dtype=np.float32)
    # UV charts joined by exactly matching UV edges. Never sample across charts.
    parent = list(range(len(ids)))
    def find(i):
        while i!=parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    edges = {}
    for i,points in enumerate(uv.astype('<f4')):
        if not ids[i]:
            continue
        keys = [p.tobytes() for p in points]
        for j in range(3):
            k = tuple(sorted((keys[j-1],keys[j])))
            if k in edges:
                parent[find(i)] = find(edges[k])
            else:
                edges[k] = i
    del edges
    chart = np.array([-1]+[find(i) for i in range(len(ids))],np.int32)[tri]
    def repair(label,bad,good):
        bad &= grid==label
        yy,xx = np.nonzero(bad)
        for c in np.unique(chart[yy,xx]):
            sel = chart[yy,xx]==c
            ys,xs = yy[sel],xx[sel]
            for pad in (48,192,512):
                sl = np.s_[max(0,ys.min()-pad):ys.max()+pad,max(0,xs.min()-pad):xs.max()+pad]
                same = (chart[sl]==c)&(grid[sl]==label)
                seeds = same&good[sl]
                if seeds.any():
                    break
            if not seeds.any():
                continue
            mask = same&bad[sl]
            tile = rgb[sl]
            _,idx = cv2.distanceTransformWithLabels((~seeds).astype('uint8'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
            safe = tile[seeds][idx-1]
            fill = cv2.inpaint(safe,mask.astype('uint8'),4,cv2.INPAINT_TELEA)
            tile[mask] = cv2.addWeighted(safe,.65,fill,.35,0)[mask]
    def rect(l,r,t,b):
        mask = np.zeros(grid.shape,bool)
        mask[round(t*4096):round(b*4096),round(l*4096):round(r*4096)] = True
        return mask
    dark = (grid==1)&(lum<65)
    interior = cv2.erode((grid==1).astype('uint8'),np.ones((7,7),np.uint8))>0
    isolated = interior&(cv2.blur(dark.astype('float32'),(11,11))>.72)
    repair(1,(isolated&(lum>130))|(rect(.893,.896,.174,.178)&(lum>68)),dark)
    tips = rect(.498,.519,.079,.111)|rect(.226,.245,.604,.622)
    warm = rgb[:,:,0].astype('float32')-rgb[:,:,2]
    repair(2,tips&((lum<130)|(warm<12)|(lum>226)),(lum>165)&(lum<220)&(warm>22))
    repair(3,(lum>110)&(rect(.019,.027,.008,.023)|rect(.493,.506,.092,.104)),lum<70)
    for label,roi in [(4,rect(.249,.261,.572,.589)|rect(.015,.021,.530,.534)),(9,rect(.563,.570,.091,.095))]:
        repair(label,roi&((lum<135)|(rgb[:,:,2].astype(int)-rgb[:,:,0]>25)),(lum>170)&(np.ptp(rgb,axis=2)<19))
    def dilator(g,r):
        # Connected-component labels are unsuitable here: each seed needs its own ID.
        dist,idx = cv2.distanceTransformWithLabels((g==0).astype('uint8'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
        dst = (dist>0)&(dist<=r)
        src = np.flatnonzero(g)[idx[dst]-1]
        def pad(im):
            im[dst] = im.reshape(-1,3)[src]
            return im
        return pad
    dilator(grid,12)(rgb)
    Image.fromarray(rgb).save(FILES[0],quality=95,subsampling=0)
    color = cv2.resize(rgb,(2048,2048),interpolation=cv2.INTER_AREA).astype('float32')
    g = grid[::2,::2].copy()
    height = np.r_[0,z][tri[::2,::2]]
    generic = g==99
    g[generic&(height<.65)] = 12
    g[generic&(height>.85)&(color[:,:,0]-color[:,:,2]>9)&(color.mean(2)>112)] = 11
    g[(g==99)&(color.mean(2)>148)] = 8
    g[(g==99)&(height>1.32)&(color.mean(2)<70)] = 1
    g[(grid==10).reshape(2048,2,2048,2).any((1,3))] = 10
    pad = dilator(g,6)
    strength,rough,weave = np.full((3,100),[[.18],[.54],[.005]],np.float32)
    for labels,s,r,w in [([1],.16,.38,0),([2,11],.03,.64,0),([4,9],.16,.74,0),
                         ([8],.16,.72,.004),([10],.015,.16,0),([12],.06,.48,0)]:
        strength[labels],rough[labels],weave[labels] = s,r,w
    raw = np.array(Image.open(HQ.parent/'textures_tripo_raw/raw_normal.png').convert('RGB'))
    raw = cv2.resize(raw,(2048,2048),interpolation=cv2.INTER_AREA)
    n = cv2.GaussianBlur(cv2.bilateralFilter(raw,5,20,6),(3,3),.85).astype('float32')/127.5-1
    py,px = np.ogrid[:2048,:2048]
    for k,(u,w) in enumerate(((px,py),(py,px))):
        n[:,:,k] = n[:,:,k]*strength[g]+weave[g]*np.sin(u*np.pi/4)*np.cos(w*np.pi/8)
    n[:,:,2] = n[:,:,2].clip(.35)
    n /= np.linalg.norm(n,axis=2,keepdims=True)
    Image.fromarray(pad(np.rint((n+1)*127.5).astype('uint8'))).save(FILES[1],optimize=True)
    def ao(name):
        raw = np.load(WORK/(name+'_AO.npy'))
        assert raw.max()>.9 and np.isfinite(raw).all()
        return .38+.62*cv2.GaussianBlur(raw,(5,5),.8).clip(0,1)
    body,face = ao('Mat_Body_4K'),ao('Mat_Face')
    # Trace the seam on both atlases and feather only positive AO differences.
    seeds = np.zeros(g.shape,np.float32)
    for b,f in (a['traces']*[1,-1]+[0,1])*2048:
        for h in np.linspace(0,1,1+max(2,int(np.linalg.norm(b[1]-b[0])*2))):
            i,j = (b[0]*(1-h)+b[1]*h).astype(int)[::-1]
            k,l = (f[0]*(1-h)+f[1]*h).astype(int)[::-1]
            if g[i,j] in (2,11):
                seeds[i,j] = face[k,l]
    dist,idx = cv2.distanceTransformWithLabels((seeds==0).astype('uint8'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    weight = np.clip(1-dist/17,0,1)**2*(g==11)
    body += weight*np.maximum(0,seeds[seeds>0][idx-1]-body)
    orm = np.zeros((2048,2048,3),np.uint8)
    orm[:,:,0] = np.rint(body*255)
    orm[:,:,1] = np.rint(rough[g]*255)
    Image.fromarray(pad(orm)).save(FILES[2],optimize=True)
    orm = np.array(Image.open(backup(FILES[3])).convert('RGB'))
    orm[:,:,0] = np.rint(face*255)
    orm[:,:,2] = 0
    Image.fromarray(orm).save(FILES[3],optimize=True)

def export():
    import bpy
    for i,path in enumerate(FILES):
        img = bpy.data.images[path.name]
        if img.packed_file:
            img.unpack(method='REMOVE')
        img.filepath = str(path)
        img.reload()
        img.colorspace_settings.name = 'sRGB' if i==0 else 'Non-Color'
        img.pack()
        assert bytes(img.packed_file.data)==path.read_bytes()
    for name in ('Mat_Body_4K','Mat_Face','Mat_Pedestal_Indigo','Mat_Crimson_Rose'):
        nodes = bpy.data.materials[name].node_tree.nodes
        bs = next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
        if name=='Mat_Crimson_Rose':
            assert np.allclose(bs.inputs['Sheen Tint'].default_value[:3],(.28,.025,.055))
        else:
            assert bs.inputs['Sheen Weight'].default_value==0
        if name!='Mat_Pedestal_Indigo':
            assert any(n.type=='GROUP' and n.inputs.get('Occlusion') and n.inputs['Occlusion'].is_linked for n in nodes)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.object.select_all(action='DESELECT')
    for o in bpy.context.scene.objects:
        if o.type=='MESH':
            o.select_set(True)
    assert len(bpy.context.selected_objects)==7
    bpy.ops.wm.save_as_mainfile(filepath=str(MASTER),compress=True)
    bpy.ops.export_scene.gltf(filepath=str(GLB),use_selection=True,export_format='GLB',export_yup=True,
        export_apply=True,export_texcoords=True,export_normals=True,export_materials='EXPORT',export_image_format='AUTO')
    data = GLB.read_bytes()
    encoded = base64.b64encode(data)
    assert base64.b64decode(encoded)==data
    GLB.with_name('model-data.js').write_bytes(b'window.KURONEKO_GLB_BASE64="'+encoded+b'";')

VIEWS = [
    ('full_front',0,(0,0,.75),1.96),('full_r35',35,(0,0,.75),1.96),
    ('full_back',180,(0,0,.75),1.96),('face_front',0,(-.04,0,1.39),.51),
    ('face_r35',35,(-.04,0,1.39),.51),('left_hand_skirt',32,(.264,-.12,.88),.31),
    ('back_hair_waist',180,(-.09,.13,1.15),.66),('shoes_tights',-18,(-.10,.05,.25),.63),
    ('collar_zoom',0,(-.033,-.05,1.27),.29),('face_mask_r35',35,(-.04,0,1.39),.51)]

def render():
    import bpy
    from mathutils import Vector
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    s.cycles.device = 'CPU'
    s.cycles.samples = 20
    s.cycles.use_denoising = True
    s.cycles.max_bounces = 4
    s.render.resolution_x = s.render.resolution_y = 896
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = 'PNG'
    s.render.film_transparent = False
    s.render.use_persistent_data = True
    # Neutral inspection background and fill, isolated from the saved scene.
    s.view_settings.exposure = 0
    world = bpy.data.worlds.new('Inspection')
    world.use_nodes = True
    world.node_tree.nodes.get('Background').inputs['Color'].default_value = (.52,.52,.52,1)
    s.world = world
    cam = s.camera
    cam.data.type = 'ORTHO'
    for name,angle,target,width in VIEWS:
        if 'mask' in name:
            tree = bpy.data.materials['Mat_Face'].node_tree
            socket = next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED').inputs['Base Color']
            for link in list(socket.links):
                tree.links.remove(link)
            socket.default_value = (0,.8,.2,1)
        rad = math.radians(angle)
        direction = Vector((math.sin(rad),-math.cos(rad),.10))
        cam.location = Vector(target)+direction*4
        cam.rotation_euler = (-direction).to_track_quat('-Z','Y').to_euler()
        cam.data.ortho_scale = width
        s.render.filepath = str(OUT/(name+'.png'))
        bpy.ops.render.render(write_still=True)

def main():
    from PIL import Image, ImageDraw
    exe = os.getenv('BLENDER',r'D:\Gemini\tools\blender-5.3.0\blender.exe')
    def run(path,stage):
        subprocess.run([exe,'-b',str(path),'--python-exit-code','1','-P',str(Path(__file__).resolve()),'--',stage],check=True)
    global WORK
    OUT.mkdir(exist_ok=True,parents=True)
    if '--render' not in sys.argv:
        for p in [MASTER,*FILES]:
            if not backup(p).exists():
                shutil.copy2(p,backup(p))
        with tempfile.TemporaryDirectory() as tmp:
            WORK = Path(tmp)
            os.environ['K4_WORK'] = tmp
            run(backup(MASTER),'bake')
            textures()
            run(WORK/'baked.blend','export')
    run(MASTER,'render')
    sheet = Image.new('RGB',(5*448,2*476),'#181929')
    draw = ImageDraw.Draw(sheet)
    for i,(name,*_) in enumerate(VIEWS):
        x,y = i%5*448,i//5*476
        sheet.paste(Image.open(OUT/(name+'.png')).resize((448,448),Image.Resampling.LANCZOS),(x,y))
        draw.text((x+10,y+454),name,fill='white',font_size=15)
    sheet.save(OUT/'v4_verify_sheet.png')

if __name__=='__main__':
    if '--' not in sys.argv:
        main()
    elif sys.argv[-1]=='bake':
        geometry()
        bake()
    elif sys.argv[-1]=='export':
        export()
    elif sys.argv[-1]=='render':
        render()
