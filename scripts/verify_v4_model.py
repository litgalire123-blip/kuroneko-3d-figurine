"""Independent GLB audit. Run python scripts/verify_v4_model.py [asset-directory]."""
import sys, json, struct, base64, io
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HQ = ROOT/'blender/textures_hq'
DIR = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'web/assets'
failed = []

def check(name,value,ok):
    print('PASS' if ok else 'FAIL',name,value,flush=True)
    if not ok:
        failed.append(name)

data = (DIR/'kuroneko_refined.glb').read_bytes()
magic,version,size,jlen,tag = struct.unpack_from('<4sIII4s',data)
blen,btag = struct.unpack_from('<I4s',data,20+jlen)
check('GLB header / bytes',len(data),magic==b'glTF' and version==2 and size==len(data)==28+jlen+blen
      and tag==b'JSON' and btag==b'BIN\0')
g = json.loads(data[20:20+jlen])
blob = memoryview(data)[28+jlen:]
refs = {a['bufferView'] for a in g['accessors']+g['images']}
unused = set(range(len(g['bufferViews'])))-refs
check('unreferenced buffer views',len(unused),not unused)
check('standard image formats',len(g['images']),all(i['mimeType'] in ('image/jpeg','image/png') for i in g['images'])
      and not any(k in str(g.get('extensionsUsed')) for k in ('draco','meshopt','basisu','webp')))
def view(i):
    b = g['bufferViews'][i]
    start = b.get('byteOffset',0)
    return blob[start:start+b['byteLength']]

def read(i):
    a = g['accessors'][i]
    dt = np.dtype({5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']])
    dim = {'VEC3':3,'VEC2':2,'SCALAR':1,'VEC4':4}[a['type']]
    stride = g['bufferViews'][a['bufferView']].get('byteStride',dim*dt.itemsize)
    return np.ndarray((a['count'],dim),dtype=dt,buffer=view(a['bufferView']),
                      offset=a.get('byteOffset',0),strides=(stride,dt.itemsize))

def picture(name):
    im = next(i for i in g['images'] if i['name']=='kuroneko_'+name)
    return np.asarray(Image.open(io.BytesIO(view(im['bufferView']))).convert('RGB'))

def sample(im,uv):
    x,y = (uv*len(im)).astype(int).clip(0,len(im)-1).T
    return im[y,x]

def topology(points):
    # Weld only exact positions in the audit copy, including UV and normal splits.
    v,inv = np.unique(points.reshape(-1,3),axis=0,return_inverse=True)
    t = inv.reshape(-1,3)
    e = np.stack((t,np.roll(t,-1,axis=1)),axis=2).reshape(-1,2)
    lo,hi = np.sort(e,axis=1).T
    keys = lo*len(v)+hi
    order = np.argsort(keys)
    _,first,count = np.unique(keys[order],return_index=True,return_counts=True)
    a = first[count==2]
    i,j = order[a],order[a+1]
    return v,t,e,i,j,int((count==4).sum())

tris = verts = nonfinite = duplicates = peduv = 0
heights = {}
for node in g['nodes']:
    name = node['name']
    points = []
    for prim in g['meshes'][node['mesh']]['primitives']:
        attrs = {k:read(i) for k,i in prim['attributes'].items()}
        nonfinite += sum(int((~np.isfinite(a)).sum()) for a in attrs.values())
        index = read(prim['indices']).reshape(-1,3)
        pos = attrs['POSITION']
        verts += len(pos)
        tris += len(index)
        points.append(pos[index])
        if name.startswith('Pedestal'):
            peduv += sum(k.startswith('TEXCOORD') for k in attrs)
        if name=='Kuroneko_Figurine':
            mat = g['materials'][prim['material']]['name']
            if mat=='Mat_Face':
                face_uv = attrs['TEXCOORD_0'][index]
            else:
                assert mat=='Mat_Body_4K' and len(points)==1
                body_uv = attrs['TEXCOORD_0'][index]
    pts = np.concatenate(points)
    v,t,e,i,j,four = topology(pts)
    duplicates += len(t)-len(np.unique(np.sort(t,axis=1),axis=0))
    if 'Rose' not in name:
        assert not any(k in node for k in ('matrix','rotation','translation','scale'))
        heights[name] = (float(v[:,1].min()),float(v[:,1].max()))
    if name.endswith('Ring'):
        check(name+' four-face edges',four,four==0)
    if name=='Kuroneko_Figurine':
        bad = int((e[i,0]==e[j,0]).sum())
        check('inconsistent winding',bad,bad==0)
        n = len(body_uv)
        shared = (i//3<n)!=(j//3<n)
        bi,fi = np.minimum(i,j)[shared],np.maximum(i,j)[shared]
        adj = defaultdict(list)
        for u,w in e[bi]:
            adj[u].append(w)
            adj[w].append(u)
        chin = side = 0
        for u,ns in adj.items():
            if len(ns)!=2:
                continue
            a,b = v[ns]-v[u]
            if a@b>.5*np.linalg.norm(a)*np.linalg.norm(b):
                chin += int(v[u,1]<1.35)
                side += int(1.35<=v[u,1]<1.41)
        check('chin reversals / side reversals',(chin,side),chin<=4)
        graph = defaultdict(set)
        for tr in t[n:]:
            for u in tr:
                graph[u].update(tr)
        components = 0
        while graph:
            stack = [next(iter(graph))]
            components += 1
            while stack:
                stack.extend(graph.pop(stack.pop(),()))
        check('face components / triangles',(components,len(face_uv)),components==1)
        body_xyz = pts[:n].mean(1)
        def inset(uv,edges):
            a,k = np.divmod(edges,3)
            return .45*(uv[a,k]+uv[a,(k+1)%3])+.10*uv[a,(k+2)%3]
        bu,fu = inset(body_uv,bi),inset(face_uv,fi-3*n)
        edge_z = v[e[bi],1].mean(1)

print('Triangles / vertices',tris,verts)
for name,num in [('nonfinite attributes',nonfinite),('duplicate triangles',duplicates),('pedestal UV attributes',peduv)]:
    check(name,num,num==0)
for name,k,goal in [('Kuroneko_Figurine',0,0),('Pedestal_Medallion',1,0),('Pedestal_Base',0,-.11)]:
    h = heights[name][k]
    check(name+' Z',f'{h:.9f}',abs(h-goal)<.0001)
a = dict(np.load(HQ/'semantic_uv_data.npz'))
def keys(uv):
    return [row.tobytes() for row in np.ascontiguousarray(uv,dtype='<f4')]
def gltf(uv):
    out = uv.copy()
    out[:,:,1] = 1-out[:,:,1]
    return out
archive = dict(zip(keys(gltf(a['uv'])),a['labels']))
body_keys = keys(body_uv)
labels = np.array([archive.get(k,0) for k in body_keys])
# Archived hand indices derived once from v3's 201 restored source UV triples.
hand = np.array([0,1,4,10,61,62,63,105,121,146,147,198,199,200,363,391,392,394,395,445,446,451,491,512,545,546,547,548,549,567,570,597,620,621,622,623,646,647,648,650,685,686,689,690,717,718,719,722,738,739,740,742,746,766,767,768,769,770,772,774,775,801,802,804,814,816,820,840,842,843,845,846,847,870,871,872,877,879,880,881,906,911,914,928,929,930,931,933,934,935,957,958,959,960,961,962,963,964,985,986,1013,1014,1015,1016,1017,1018,1037,1038,1039,1040,1041,1077,1078,1079,1080,1081,1082,1083,1084,1085,1107,1108,1109,1110,1111,1112,1113,1134,1135,1136,1166,1167,1168,1169,1170,1171,1172,1173,1205,1206,1218,1219,1220,1242,1243,1244,1245,1246,1247,1276,1277,1278,1279,1280,1281,1282,1302,1303,1304,1305,1306,1307,1324,1326,1347,1348,1349,1363,1364,1385,1386,1395,1396,1397,1398,1399,1409,1410,1411,1412,1425,1426,1445,1446,1447,1449,1450,1451,1478,1479,1482,1499,1500,1501,1502,1503,1522,1549,1551,1563,1566])
missing = set(keys(gltf(a['source'][hand])))-set(body_keys)
leaked = set(keys(gltf(a['projection'][hand])))&set(keys(face_uv))
check('right-hand face polygons / missing body UVs',(len(leaked),len(missing)),not leaked and not missing)
check('archived body matches',int((labels>0).sum()),(labels>0).sum()>197000)
albedo = picture('body_albedo_4k')
hair = albedo[718:723,3663:3666].mean()
check('hair mean',hair,hair<70)
for name,rect,limit in [('finger',(.5008,.5043,.0953,.1072),150),('skirt',(.0203,.026,.0086,.0212),85)]:
    x,r,y,b = np.rint(np.array(rect)*4096).astype(int)
    value = np.median(albedo[y:b,x:r].mean(2))
    check(name+' median',value,value>limit if name=='finger' else value<limit)
normal = picture('body_normal_2k')
orm = picture('body_orm_2k')
face = picture('face_orm_2k')
for name,mask in [('tights',(labels==99)&(body_xyz[:,1]<.65)),('hair',labels==1),('shoe',labels==10)]:
    uv = body_uv[mask].mean(1)
    xy = sample(normal,uv)[:,:2]/127.5-1
    x,y = (uv*2048).astype(int).T
    pattern = np.stack([np.sin(x*np.pi/4)*np.cos(y*np.pi/8),np.sin(y*np.pi/4)*np.cos(x*np.pi/8)],1)
    if name=='shoe':
        rms = np.sqrt(np.mean(xy**2))
        rough = np.median(sample(orm,uv)[:,1])/255
        check('shoe normal XY RMS',rms,rms<.01)
        check('shoe roughness',rough,.14<=rough<=.18)
    else:
        c = (pattern*xy).sum()/(pattern**2).sum()
        check(name+' weave',c,abs(c)<.002)
def skin(rgb):
    r,g,b = rgb.astype(float).T
    return (r>135)&(r-b>9)&(g>95)
keep = skin(sample(albedo,bu))&skin(sample(picture('face_albedo_2k'),fu))&(edge_z<1.41)
gap = np.abs(sample(orm,bu)[:,0].astype(float)-sample(face,fu)[:,0])[keep]/255
check('median skin AO gap',f'{np.median(gap):.8f} ({len(gap)} edges)',len(gap)>50 and np.median(gap)<=.08)
old = np.asarray(Image.open(HQ/'kuroneko_face_orm_2k_pre_v4.png'))
check('face gloss preserved / zero metallic',bool(np.array_equal(old[:,:,1],face[:,:,1])),
      np.array_equal(old[:,:,1],face[:,:,1]) and not orm[:,:,2].any() and not face[:,:,2].any())
offline = (DIR/'model-data.js').read_bytes().strip()
prefix = b'window.KURONEKO_GLB_BASE64="'
equal = offline.startswith(prefix) and offline.endswith(b'";') and base64.b64decode(offline[len(prefix):-2],validate=True)==data
check('Base64 parity',equal,equal)
js = (DIR/'viewer.bundle.js').read_text('utf8')
for term in ('NeutralToneMapping','PCFShadowMap','kuroneko_refined.glb?v=4.0','PCFSoftShadowMap'):
    check('bundle '+term,js.count(term),(term in js)==(term!='PCFSoftShadowMap'))
if failed:
    sys.exit('Failed: '+', '.join(failed))
