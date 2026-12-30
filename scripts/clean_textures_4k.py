"""Build UV-safe paint masks and dielectric body maps from untouched Tripo inputs."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HQ = ROOT / 'blender/textures_hq'
RAW = HQ.parent / 'textures_tripo_raw'
DATA = HQ / 'semantic_uv_data.npz'
ALBEDO = HQ / 'kuroneko_body_albedo_4k.jpg'
ORM = HQ / 'kuroneko_body_orm_2k.png'
NORMAL = HQ / 'kuroneko_body_normal_2k.png'
NAMES = 'generic HAIR LEFT_HAND_SKIN PINCHED_NAVY_SKIRT WRIST_CUFFS_WHITE WRIST_RIBBONS NAVY_SHOULDER_FRILLS NAVY_COLLAR_BOW WHITE_BLOUSE_SHOULDER WHITE_LACE_HEM PATENT_SHOES_BOTH'.split()
K5 = np.ones((5,5), np.uint8)


def read(path):
    return np.asarray(Image.open(path).convert('RGB'))


def raster():
    with np.load(DATA) as a:
        uv, labels = a['uv'], a['labels']
    uv[:,:,1] = 1-uv[:,:,1]
    pts = np.rint(uv*4096*16).astype(np.int32)
    grid = np.zeros((4096,4096), np.uint8)
    for tri, label in zip(pts, labels):
        cv2.fillConvexPoly(grid, tri, int(label), shift=4)
    return grid


def masks(grid, i):
    zone = (grid == i).astype(np.uint8)
    other = ((grid != 0) & (grid != i)).astype(np.uint8)
    safe = cv2.dilate(other, K5) == 0
    return safe & (zone > 0), safe & (cv2.dilate(zone, np.ones((7,7),np.uint8)) > 0)


def channels(rgb):
    r,g,b = np.moveaxis(rgb.astype(np.float32)/255, -1, 0)
    return r,g,b,.2126*r+.7152*g+.0722*b


def classify(rgb, i):
    r,g,b,l = channels(rgb)
    if i == 1:
        bad = ((r > .26) & (r-b > .015)) | (l > .27) | ((r > b*1.02) & (l > .12))
        good = (l >= .06) & (l < .20) & (b >= r)
    elif i == 2:
        bad,good = (l < .48) | (b > r-.015), (l >= .54) & (r > b+.03)
    elif i == 3:
        bad,good = l > .34, l < .24
    elif i in (4,8):
        bad = ((l > .42) & (r-b > .042)) | ((b-g > .055) & (l > .32))
        if i == 4:
            bad |= l < .36
        good = (l > .60) & (abs(r-b) < .05)
    elif i in (5,6,7):
        bad,good = (l > .32) | (r-b > .03), (l < .26) & (b >= r)
    elif i == 9:
        bad = (l < .46) | (b-g > .065)
        good = (l >= .62) & (np.ptp(rgb, axis=-1) < 255*.05)
    else:
        bad,good = l > .20, (l <= .16) & (b >= r)
    return bad, good & ~bad


def repair(raw, grid):
    painted = raw.copy()
    padded = grid.copy()
    guarded = np.zeros_like(grid)
    for i in range(1,11):
        interior, allowed = masks(grid,i)
        padded[allowed] = i
        guarded[allowed] = i
        y,x = np.nonzero(allowed)
        bad, good = classify(raw[y,x], i)
        good &= interior[y,x]
        assert good.any(), NAMES[i]
        print(NAMES[i], 'seeds', good.sum(), 'repairs incl. gutter', bad.sum(), flush=True)
        if not bad.any():
            continue
        # Pad the Telea neighbourhood with nearest clean same-label samples.
        # Only write contaminated texels inside the guarded mask.
        seeds = np.ones(grid.shape, np.uint8)
        seeds[y[good],x[good]] = 0
        _, nearest = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5,
                                                      labelType=cv2.DIST_LABEL_PIXEL)
        palette = np.empty((good.sum()+1,3), np.uint8)
        palette[nearest[y[good],x[good]]] = raw[y[good],x[good]]
        target = np.zeros_like(grid)
        yy,xx = y[bad],x[bad]
        target[yy,xx] = 255
        nearby = cv2.dilate(target, np.ones((15,15),np.uint8)) != 0
        src = raw.copy()
        src[nearby] = palette[nearest[nearby]]
        fill = cv2.inpaint(src, target, 5, cv2.INPAINT_TELEA)[yy,xx].astype(np.float32)
        # Limit Telea's drift in wide gaps and retain low-frequency shading.
        local = src[yy,xx].astype(np.float32)
        fill = local + .65*np.clip(fill-local,-18,18)
        if i in (4,8,9):
            old = channels(raw[yy,xx])[-1]
            light = channels(fill)[-1]
            fill += (np.clip(old-light,-.12,.07)*105)[:,None]
        if i == 1:
            fill = fill.clip([20,22,34],[44,48,68])
        if i == 10:
            fill = np.minimum(fill,[36,39,52])
        painted[yy,xx] = fill.clip(0,255).astype(np.uint8)
    return painted, padded, guarded


def finish(rgb, labels, guarded):
    # Match build_body_4k_textures in overlapping strips to bound peak memory.
    out = np.empty_like(rgb)
    for row in range(0,4096,256):
        start = max(row-16,0)
        sl = slice(start,row+272)
        tile = rgb[sl]
        ids = labels[sl]
        r,g,b,l = channels(tile)
        chroma = np.ptp(tile,axis=2)/np.float32(255)
        white = ((l-.66)/.16).clip(0,1)*(1-chroma*4.5).clip(0,1)
        white[np.isin(ids,[1,3,5,6,7,10])] = 0
        skin = ((l-.56)/.12).clip(0,1)*((r-b-.03)*6).clip(0,1)
        skin[ids != 2] = 0
        lavender = ((b-g)*4.5).clip(0,1)*((l-.18)*4).clip(0,1)*((.66-l)*3).clip(0,1)
        clean = cv2.bilateralFilter(tile,5,14,6).astype(np.float32)/255
        gray = cv2.cvtColor(tile,cv2.COLOR_RGB2GRAY)
        w = (np.hypot(cv2.Sobel(gray,cv2.CV_32F,1,0),
                      cv2.Sobel(gray,cv2.CV_32F,0,1))/90).clip(0,1)[...,None]
        sharp = clean + (clean-cv2.GaussianBlur(clean,(0,0),1.1))*(.95*w+.25)
        sharp += (clean-cv2.GaussianBlur(clean,(0,0),2.8))*(.45*w)
        sharp = sharp.clip(0,1)
        sharp[:,:,0] += white*.028+skin*.012
        sharp[:,:,1] += white*.030
        sharp[:,:,2] += white*.038+lavender*.028
        sharp *= 1-.08*((.26-l)/.18).clip(0,1)[...,None]
        out[row:row+256] = (sharp[row-start:row-start+256]*255).clip(0,255).astype(np.uint8)
    # Avoid sharpening halos at high-contrast boundaries. Keep headroom
    # for JPEG quantization, operating only inside the guarded masks.
    for i in range(1,11):
        mask = guarded == i
        base = rgb[mask].astype(np.float32)
        value = out[mask].astype(np.float32)
        value = base + (value-base).clip(-8,9)
        r,g,b,l = channels(value)
        if i == 2:
            value += np.maximum(.54-l,0)[:,None]*255
            value[:,2] = np.minimum(value[:,2],value[:,0]-16)
        elif i in (1,3,5,6,7,10):
            cap = {1:.218,10:.15}.get(i,.27)
            value *= np.minimum(1,cap/np.maximum(l,.001))[:,None]
            value[:,0] = np.minimum(value[:,0],value[:,2]-3)
        elif i in (4,8):
            value[:,0] = np.minimum(value[:,0],value[:,2]+4)
            value[:,2] = np.minimum(value[:,2],value[:,1]+7)
        elif i == 9:
            value += np.maximum(.52-l,0)[:,None]*255
            value[:,2] = np.minimum(value[:,2],value[:,1]+6)
        out[mask] = value.clip(0,255).astype(np.uint8)
    Image.fromarray(out).save(ALBEDO, quality=95, subsampling=0)


def half(im):
    return cv2.resize(im,(2048,2048),interpolation=cv2.INTER_AREA)


def pbr(rgb, labels):
    ids = labels[::2,::2]
    shoe = (labels == 10).reshape(2048,2,2048,2).any(axis=(1,3))
    r,g,b,l = channels(half(rgb))
    z = cv2.imread(str(RAW/'uv_z_mask.png'),0).astype(np.float32)*1.6/255
    generic = (ids == 99) | (ids == 0)
    skin = (ids == 2) | (generic & (z > .85) & (l > .46) & (r-b > .035))
    white = np.isin(ids,[4,8,9]) | (generic & (l > .58) & ~skin)
    rough = np.full(ids.shape,.54,np.float32)
    rough[generic & (z < .65)] = .48
    rough[ids == 1] = .38
    rough[white] = .78
    rough[skin] = .64
    rough[shoe] = .12
    orm = half(read(RAW/'raw_orm.png'))
    ao = cv2.GaussianBlur(orm[:,:,0].astype(np.float32),(7,7),2)
    orm[:,:,0] = 228+ao*27/255
    orm[:,:,1] = np.rint(rough*255)
    orm[:,:,2] = 0
    Image.fromarray(orm).save(ORM)
    normal = cv2.bilateralFilter(half(read(RAW/'raw_normal.png')),5,20,6)
    n = cv2.GaussianBlur(normal,(3,3),1.1).astype(np.float32)/127.5-1
    strength = np.where(shoe,.02,np.where(skin,.04,.26))
    n[:,:,:2] *= strength[:,:,None]
    cloth = ~(shoe | skin | (ids == 1))
    y,x = np.ogrid[:2048,:2048]
    for k,(u,v) in enumerate(((x,y),(y,x))):
        n[:,:,k] += .018*cloth*np.sin(u*np.pi/4)*np.cos(v*np.pi/8)
    n[:,:,2] = n[:,:,2].clip(.30)
    n /= np.linalg.norm(n,axis=2,keepdims=True)
    Image.fromarray(np.rint((n+1)*127.5).astype(np.uint8)).save(NORMAL)


if __name__ == '__main__':
    painted, labels, guarded = repair(read(RAW/'raw_albedo.png'), raster())
    finish(painted,labels,guarded)
    pbr(painted,labels)
