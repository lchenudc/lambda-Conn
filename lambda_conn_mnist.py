#!/usr/bin/env python3
"""
lambda-Conn + pixel/HOG virtual SVM on MNIST: the 99.56% (44 errors) result, in one file.
Li Chen, 2026.  Paper: "lambda-Conn: Image Recognition with lambda-Connectedness", Zenodo, doi:10.5281/zenodo.24738379

Pipeline
  1. MNIST (60,000 train / 10,000 test), deskewed (moments).
  2. Topology vote (hard lambda, within the image): 220 structural features
       topo (lambda-components, holes, ends, junctions), smoothness (loops, outline), fine shape (stem, crossbar),
       hole curve by the corner formula h = 1 + (inward - outward)/4 at 17 thresholds, human-intent tracking,
       bars/junctions, ends & loops, place of the sharpest turn, smoothness for 2/7, ending parts;
     learned by gradient boosting  ->  log P(class).
  3. Geometric votes (soft lambda, between images): alpha = |v-u| / (|v|+|u|) on PCA-200 of (0.5 x pixels, HOG 4x4, HOG 7x7),
     training digits + 10 copies each (8 one-pixel shifts, +-8 degree rotations); two-level k-means pyramid per class
     (10 centres x 10 leaves), routing to 20 centres and 10 leaves  ->  strongest link G (min alpha) and soft lambda-sum L.
  4. Virtual SVM: RBF SVM (C=10) on the PCA-200 vectors; support vectors + their 8 shifts and +-8 degree rotations; retrain.
  5. Fusion: score = SVM + a log P - b G + c L; (a, b, c) chosen on validation (models on the first 50,000 training digits,
     scored on the last 10,000); then all models rebuilt on 60,000 and the test set scored once.

Requirements: Python 3.9+, numpy, scipy, scikit-learn, scikit-image, faiss-cpu   (pip install faiss-cpu scikit-image scikit-learn)
Usage:        python lambda_conn_mnist.py [--work DIR] [--mnist PATH_TO_mnist.npz] [--jobs N]
              Every stage is cached in the work folder, so an interrupted run continues where it stopped.
Expected:     topology vote alone 98.39% (161 errors); lambda-Conn alone 99.32% (68); SVM alone 99.47% (53);
              SVM + lambda-Conn 99.56% (44 errors).  Verified from scratch (empty folder, MNIST downloaded):
              about 40 minutes on 2 CPU cores, with about 6 GB of memory.
              k-means (FAISS) and the randomised PCA can differ slightly between machines and library versions,
              so a result within a few test digits of 44 is a faithful reproduction.
"""
import argparse, gzip, os, time, urllib.request
import numpy as np
from multiprocessing import Pool
from scipy import ndimage as ndi
from scipy.ndimage import affine_transform
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull
from skimage.feature import hog
from skimage.measure import find_contours
from skimage.morphology import skeletonize, disk

# =====================================================================================================================
# 1. Data
# =====================================================================================================================
MIRROR = 'https://raw.githubusercontent.com/fgnt/mnist/master'
FILES = ['train-images-idx3-ubyte', 'train-labels-idx1-ubyte', 't10k-images-idx3-ubyte', 't10k-labels-idx1-ubyte']

def load_mnist(path, work):
    if path and os.path.exists(path):
        D = np.load(path); return D['Xtr'].reshape(-1, 784), D['ytr'], D['Xte'].reshape(-1, 784), D['yte']
    raw = {}
    for f in FILES:
        p = os.path.join(work, f + '.gz')
        if not os.path.exists(p): print('  downloading', f); urllib.request.urlretrieve(f'{MIRROR}/{f}.gz', p)
        raw[f] = np.frombuffer(gzip.open(p).read(), np.uint8, offset=16 if 'images' in f else 8)
    return raw[FILES[0]].reshape(-1, 784), raw[FILES[1]], raw[FILES[2]].reshape(-1, 784), raw[FILES[3]]

def deskew(img):
    img = img.reshape(28, 28); c = np.mgrid[:28, :28]; tot = img.sum()
    m0, m1 = (c * img).sum((1, 2)) / tot
    a = ((c[0] - m0) * (c[1] - m1) * img).sum() / ((c[0] - m0) ** 2 * img).sum()
    A = np.array([[1, 0], [a, 1]]); off = np.array([m0, m1]) - A @ np.array([14, 14])
    return affine_transform(img, A, offset=off).ravel()

# =====================================================================================================================
# 2. HOG
# =====================================================================================================================
def f4(x): return hog(x.reshape(28, 28), block_norm='L2-Hys', orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2))
def f7(x): return hog(x.reshape(28, 28), block_norm='L2-Hys', orientations=12, pixels_per_cell=(7, 7), cells_per_block=(2, 2))
def hog_pair(x): return np.r_[f4(x), f7(x)]

# =====================================================================================================================
# 3. Topology vote: 220 structural features
# =====================================================================================================================
S8 = np.ones((3, 3), int); S4 = ndi.generate_binary_structure(2, 1)
_ii, _jj = np.mgrid[:28, :28]; _E = []
for _di, _dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
    _a = (_ii + _di < 28) & (_jj + _dj >= 0) & (_jj + _dj < 28)
    _E.append(np.stack([(_ii * 28 + _jj)[_a], ((_ii + _di) * 28 + _jj + _dj)[_a]], 1))
EDGES = np.concatenate(_E)

# ---- 3a. topo: pixel lambda-components, holes, ends, junctions ----------------------------------------------------
def lam_components(f, lam, fmin=0.1, minsize=3):
    v = f.ravel(); u, w = v[EDGES[:, 0]], v[EDGES[:, 1]]
    keep = (u > fmin) & (w > fmin) & (1 - np.abs(u - w) / (u + w + 1e-9) >= lam)
    G = coo_matrix((np.ones(keep.sum()), (EDGES[keep, 0], EDGES[keep, 1])), shape=(784, 784))
    n, lab = connected_components(G, directed=False)
    sizes = np.bincount(lab[v > fmin], minlength=n)
    return int((sizes >= minsize).sum())

def holes(fg, top, h):
    lab, n = ndi.label(~fg, S4)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    hs = []
    for k in range(1, n + 1):
        if k in border: continue
        area = (lab == k).sum()
        if area < 2: continue
        r = ndi.center_of_mass(lab == k)[0]
        hs.append((area, (r - top) / max(h, 1)))
    hs.sort(reverse=True)
    out = [len(hs), sum(a for a, _ in hs)]
    for k in range(2):
        out += list(hs[k]) if k < len(hs) else [0, -1]
    return out

def topo_feats(img):
    f = img.reshape(28, 28).clip(0, 1); F = []
    for tau in (0.2, 0.4, 0.6):
        fg = f > tau
        rows = np.where(fg.any(1))[0]; top, h = (rows[0], rows[-1] - rows[0]) if len(rows) else (0, 1)
        F.append(ndi.label(fg, S8)[1])
        F += holes(fg, top, h)
        F += holes(ndi.binary_closing(fg, S8), top, h)[:3]
        if tau == 0.4:
            cols = np.where(fg.any(0))[0]
            F += [h / max(cols[-1] - cols[0], 1) if len(cols) else 0]
            sk = skeletonize(fg)
            nb = ndi.convolve(sk.astype(int), S8, mode='constant') - 1
            F += [int((sk & (nb == 1)).sum()), int((sk & (nb >= 3)).sum())]
            er = np.where(sk & (nb == 1))[0]
            F += [int(((er - top) / max(h, 1) < t).sum()) for t in (1 / 3, 2 / 3)]
    for lam in (0.5, 0.7, 0.85):
        F.append(lam_components(f, lam))
    return np.array(F, float)

# ---- 3b. smoothness: loops and outline -----------------------------------------------------------------------------
def resample(c, step=1.0):
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    if seg[-1] < 6: return None
    s = np.arange(0, seg[-1], step)
    return np.c_[np.interp(s, seg, c[:, 0]), np.interp(s, seg, c[:, 1])]

def turning(p, k=3):
    a = p - np.roll(p, k, 0); b = np.roll(p, -k, 0) - p
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
    sgn = np.sign(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    return np.degrees(np.arccos(np.clip(cos, -1, 1))) * sgn

def corners(ang, thr=40):
    A = np.abs(ang); pk = (A >= np.roll(A, 1)) & (A >= np.roll(A, -1)) & (A > thr)
    return np.where(pk)[0]

def shape_stats(mask, sigma=0.7):
    if mask.sum() < 2: return [0, 0, 0, 0, 0, 0, 0, 0]
    m = np.pad(ndi.gaussian_filter(mask.astype(float), sigma), 2)
    cs = find_contours(m, 0.5)
    if not cs: return [0, 0, 0, 0, 0, 0, 0, 0]
    p = resample(max(cs, key=len))
    if p is None: return [1, 0, 0, 0, 0, 0, 0, 0]
    ang = turning(p); per = len(p); area = mask.sum()
    try: hull = ConvexHull(np.argwhere(mask)).volume if area >= 3 else area
    except Exception: hull = area
    return [1, per, 4 * np.pi * area / per ** 2, np.abs(ang).max(), np.abs(ang).mean(), ang.std(), len(corners(ang)), area / max(hull, 1)]

def outline_stats(f, tau=0.4):
    m = np.pad(ndi.gaussian_filter(f, 0.6), 2)
    cs = find_contours(m, tau)
    if not cs: return [0] * 9
    p = resample(max(cs, key=len))
    if p is None: return [0] * 9
    ang = turning(p); A = np.abs(ang); cn = corners(ang)
    r0, r1 = p[:, 0].min(), p[:, 0].max(); top = p[:, 0] < (r0 + r1) / 2
    return [len(p), A.max(), A.mean(), len(cn), int(top[cn].sum()), int((~top[cn]).sum()),
            A[top].mean() if top.any() else 0, A[~top].mean() if (~top).any() else 0, np.abs(ang.sum()) / 360]

def hole_masks(fg):
    lab, n = ndi.label(~fg, S4)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    hs = [(lab == k) for k in range(1, n + 1) if k not in border]
    return sorted(hs, key=lambda h: -h.sum())

def smooth_feats(img):
    f = img.reshape(28, 28).clip(0, 1); F = []
    for tau in (0.3, 0.5):
        fg = f > tau
        hs = hole_masks(fg);                                F += shape_stats(hs[0]) if hs else [0] * 8
        hc = hole_masks(ndi.binary_closing(fg, np.ones((3, 3))))
        F += shape_stats(hc[0]) if hc else [0] * 8
    F += outline_stats(f)
    return np.array(F, float)

# ---- 3c. fine shape: smoothness on a 4x upsampled digit, stem / crossbar / open top --------------------------------
def contour_stats(mask, k=6, thr=30, sigma=2.0):
    if mask.sum() < 20: return [0] * 8
    m = np.pad(ndi.gaussian_filter(mask.astype(float), sigma), 4)
    cs = find_contours(m, 0.5)
    if not cs: return [0] * 8
    p = resample(max(cs, key=len))
    if p is None or len(p) < 3 * k: return [1] + [0] * 7
    ang = turning(p, k); A = np.abs(ang); cn = corners(ang, thr)
    try: hull = ConvexHull(np.argwhere(mask)).volume
    except Exception: hull = mask.sum()
    top3 = np.sort(A[cn])[-3:].mean() if len(cn) else 0
    return [1, 4 * np.pi * mask.sum() / len(p) ** 2, A.max(), A.mean(), ang.std(), len(cn), top3, mask.sum() / max(hull, 1)]

def fine_smoothness(f):
    z = ndi.gaussian_filter(ndi.zoom(f, 4, order=1), 1.5); fg = z > 0.4; F = []
    hs = hole_masks(fg);                                  F += contour_stats(hs[0]) if hs else [0] * 8
    hc = hole_masks(ndi.binary_closing(fg, disk(5)));     F += contour_stats(hc[0]) if hc else [0] * 8
    rows = np.where(fg.any(1))[0]
    if len(rows):
        top = fg.copy(); top[(rows[0] + rows[-1]) // 2:] = False
        F += contour_stats(ndi.binary_fill_holes(top))[1:7]
    else: F += [0] * 6
    return F

def stem_crossbar(f, tau=0.4):
    fg = f > tau
    rows = np.where(fg.any(1))[0]; cols = np.where(fg.any(0))[0]
    if len(rows) < 4: return [0] * 11
    r0, r1 = rows[0], rows[-1]; h = max(r1 - r0, 1); mid = r0 + h // 2
    colsum = fg[mid:].sum(0); c = colsum.argmax()
    stem = np.where(colsum >= 0.5 * colsum[c])[0]; cl, cr = stem.min(), stem.max()
    upper = fg[r0:r0 + int(0.6 * h) + 1]
    right = upper[:, cr + 2:] if cr + 2 < 28 else np.zeros((1, 1), bool)
    right_ext = (np.where(right.any(0))[0].max() + 1) if right.any() else 0
    right_ink = right.sum()
    st = np.where(fg[:, cl:cr + 1].any(1))[0]; stem_top = st[0] if len(st) else r1
    lt = np.where(fg[:, :max(cl - 1, 0)].any(1))[0]; left_top = lt[0] if len(lt) else r1
    runs = max(ndi.label(fg[r])[1] for r in range(r0, min(r0 + 4, 28)))
    runs_q = max(ndi.label(fg[r])[1] for r in range(r0, r0 + max(h // 3, 1)))
    hs = hole_masks(fg); hole_top = hole_right = -1
    if hs:
        hr, hc = np.where(hs[0]); hole_top = (hr.min() - stem_top) / h; hole_right = (hc.max() - cr)
    span = 0
    for r in range(r0, r1 + 1):
        lab, n = ndi.label(fg[r])
        if n and lab[c]:
            xs = np.where(lab == lab[c])[0]; span = max(span, xs.max() - cr)
    return [right_ext, right_ink, (left_top - stem_top) / h, runs, runs_q, hole_top, hole_right,
            span, (stem_top - r0) / h, (cr - cl + 1), (c - cols[0]) / max(cols[-1] - cols[0], 1)]

def shape2_feats(img):
    f = img.reshape(28, 28).clip(0, 1)
    return np.array(fine_smoothness(f) + stem_crossbar(f), float)

# ---- 3d. hole curve by the corner formula h = 1 + (|inward| - |outward|) / 4 (4-connectivity) ----------------------
def corner_holes(B):
    P = np.pad(B, ((0, 0), (1, 1), (1, 1))).astype(np.int8)
    a, b, c, d = P[:, :-1, :-1], P[:, :-1, 1:], P[:, 1:, :-1], P[:, 1:, 1:]
    s = a + b + c + d
    inward = (s == 3).sum((1, 2))
    diag = ((s == 2) & (a == d)).sum((1, 2))
    outward = (s == 1).sum((1, 2)) + 2 * diag
    return 1 + (inward - outward) / 4

TAUS = np.round(np.linspace(0.1, 0.9, 17), 2)
def hole_curve(X):
    I = X.reshape(-1, 28, 28)
    return np.stack([corner_holes(I > t) for t in TAUS], 1)

# ---- 3e. human-intent tracking: distance-ordered thinning, spur pruning, depth-first tracking, turns, lambda score ---
SCALE = 2; METRIC = 'taxicab'
N8 = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]

def _simple_lut():
    lut = np.zeros(256, bool)
    for code in range(256):
        m = np.zeros((3, 3), bool)
        for b, (dr, dc) in enumerate(N8):
            m[1 + dr, 1 + dc] = (code >> b) & 1
        if m.sum() == 0: continue
        c8 = ndi.label(m, np.ones((3, 3)))[1]
        bg = ~m; bg[1, 1] = False
        lab, _ = ndi.label(bg, S4)
        b4 = len({lab[1 + dr, 1 + dc] for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))} - {0})
        lut[code] = (c8 == 1) and (b4 == 1)
    return lut
LUT = _simple_lut()

def code_at(B, r, c):
    k = 0
    for b, (dr, dc) in enumerate(N8):
        if B[r + dr, c + dc]: k |= 1 << b
    return k

def distance_thin(fg, metric=METRIC):
    B = np.pad(fg, 2).copy()
    D = ndi.distance_transform_cdt(B, metric=metric)
    changed = True
    while changed:
        changed = False
        for d in np.unique(D[B]):
            for r, c in zip(*np.where(B & (D == d))):
                k = code_at(B, r, c)
                if bin(k).count('1') <= 1 or not LUT[k]: continue
                B[r, c] = False; changed = True
    return B[2:-2, 2:-2], D[2:-2, 2:-2]

def neighbours(S, p):
    r, c = p; H, W = S.shape
    return [(r + dr, c + dc) for dr, dc in N8 if 0 <= r + dr < H and 0 <= c + dc < W and S[r + dr, c + dc]]

def prune_spurs(S, min_len):
    S = S.copy()
    for _ in range(2):
        for e in [tuple(p) for p in np.argwhere(S) if len(neighbours(S, tuple(p))) == 1]:
            path, cur, prev = [e], e, None
            while True:
                nb = [q for q in neighbours(S, cur) if q != prev]
                if len(nb) != 1 or len(path) > min_len: break
                if len(neighbours(S, nb[0])) >= 3: break
                prev, cur = cur, nb[0]; path.append(cur)
            if len(path) <= min_len and len(neighbours(S, path[-1])) >= 2 and S.sum() > len(path) + 3:
                ends_at_junction = any(len(neighbours(S, q)) >= 3 for q in neighbours(S, path[-1]) if q not in path)
                if ends_at_junction:
                    for q in path: S[q] = False
    return S

def track(S):
    pts = [tuple(p) for p in np.argwhere(S)]
    ends = [p for p in pts if len(neighbours(S, p)) == 1]
    visited = set(); runs = []; revisits = 0; backs = [0]; pieces = 0; order_ends = []
    while len(visited) < len(pts):
        left = [p for p in (ends or pts) if p not in visited] or [p for p in pts if p not in visited]
        start = min(left, key=lambda p: p[0] + 0.3 * p[1])
        pieces += 1; stack = [start]; visited.add(start); run = [start]; heading = None; back = 0
        while stack:
            cur = stack[-1]
            nb = [q for q in neighbours(S, cur) if q not in visited]
            if nb:
                if run[-1] != cur:
                    runs.append(run); run = [cur]; backs.append(back); back = 0
                    heading = np.subtract(cur, stack[-2]) if len(stack) >= 2 else None
                if heading is not None:
                    nb.sort(key=lambda q: -np.dot(np.subtract(q, cur), heading) / np.hypot(*np.subtract(q, cur)))
                nxt = nb[0]; visited.add(nxt); stack.append(nxt)
                run.append(nxt)
                k = min(len(run) - 1, 3); heading = np.subtract(run[-1], run[-1 - k])
            else:
                stack.pop(); back += 1 if stack else 0
                if len(neighbours(S, cur)) == 1 and cur != start: order_ends.append(cur)
        runs.append(run)
        if len(backs) < len(runs): backs.append(0)
    revisits = sum(b for b, r in zip(backs, runs) if len(r) > 3 * SCALE and r is not runs[0])
    return runs, revisits, pieces, ends, order_ends

def turning_events(run, k):
    p = np.array(run, float)
    if len(p) < 2 * k + 1: return np.zeros(0)
    a = p[k:-k] - p[:-2 * k]; b = p[2 * k:] - p[k:-k]
    ax, ay, bx, by = a[:, 1], a[:, 0], b[:, 1], b[:, 0]
    cross = ax * by - ay * bx; dot = ax * bx + ay * by
    return np.degrees(np.arctan2(cross, dot))

def peaks(T, lo):
    A = np.abs(T); pk = []
    for i in range(len(A)):
        if A[i] >= lo and A[i] == A[max(0, i - 3):i + 4].max(): pk.append(i)
    return pk

def reversals(run, axis, hyst):
    seq = []; anchor = run[0][axis]; cur = None
    for q in run[1:]:
        d = q[axis] - anchor
        if abs(d) >= hyst:
            s = 1 if d > 0 else -1
            if s != cur: seq.append(s); cur = s
            anchor = q[axis]
        elif cur is not None and (q[axis] - anchor) * cur > 0: anchor = q[axis]
    return seq

INTENT_NAMES = ['ends', 'junctions', 'length', 'revisit_ratio', 'pieces', 'runs',
                'sharp', 'half_sharp', 'turning_steps', 'sharp_left', 'sharp_right', 'half_left', 'half_right',
                'lambda', 'total_turn', 'net_turn', 'x_reversals', 'first_x_dir', 'y_reversals', 'first_y_dir',
                'end_dx', 'end_dy', 'start_x', 'start_y', 'end_x', 'end_y',
                'width_mean', 'width_std', 'first_dy', 'first_dx', 'last_dy', 'last_dx', 'max_turn', 'max_turn_side', 'other_turn']

def intent_feats(img, scale=SCALE, metric=METRIC):
    f = img.reshape(28, 28).clip(0, 1)
    if scale > 1: f = ndi.zoom(f, scale, order=1)
    fg = f > 0.4
    if fg.sum() < 4: return np.zeros(35)
    S, D = distance_thin(fg, metric)
    S = prune_spurs(S, 3 * scale)
    rows, cols = np.where(fg); h = max(np.ptp(rows), 1); w = max(np.ptp(cols), 1); r0, c0 = rows.min(), cols.min()
    runs, revisits, pieces, ends, order_ends = track(S)
    k = 2 * scale
    sharp = half = gentle_steps = 0; sharp_l = sharp_r = half_l = half_r = 0; tot = net = 0.0
    xs, ys = [], []; allT = []
    for run in runs:
        T = turning_events(run, k)
        if len(T):
            allT.append(T); tot += np.abs(T).sum() / k; net += T.sum() / k
            gentle_steps += int((np.abs(T) >= 20).sum())
            for i in peaks(T, 45):
                big = abs(T[i]) >= 70
                sharp += big; half += not big
                if T[i] > 0: sharp_r += big; half_r += not big
                else:        sharp_l += big; half_l += not big
        xs += reversals(run, 1, 2 * scale); ys += reversals(run, 0, 2 * scale)
    allT = np.concatenate(allT) if allT else np.zeros(1); o = np.argsort(-np.abs(allT))
    m1 = allT[o[0]]; m2 = allT[o[min(len(o) - 1, 8)]] if len(o) > 8 else 0
    lam = 1 - 0.01 * gentle_steps - 0.125 * half - 0.25 * sharp
    main = max(runs, key=len); s, e = main[0], main[-1]
    if order_ends: e = order_ends[0]
    widths = 2 * D[S] - 1
    first = np.subtract(main[min(len(main) - 1, 3 * scale)], main[0]); last = np.subtract(main[-1], main[max(0, len(main) - 1 - 3 * scale)])
    nrm = lambda v: v / (np.hypot(*v) + 1e-9)
    first, last = nrm(first), nrm(last)
    x_rev = max(len(xs) - 1, 0); y_rev = max(len(ys) - 1, 0)
    return np.array([
        len(ends), sum(len(neighbours(S, tuple(p))) >= 3 for p in np.argwhere(S)), S.sum() / scale,
        revisits / max(S.sum(), 1), pieces, len(runs),
        sharp, half, gentle_steps, sharp_l, sharp_r, half_l, half_r, lam, tot / 360, net / 360,
        x_rev, xs[0] if xs else 0, y_rev, ys[0] if ys else 0,
        abs(e[1] - s[1]) / w, abs(e[0] - s[0]) / h, (s[1] - c0) / w, (s[0] - r0) / h, (e[1] - c0) / w, (e[0] - r0) / h,
        widths.mean() / scale, widths.std() / scale, first[0], first[1], last[0], last[1], abs(m1), np.sign(m1), m2], float)

# ---- 3f. bars and junctions by band ----------------------------------------------------------------------------------
def bar_feats(img):
    f = ndi.zoom(img.reshape(28, 28), 2, order=1); fg = f > 0.4
    if fg.sum() < 4: return np.zeros(22)
    S, _ = distance_thin(fg); S = prune_spurs(S, 6)
    rows, cols = np.where(fg); r0, c0 = rows.min(), cols.min(); h, w = max(np.ptp(rows), 1), max(np.ptp(cols), 1)
    rel = lambda p: ((p[0] - r0) / h, (p[1] - c0) / w)
    pts = [tuple(p) for p in np.argwhere(S)]; deg = {p: len(neighbours(S, p)) for p in pts}
    ends = [p for p in pts if deg[p] == 1]
    J = np.zeros_like(S)
    for p in pts:
        if deg[p] >= 3: J[p] = True
    lab, nj = ndi.label(J, np.ones((3, 3)))
    juncs = []
    for i in range(1, nj + 1):
        cl = np.argwhere(lab == i); ring = set()
        for p in map(tuple, cl):
            ring |= {q for q in neighbours(S, p) if not J[q]}
        juncs.append((cl.mean(0), len(ring)))
    band = lambda r: 0 if r < 0.35 else (2 if r > 0.65 else 1)
    eb = [band(rel(p)[0]) for p in ends]; jb = [band(rel(c)[0]) for c, _ in juncs]
    def leave_dir(e, n=6):
        path, prev, cur = [e], None, e
        for _ in range(n):
            nb = [q for q in neighbours(S, cur) if q != prev]
            if not nb: break
            prev, cur = cur, nb[0]; path.append(cur)
        v = np.subtract(path[-1], path[0]); v = v / (np.hypot(*v) + 1e-9); return v[1], v[0]
    top = min(ends, key=lambda p: p[0]) if ends else None; bot = max(ends, key=lambda p: p[0]) if ends else None
    tdx, tdy = leave_dir(top) if top else (0, 0); bdx, bdy = leave_dir(bot) if bot else (0, 0)
    hiJ = min(juncs, key=lambda j: j[0][0]) if juncs else None; loJ = max(juncs, key=lambda j: j[0][0]) if juncs else None
    return np.array([
        len(ends), eb.count(0), eb.count(1), eb.count(2), nj, jb.count(0), jb.count(1), jb.count(2),
        max([k for _, k in juncs], default=0), sum(k >= 4 for _, k in juncs),
        rel(top)[0] if top else 1, rel(top)[1] if top else 0.5, tdx, tdy,
        rel(bot)[0] if bot else 0, rel(bot)[1] if bot else 0.5, bdx, bdy,
        rel(hiJ[0])[0] if hiJ else -1, rel(hiJ[0])[1] if hiJ else -1,
        rel(loJ[0])[0] if loJ else -1, (rel(bot)[0] - rel(loJ[0])[0]) if (bot and loJ) else -1], float)

# ---- 3g. ends and loops ----------------------------------------------------------------------------------------------
def end_loop_feats(img):
    f = ndi.zoom(img.reshape(28, 28), 2, order=1); fg = f > 0.4
    if fg.sum() < 4: return np.zeros(9)
    S, _ = distance_thin(fg); S = prune_spurs(S, 6)
    rows, cols = np.where(fg); r0, c0 = rows.min(), cols.min(); h, w = max(np.ptp(rows), 1), max(np.ptp(cols), 1)
    diag = np.hypot(h, w)
    E = np.array([p for p in np.argwhere(S) if len(neighbours(S, tuple(p))) == 1])
    n = len(E)
    if n >= 2:
        d = np.hypot(*(E[:, None, :] - E[None, :, :]).transpose(2, 0, 1)); np.fill_diagonal(d, np.inf); close = d.min() / diag
    else: close = 1.0 if n == 1 else 0.0
    top_end = (E[:, 0].min() - r0) / h if n else 1.0
    lab, k = ndi.label(~fg, ndi.generate_binary_structure(2, 1))
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    holes_ = [lab == i for i in range(1, k + 1) if i not in border and (lab == i).sum() >= 4]
    if holes_:
        H = max(holes_, key=lambda m: m.sum()); hr, hc = np.where(H)
        hole = [H.sum() / (h * w), (hr.mean() - r0) / h, (hr.min() - r0) / h, np.ptp(hr) / h]
    else: hole = [0, -1, -1, 0]
    return np.array([n, close, top_end, int(n == 1), int(n == 0)] + hole, float)

# ---- 3h. place of the sharpest turn ----------------------------------------------------------------------------------
def turn_place(img, k=4):
    f = ndi.zoom(img.reshape(28, 28), 2, order=1); fg = f > 0.4
    if fg.sum() < 4: return np.zeros(12)
    S, _ = distance_thin(fg); S = prune_spurs(S, 6); runs = track(S)[0]
    rows, cols = np.where(fg); r0, c0 = rows.min(), cols.min(); h, w = max(np.ptp(rows), 1), max(np.ptp(cols), 1)
    turns = []
    for run in runs:
        T = turning_events(run, k)
        for i in peaks(T, 30):
            p = run[i + k]; a = np.subtract(run[i + k], run[i]); bvec = np.subtract(run[min(i + 2 * k, len(run) - 1)], run[i + k])
            nrm = lambda v: v / (np.hypot(*v) + 1e-9)
            turns.append((abs(T[i]), T[i], (p[0] - r0) / h, (p[1] - c0) / w, nrm(a), nrm(bvec)))
    if not turns: return np.zeros(12)
    turns.sort(key=lambda t: -t[0]); t1 = turns[0]
    low = [t for t in turns if t[2] > 0.65 and t[0] >= 45]; high = [t for t in turns if t[2] < 0.35 and t[0] >= 45]
    return np.array([t1[0], np.sign(t1[1]), t1[2], t1[3], t1[5][1], t1[5][0], t1[4][1], t1[4][0],
                     len(low), len(high), max([t[0] for t in low], default=0), max([t[0] for t in high], default=0)])

# ---- 3i. smoothness cues (2 vs 7): extra ends and junctions in the middle band ----------------------------------------
def smooth27_feats(img):
    f = ndi.zoom(img.reshape(28, 28), 2, order=1); fg = f > 0.4
    if fg.sum() < 4: return np.zeros(7)
    S, _ = distance_thin(fg); S = prune_spurs(S, 6)
    rows = np.where(fg.any(1))[0]; r0, h = rows[0], max(np.ptp(rows), 1)
    pts = [tuple(p) for p in np.argwhere(S)]; deg = {p: len(neighbours(S, p)) for p in pts}
    mid = lambda p: 0.25 <= (p[0] - r0) / h <= 0.75
    ends = [p for p in pts if deg[p] == 1]; junc = [p for p in pts if deg[p] >= 3]
    J = np.zeros_like(S)
    for p in junc: J[p] = True
    nj = ndi.label(J, np.ones((3, 3)))[1]
    Jm = np.zeros_like(S)
    for p in junc:
        if mid(p): Jm[p] = True
    njm = ndi.label(Jm, np.ones((3, 3)))[1]
    return np.array([len(ends), sum(mid(p) for p in ends), nj, njm, max(len(ends) - 2, 0), int(nj > 0), int(njm > 0)], float)

# ---- 3j. ending parts: topmost and bottommost stroke ends ------------------------------------------------------------
def ends_feats(img):
    f = ndi.zoom(img.reshape(28, 28), 2, order=1); fg = f > 0.4
    if fg.sum() < 4: return np.zeros(6)
    S, _ = distance_thin(fg); S = prune_spurs(S, 6)
    cols = np.where(fg.any(0))[0]; rows = np.where(fg.any(1))[0]; w = max(np.ptp(cols), 1); h = max(np.ptp(rows), 1)
    E = [tuple(p) for p in np.argwhere(S) if len(neighbours(S, tuple(p))) == 1]
    if len(E) < 2: return np.array([len(E), 0, 0, 0, 0, 0], float)
    top = min(E, key=lambda p: p[0]); bot = max(E, key=lambda p: p[0])
    dx = (bot[1] - top[1]) / w
    return np.array([len(E), dx, abs(dx), (bot[0] - top[0]) / h, (top[1] - cols[0]) / w, (bot[1] - cols[0]) / w])

FEATURE_GROUPS = [('topo', topo_feats), ('smooth', smooth_feats), ('shape2', shape2_feats), ('corner', None),
                  ('intent', intent_feats), ('bars', bar_feats), ('endloop', end_loop_feats), ('turnplace', turn_place),
                  ('smooth27', smooth27_feats), ('ends27', ends_feats)]

# =====================================================================================================================
# 4. Geometric votes: alpha, k-means pyramid, strongest link and soft lambda-sum
# =====================================================================================================================
def alpha(A, B):
    na = np.linalg.norm(A, axis=1)[:, None]; nb = np.linalg.norm(B, axis=1)[None]
    return np.sqrt(np.maximum(na ** 2 + nb ** 2 - 2 * A @ B.T, 0)) / (na + nb + 1e-9)

def km(Z, k, seed=0):
    import faiss
    k = min(k, len(Z))
    if k == len(Z): return np.asarray(Z, dtype='float32')
    m = faiss.Kmeans(Z.shape[1], k, niter=25, seed=seed); m.train(np.ascontiguousarray(Z, dtype='float32')); return m.centroids

def soft_geometric(Xa, ya, Q, B=20, M=10, K=10, BETA=8):
    """Two-level pyramid per class (10 centres -> 10 leaves each); a query is routed by alpha to the 20 nearest centres and
    the 10 nearest of their leaves; among the real training vectors in those leaves, per class:
    G = strongest link (min alpha); L = log sum over the K strongest links of w^BETA, w = exp(-(alpha / s)^2),
    s = the query's 7th smallest alpha."""
    L1, L2, par = [], [], []
    for c in range(10):
        Zc = Xa[ya == c]; C1 = km(Zc, 10); a1 = np.concatenate([alpha(Zc[s:s + 20000], C1).argmin(1) for s in range(0, len(Zc), 20000)])
        for j in range(len(C1)):
            L1.append(C1[j])
            for q in km(Zc[a1 == j], 10, seed=j): L2.append(q); par.append(len(L1) - 1)
    L1, L2, par = np.array(L1), np.array(L2), np.array(par)
    leaf = np.concatenate([alpha(Xa[s:s + 20000], L2).argmin(1) for s in range(0, len(Xa), 20000)])
    order = np.argsort(leaf, kind='stable'); starts = np.searchsorted(leaf[order], np.arange(len(L2) + 1))
    A1 = alpha(Q, L1); G = np.ones((len(Q), 10)); S = np.full((len(Q), 10), -60.0)
    for t in range(len(Q)):
        kids = np.where(np.isin(par, np.argsort(A1[t])[:B]))[0]
        lv = kids[np.argsort(alpha(Q[t:t + 1], L2[kids])[0])[:M]]
        cand = np.concatenate([order[starts[l]:starts[l + 1]] for l in lv]); a = alpha(Q[t:t + 1], Xa[cand])[0]; yc = ya[cand]
        sx = np.sort(a)[min(6, len(a) - 1)] + 1e-9; w = np.exp(-(a / sx) ** 2)
        for c in range(10):
            m = yc == c
            if not m.any(): continue
            G[t, c] = a[m].min(); S[t, c] = np.log((np.sort(w[m])[::-1][:K] ** BETA).sum() + 1e-26)
    return G, S

def shift(img, dr, dc):
    a = img.reshape(28, 28); o = np.zeros_like(a)
    o[max(dr, 0):28 + min(dr, 0), max(dc, 0):28 + min(dc, 0)] = a[max(-dr, 0):28 + min(-dr, 0), max(-dc, 0):28 + min(-dc, 0)]
    return o.ravel()
def rot(img, a): return ndi.rotate(img.reshape(28, 28), a, reshape=False, order=1).ravel()
SH8 = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]

# =====================================================================================================================
# 5. Pipeline
# =====================================================================================================================
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--work', default='lambda_conn_work'); ap.add_argument('--mnist', default='')
    ap.add_argument('--jobs', type=int, default=max(1, min(os.cpu_count() or 1, 8))); args = ap.parse_args()
    W = args.work; os.makedirs(W, exist_ok=True); J = args.jobs; t0 = time.time(); N = 50000
    path = lambda n: os.path.join(W, n)
    log = lambda s: print(f'[{time.time() - t0:6.0f}s] {s}', flush=True)
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    from sklearn.svm import SVC

    # ---- data, deskew, HOG
    if not os.path.exists(path('deskew.npz')):
        Xr, y, Xter, yte = load_mnist(args.mnist, W)
        with Pool(J) as p:
            X = np.array(p.map(deskew, Xr / 255., chunksize=1000)); Xte = np.array(p.map(deskew, Xter / 255., chunksize=1000))
        np.savez_compressed(path('deskew.npz'), Xtr=X, ytr=y, Xte=Xte, yte=yte); log('deskewed')
    D = np.load(path('deskew.npz')); X, y, Xte, yte = D['Xtr'], D['ytr'], D['Xte'], D['yte']; yv = y[N:]
    if not os.path.exists(path('hog.npz')):
        with Pool(J) as p:
            h4tr = np.array(p.map(f4, X, chunksize=1000), 'float32'); h4te = np.array(p.map(f4, Xte, chunksize=1000), 'float32')
            h7tr = np.array(p.map(f7, X, chunksize=1000), 'float32'); h7te = np.array(p.map(f7, Xte, chunksize=1000), 'float32')
        np.savez_compressed(path('hog.npz'), h4tr=h4tr, h4te=h4te, h7tr=h7tr, h7te=h7te); log('HOG')
    H = np.load(path('hog.npz'))

    # ---- topology features (220)
    parts_tr, parts_te = [], []
    for name, fn in FEATURE_GROUPS:
        if not os.path.exists(path(f'f_{name}.npz')):
            if fn is None: Ftr, Fte = hole_curve(X), hole_curve(Xte)
            else:
                with Pool(J) as p: Ftr = np.array(p.map(fn, X, chunksize=300)); Fte = np.array(p.map(fn, Xte, chunksize=300))
            np.savez_compressed(path(f'f_{name}.npz'), tr=Ftr, te=Fte); log(f'features {name}: {Ftr.shape[1]}')
        F = np.load(path(f'f_{name}.npz')); parts_tr.append(F['tr']); parts_te.append(F['te'])
    Ttr, Tte = np.hstack(parts_tr), np.hstack(parts_te); log(f'topology features: {Ttr.shape[1]}')

    # ---- PCA-200 of (0.5 pixels, HOG 4, HOG 7), fitted on the first 50,000
    V = np.hstack([0.5 * X, H['h4tr'], H['h7tr']]).astype('float32'); Vte = np.hstack([0.5 * Xte, H['h4te'], H['h7te']]).astype('float32')
    pca = PCA(200, random_state=0).fit(V[:N]); comps = pca.components_.astype('float32')

    # ---- geometric votes (pyramid on the uncentred projection, training digits + 10 copies)
    if not os.path.exists(path('geo.npz')):
        P0, Pte0 = V @ comps.T, Vte @ comps.T
        if not os.path.exists(path('aug.npy')):
            aug = []
            for kind, p_ in [('s', d) for d in SH8] + [('r', 8), ('r', -8)]:
                imgs = np.array([shift(x, *p_) if kind == 's' else rot(x, p_) for x in X], 'float32')
                with Pool(J) as p: Hh = np.array(p.map(hog_pair, imgs, chunksize=1000), 'float32')
                aug.append(np.hstack([0.5 * imgs, Hh]) @ comps.T); log(f'  copy {kind}{p_}')
            np.save(path('aug.npy'), np.array(aug, 'float32'))
        AUG = np.load(path('aug.npy'))
        Gv, Lv = soft_geometric(np.vstack([P0[:N]] + [A[:N] for A in AUG]), np.tile(y[:N], 11), P0[N:]); log('geometric votes, validation')
        Gt, Lt = soft_geometric(np.vstack([P0] + list(AUG)), np.tile(y, 11), Pte0); log('geometric votes, test')
        np.savez(path('geo.npz'), Gv=Gv, Gt=Gt, Lv=Lv, Lt=Lt); del AUG
    g = np.load(path('geo.npz')); Gv, Gt, Lv, Lt = g['Gv'], g['Gt'], g['Lv'], g['Lt']

    # ---- virtual SVM (centred PCA-200; support vectors + 8 shifts + 2 rotations)
    P, Pte = pca.transform(V).astype('float32'), pca.transform(Vte).astype('float32'); g0 = 1 / (P.shape[1] * P[:N].var())
    del V, Vte                                            # free memory before the SVM stage
    for which, n, Q in (('val', N, P[N:]), ('test', 60000, Pte)):
        if os.path.exists(path(f'svm_{which}.npy')): continue
        sv = SVC(C=10, gamma=g0).fit(P[:n], y[:n]).support_; log(f'SVM {which}: {len(sv)} support vectors')
        jobs = [('s', d, i) for d in SH8 for i in sv] + [('r', a, i) for a in (8, -8) for i in sv]
        Pv = []
        with Pool(J) as p:
            for s0 in range(0, len(jobs), 10000):              # in chunks, to keep memory low
                virt = np.array([shift(X[i], *d) if k == 's' else rot(X[i], d) for k, d, i in jobs[s0:s0 + 10000]])
                Hh = np.array(p.map(hog_pair, virt, chunksize=500), 'float32')
                Pv.append(pca.transform(np.hstack([0.5 * virt, Hh]).astype('float32')))
        Pv = np.vstack(Pv); del virt, Hh
        m = SVC(C=10, gamma=g0, decision_function_shape='ovr').fit(np.vstack([P[sv], Pv]), np.tile(y[sv], 11))
        np.save(path(f'svm_{which}.npy'), m.decision_function(Q)); log(f'virtual SVM {which}')
    Sv, St = np.load(path('svm_val.npy')), np.load(path('svm_test.npy'))

    # ---- topology vote and fusion
    Pv_ = np.log(HGB(max_iter=300, learning_rate=0.1, random_state=0).fit(Ttr[:N], y[:N]).predict_proba(Ttr[N:]) + 1e-6)
    Pt_ = np.log(HGB(max_iter=300, learning_rate=0.1, random_state=0).fit(Ttr, y).predict_proba(Tte) + 1e-6)
    acc = lambda p, t: 100 * (p == t).mean(); err = lambda p: int((p != yte).sum())
    o = max((acc((Sv + a * Pv_ - b * Gv + c * Lv).argmax(1), yv), -a, -b, -c, a, b, c)
            for a in np.r_[0:1.01:0.1] for b in (0, 10, 20) for c in (0, .5, 1))
    a, b, c = o[4], o[5], o[6]; pred = (St + a * Pt_ - b * Gt + c * Lt).argmax(1)
    gb, gc = max(((b_, c_) for b_ in np.r_[0:400:10] for c_ in (0, .25, .5, 1, 2, 3, 5, 8)),
                 key=lambda t: acc((Pv_ - t[0] * Gv + t[1] * Lv).argmax(1), yv))
    alone = (Pt_ - gb * Gt + gc * Lt).argmax(1)
    print('\n================ MNIST test (10,000 digits) ================')
    print(f'topology vote alone                 {acc(Pt_.argmax(1), yte):.2f}%  ({err(Pt_.argmax(1))} errors)')
    print(f'lambda-Conn alone (no SVM)          {acc(alone, yte):.2f}%  ({err(alone)} errors)')
    print(f'pixel/HOG virtual SVM alone         {acc(St.argmax(1), yte):.2f}%  ({err(St.argmax(1))} errors)')
    print(f'SVM + lambda-Conn                   {acc(pred, yte):.2f}%  ({err(pred)} errors)'
          f'   [weights on validation: topology {a:.1f}, strongest link {b}, soft lambda-sum {c}; validation {o[0]:.2f}%]')
    np.save(path('pred_test.npy'), pred); log('done')

if __name__ == '__main__':
    main()
