import numpy as np
def hist_feats(th):
    q = (th // 64).astype(np.int32)            # 4 levels per channel
    idx = q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]
    H = np.zeros((len(th), 64), np.float32)
    for k in range(len(th)):
        H[k] = np.bincount(idx[k].ravel(), minlength=64)
    return H / H.sum(1, keepdims=True)
def main_view(vid, t0=None, t1=None):
    d = np.load(f"thumbs/{vid}_thumbs.npz"); fps = float(d["fps"]); t = d["frame"] / fps; th = d["thumbs"]
    H = hist_feats(th)
    ref = np.median(H, axis=0)
    dist = 0.5 * np.abs(H - ref).sum(1)        # total-variation distance, 0..1
    return t, dist
if __name__ == "__main__":
    import sys
    t, dist = main_view(sys.argv[1])
    print(np.percentile(dist, [10, 25, 50, 75, 85, 90, 95]).round(3))
    h, e = np.histogram(dist, bins=20, range=(0, 1)); print(h)
