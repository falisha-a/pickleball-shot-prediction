"""Ball candidates per frame from a 1080p clip (processed at 960x540)."""
import subprocess, sys, numpy as np, cv2
def frames(path, t0, t1, W=960, H=540, fps=None):
    vf = f"scale={W}:{H}" if fps is None else f"fps={fps},scale={W}:{H}"
    cmd = ["ffmpeg", "-v", "error", "-ss", str(t0), "-t", str(t1 - t0), "-i", path, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10**8)
    n = W * H * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n: break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
def cands(prev, cur, nxt):
    b, g, r = [cur[..., i].astype(np.int16) for i in range(3)]
    col = (r > 150) & (g > 150) & (b < 135) & (g - b > 50)       # yellow ball
    g0, g1, g2 = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.int16) for x in (prev, cur, nxt)]
    mot = (np.abs(g1 - g0) > 12) & (np.abs(g1 - g2) > 12)
    m = (col & mot).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        a = st[i, 4]; w, hh = st[i, 2], st[i, 3]
        if 2 <= a <= 150 and w <= 24 and hh <= 24:
            out.append((cen[i][0], cen[i][1], a))
    return out
if __name__ == "__main__":
    path, t0, t1, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    fps = 30000 / 1001
    buf = []; rows = []
    for k, f in enumerate(frames(path, t0, t1)):
        buf.append(f)
        if len(buf) == 3:
            t = t0 + (k - 1) / fps
            for x, y, a in cands(*buf): rows.append((t, x, y, a))
            buf.pop(0)
    np.save(out, np.array(rows, np.float32)); print(len(rows), "candidates")
