# person detections in the far-court crop of a 1080p clip (boxes in full-frame 1080p coords)
import sys, time, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); import ball_hd as B
from ultralytics import YOLO
path, t0, t1, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
step = int(sys.argv[5]) if len(sys.argv) > 5 else 10
import os
X0, X1, Y0, Y1 = [int(v) for v in os.environ.get("CROP", "560,1440,0,400").split(",")]
m = YOLO('yolo11n-pose.pt'); fps = 30000 / 1001
FR, BX = [], []; buf = []; idx = []; T = time.time()
def flush():
    for k, r in zip(idx, m(buf, verbose=False, imgsz=896, conf=0.2)):
        n = len(r.boxes); bx = np.zeros((n, 5), np.float32)
        if n: bx[:, :4] = r.boxes.xyxy.cpu().numpy(); bx[:, 4] = r.boxes.conf.cpu().numpy()
        bx[:, [0, 2]] += X0; bx[:, [1, 3]] += Y0
        FR.append(k); BX.append(bx)
    buf.clear(); idx.clear()
for k, f in enumerate(B.frames(path, t0, t1, 1920, 1080, fps=30000/1001/step)):
    buf.append(np.ascontiguousarray(f[Y0:Y1, X0:X1])); idx.append(t0 + k * step / fps)
    if len(buf) == 16: flush()
if buf: flush()
np.savez_compressed(out, t=np.array(FR), count=np.array([len(b) for b in BX]), boxes=np.concatenate(BX))
print(out, len(FR), round(time.time() - T), 's')
