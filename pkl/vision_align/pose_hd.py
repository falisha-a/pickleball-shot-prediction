import sys, time, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); import ball_hd as B
from ultralytics import YOLO
path, t0, t1, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
step = int(sys.argv[5]) if len(sys.argv) > 5 else 1
imgsz = int(sys.argv[6]) if len(sys.argv) > 6 else 960
m = YOLO('yolo11n-pose.pt'); fps = 30000 / 1001
FR, BX, KP = [], [], []; buf = []; idx = []; T = time.time()
def flush():
    for k, r in zip(idx, m(buf, verbose=False, imgsz=imgsz, conf=0.25)):
        n = len(r.boxes); bx = np.zeros((n, 5), np.float32)
        if n: bx[:, :4] = r.boxes.xyxy.cpu().numpy(); bx[:, 4] = r.boxes.conf.cpu().numpy()
        kk = r.keypoints.data.cpu().numpy().astype(np.float16) if n else np.zeros((0, 17, 3), np.float16)
        FR.append(k); BX.append(bx); KP.append(kk)
    buf.clear(); idx.clear()
for k, f in enumerate(B.frames(path, t0, t1, 1920, 1080, fps=30000/1001/step)):
    buf.append(f); idx.append(t0 + k * step / fps)
    if len(buf) == 16: flush()
if buf: flush()
np.savez_compressed(out, t=np.array(FR), count=np.array([len(b) for b in BX]), boxes=np.concatenate(BX), kpts=np.concatenate(KP))
print(out, len(FR), round(time.time() - T), 's')
