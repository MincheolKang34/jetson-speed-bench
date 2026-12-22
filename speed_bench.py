"""Jetson 속도 측정: 같은 사진 폴더로 워밍업 뒤 N장 평균 ms·FPS·메모리를 잰다.

측정:  python3 speed_bench.py --model models/n_f10_all_best.pt --imgsz 640
비교:  python3 speed_bench.py --compare bench_out/A_boxes.json bench_out/B_boxes.json
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def mem_used_mb():
    # Jetson은 CPU·GPU가 메모리를 같이 쓰므로 시스템 전체 사용량으로 본다
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, val = line.split(":")
            info[key] = int(val.split()[0])
    return (info["MemTotal"] - info["MemAvailable"]) / 1024


def boxes_of(r):
    b = r.boxes
    return [[int(c), round(float(s), 3), [round(float(x), 1) for x in xyxy]]
            for c, s, xyxy in zip(b.cls, b.conf, b.xyxy)]


def bench(a):
    imgs = sorted(p for p in Path(a.src).iterdir()
                  if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    need = a.warmup + a.n
    if len(imgs) < need:
        raise SystemExit(f"사진이 {len(imgs)}장뿐입니다. {need}장이 필요해요.")
    imgs = imgs[:need]

    model_path = Path(a.model)
    tag = f"{model_path.stem}_{model_path.suffix.lstrip('.')}_{a.imgsz}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    base = mem_used_mb()
    model = YOLO(str(model_path), task="detect")
    peak = base
    pre = inf = post = wall = 0.0
    saved = {}

    for i, p in enumerate(imgs):
        img = cv2.imread(str(p))
        # 사진 읽기(SD카드 속도)는 빼고 predict만 잰다
        t0 = time.perf_counter()
        r = model.predict(img, imgsz=a.imgsz, device=0, conf=a.conf, verbose=False)[0]
        dt = (time.perf_counter() - t0) * 1000
        peak = max(peak, mem_used_mb())

        if i < a.save:
            cv2.imwrite(str(out / f"{tag}_{p.stem}.jpg"), r.plot())
            saved[p.name] = boxes_of(r)
        if i < a.warmup:
            continue
        pre += r.speed["preprocess"]
        inf += r.speed["inference"]
        post += r.speed["postprocess"]
        wall += dt

    n = a.n
    row = {
        "model": model_path.name,
        "format": model_path.suffix.lstrip("."),
        "imgsz": a.imgsz,
        "preprocess_ms": round(pre / n, 1),
        "inference_ms": round(inf / n, 1),
        "postprocess_ms": round(post / n, 1),
        "wall_ms": round(wall / n, 1),
        "fps": round(1000 * n / wall, 1),
        "mem_peak_mb": round(peak),
        "mem_model_mb": round(peak - base),
        "images": n,
        "warmup": a.warmup,
        "note": a.note,
    }

    with open(out / f"{tag}_boxes.json", "w") as f:
        json.dump(saved, f, indent=1)
    csv_path = out / "results.csv"
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(row)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def compare(fa, fb, thr=0.5):
    with open(fa) as f:
        A = json.load(f)
    with open(fb) as f:
        B = json.load(f)
    for name, ba in A.items():
        if name not in B:
            continue
        bb = B[name]
        used, ious = set(), []
        for c, _, box in ba:
            best, bj = 0.0, None
            for j, (c2, _, box2) in enumerate(bb):
                if j in used or c2 != c:
                    continue
                v = iou(box, box2)
                if v > best:
                    best, bj = v, j
            if bj is not None and best >= thr:
                used.add(bj)
                ious.append(best)
        mean = f", 평균 IoU {sum(ious) / len(ious):.2f}" if ious else ""
        print(f"{name}: A {len(ba)}개 / B {len(bb)}개 / 같은 박스 {len(ious)}개{mean}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--src", default="bench/images")
    ap.add_argument("--out", default="bench_out")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--save", type=int, default=5, help="박스 비교용으로 저장할 앞쪽 사진 수")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--note", default="5W, micro-USB")
    ap.add_argument("--compare", nargs=2, metavar=("A_JSON", "B_JSON"))
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
    elif args.model:
        bench(args)
    else:
        ap.error("--model 또는 --compare 가 필요해요.")
