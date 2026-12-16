"""Cow detectors on the detector test images (every 20th frame of the test clips, ../detector_data/coco/test,
11 106 images) plus the precision/recall of their every-frame runs, in one table. generalises
../logs/rfdetr_table63.py, which filled the thesis table tab:rfdetr_test for RF-DETR large_v1).

    ../.venv-rfdetr/bin/python detector_image_eval.py predict rfdetr      ../runs/rfdetr/large_v1/checkpoint_best_total.pth --name rfdetr_large_v1
    ../.venv/bin/python        detector_image_eval.py predict yolo        ../runs/yolo/x_v1/weights/best.pt --name yolo_x_v1
    ../.venv-rfdetr/bin/python detector_image_eval.py predict rfdetr-coco coco --name rfdetr_large_coco
    ../.venv/bin/python        detector_image_eval.py predict yolo-coco   ../yolo26x.pt --name yolo26x_coco
    ../.venv-rfdetr/bin/python detector_image_eval.py score NAME [NAME ...]

predict: detector_video_eval.load_detector on every test image (threshold 0.001; the pretrained kinds keep only
COCO "cow") -> ../runs/video_eval/NAME/test_images_dets.json. score (needs rfdetr for its P/R sweep):
  every 20th frame: COCO mAP50:95/50/75 (pycocotools, maxDets 100), precision/recall the RF-DETR way (IoU-0.5
    greedy matching, confidence threshold 0..1 in steps of 0.01, P/R at the best F1), cows found (detection
    >= 0.5 at IoU >= 0.5), mAP50:95 per view
  every frame (if ../runs/video_eval/NAME/dets.csv.gz exists, from detector_video_eval.py predict):
    the same P/R + cows found on the clean frames of the test clips
-> ../runs/video_eval/NAME/detection_eval.json and a table on stdout.
CAUTION for the pretrained models: the GT has only the main cow (frames with other cows are left out of the
test images and of "clean" frames, but a cow at the edge or far behind can remain), so a correct detection of
an unlabelled cow counts as a false positive, and COCO's idea of a cow box (e.g. tail, partly hidden legs) may
differ from the reviewed boxes.
"""
import argparse
import contextlib
import gzip
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detector_video_eval as DV  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEST = ROOT / "detector_data" / "coco" / "test"




def iou1(b, g):
    ix = max(0, min(b[2], g[2]) - max(b[0], g[0])) * max(0, min(b[3], g[3]) - max(b[1], g[1]))
    return ix / ((b[2] - b[0]) * (b[3] - b[1]) + (g[2] - g[0]) * (g[3] - g[1]) - ix)


def coco_map(items):
    """items: list of (gts [[x1,y1,x2,y2]...], dets [[x1,y1,x2,y2,s]...])"""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = dict(images=[], annotations=[], categories=[{"id": 0, "name": "cow"}])
    dt, aid = [], 0
    for k, (gts, dets) in enumerate(items):
        gt["images"].append(dict(id=k))
        for x1, y1, x2, y2 in gts:
            gt["annotations"].append(dict(id=aid, image_id=k, category_id=0, bbox=[x1, y1, x2 - x1, y2 - y1],
                                          area=(x2 - x1) * (y2 - y1), iscrowd=0))
            aid += 1
        dt += [dict(image_id=k, category_id=0, bbox=[x1, y1, x2 - x1, y2 - y1], score=s) for x1, y1, x2, y2, s in dets]
    g = COCO()
    g.dataset = gt
    g.createIndex()
    e = COCOeval(g, g.loadRes(dt), "bbox")
    e.params.maxDets = [1, 10, 100]
    with contextlib.redirect_stdout(io.StringIO()):
        e.evaluate()
        e.accumulate()
        e.summarize()
    return dict(n=len(items), mAP_50_95=float(e.stats[0]), mAP_50=float(e.stats[1]), mAP_75=float(e.stats[2]))


def pr_sweep(items):
    """RF-DETR's precision/recall: greedy IoU-0.5 matching by score, best-F1 confidence threshold"""
    from rfdetr.evaluation.f1_sweep import sweep_confidence_thresholds  # only for score (.venv-rfdetr)
    scores, matches, total = [], [], 0
    for gts, dets in items:
        total += len(gts)
        used = set()
        for d in sorted(dets, key=lambda d: -d[4]):
            best, bj = 0.5, -1
            for j, g in enumerate(gts):
                if j not in used and (v := iou1(d, g)) >= best:
                    best, bj = v, j
            if bj >= 0:
                used.add(bj)
            scores.append(d[4])
            matches.append(1 if bj >= 0 else 0)
    data = [dict(scores=np.array(scores, float), matches=np.array(matches), ignore=np.zeros(len(scores), bool),
                 total_gt=total)]
    best = max(sweep_confidence_thresholds(data, np.linspace(0, 1, 101), [0]), key=lambda x: x["macro_f1"])
    return dict(precision=best["macro_precision"], recall=best["macro_recall"], f1=best["macro_f1"])


def found(items, conf=0.5):
    """share of GT cows with a detection >= conf at IoU >= 0.5 (detector_video_eval per_frame recall_50)"""
    hit = n = 0
    for gts, dets in items:
        for g in gts:
            n += 1
            hit += any(d[4] >= conf and iou1(d, g) >= 0.5 for d in dets)
    return hit / n



def images():
    js = json.load(open(TEST / "_annotations.coco.json"))
    anns = defaultdict(list)
    for a in js["annotations"]:
        x, y, w, h = a["bbox"]
        anns[a["image_id"]].append([x, y, x + w, y + h])
    return [(im["file_name"], anns[im["id"]]) for im in js["images"]]


def predict(a):
    from PIL import Image
    ims = images()
    out = DV.OUT / a.name / "test_images_dets.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    run = DV.load_detector(a.kind, a.weights, a.device)
    res = {}
    for k in range(0, len(ims), a.batch):
        batch = ims[k:k + a.batch]
        dets = run([np.asarray(Image.open(TEST / f).convert("RGB")) for f, _ in batch])
        for (f, _), (xyxy, conf) in zip(batch, dets):
            res[f] = [[*map(float, b), float(c)] for b, c in zip(xyxy, conf)]
        if k % (100 * a.batch) == 0:
            print(f"{k}/{len(ims)} images", flush=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.replace(out)
    print(len(res), "images ->", out)


def every_frame(name):
    f = DV.OUT / name / "dets.csv.gz"
    if not f.exists():
        return None
    _, clips, multi = DV.test_clips()
    done = set((DV.OUT / name / "done.txt").read_text().split())
    if {c["clip"] for c in clips} != done:
        return dict(error=f"{len(done)} clips done of {len(clips)}")
    vd = defaultdict(list)
    with gzip.open(f, "rt") as fh:
        for line in fh:
            c, j, x1, y1, x2, y2, s = line.split(",")
            vd[c, int(j)].append([float(x1), float(y1), float(x2), float(y2), float(s)])
    fr = []
    for c in clips:
        s = min(DV.SIZE / max(c["width"], c["height"]), 1.0)
        for j, (f_, x1, y1, x2, y2, interp, nb) in enumerate(c["boxes"]):
            if f_ in multi[c["video"]] or nb > 1 or interp:
                continue
            fr.append(([[x1 * s, y1 * s, x2 * s, y2 * s]], vd.get((c["clip"], j), [])))
    m = json.loads((DV.OUT / name / "metrics.json").read_text()) if (DV.OUT / name / "metrics.json").exists() else {}
    return dict(n=len(fr), pr=pr_sweep(fr), found_iou50=found(fr), coco=m.get("coco"),
                no_detection=sum(not d for _, d in fr))


def score(a):
    import csv
    ims = images()
    meta = {r["clip"]: r for r in csv.DictReader(open(DV.DS / "metadata.csv"))}
    view = [meta[f.rsplit("_f", 1)[0]]["view"] for f, _ in ims]
    rows = []
    for name in a.names:
        out = {}
        cache = DV.OUT / name / "test_images_dets.json"
        if cache.exists():
            dets = json.load(open(cache))
            items = [(g, dets[f]) for f, g in ims]
            e = dict(all=coco_map(items), pr=pr_sweep(items), found_iou50=found(items),
                     no_detection=sum(not d for _, d in items))
            for v in ("side", "front_back"):
                e[f"view={v}"] = coco_map([it for it, w in zip(items, view) if w == v])
            out["every_20th"] = e
        ef = every_frame(name)
        if ef:
            out["every_frame_clean"] = ef
        (DV.OUT / name / "detection_eval.json").write_text(json.dumps(out, indent=1))
        rows.append((name, out))
    g = lambda d, *k: (lambda v: f"{v:.3f}" if isinstance(v, float) else "-")(
        __import__("functools").reduce(lambda x, y: x.get(y, {}) if isinstance(x, dict) else {}, k, d) or None)
    print(f"\n{'every 20th frame':22s} {'mAP50:95':>8s} {'mAP50':>6s} {'mAP75':>6s} {'P':>6s} {'R':>6s} {'found':>6s} {'side':>6s} {'f/b':>6s} {'none':>5s}")
    for n, o in rows:
        e = o.get("every_20th", {})
        print(f"{n:22s} {g(e,'all','mAP_50_95'):>8s} {g(e,'all','mAP_50'):>6s} {g(e,'all','mAP_75'):>6s} {g(e,'pr','precision'):>6s} "
              f"{g(e,'pr','recall'):>6s} {g(e,'found_iou50'):>6s} {g(e,'view=side','mAP_50_95'):>6s} "
              f"{g(e,'view=front_back','mAP_50_95'):>6s} {e.get('no_detection','-'):>5}")
    print(f"\n{'every frame (clean)':22s} {'mAP50:95':>8s} {'mAP50':>6s} {'mAP75':>6s} {'P':>6s} {'R':>6s} {'found':>6s} {'side':>6s} {'f/b':>6s} {'none':>5s}")
    for n, o in rows:
        e = o.get("every_frame_clean", {})
        c = e.get("coco") or {}
        print(f"{n:22s} {g(c,'all_clean','mAP_50_95'):>8s} {g(c,'all_clean','mAP_50'):>6s} {g(c,'all_clean','mAP_75'):>6s} "
              f"{g(e,'pr','precision'):>6s} {g(e,'pr','recall'):>6s} {g(e,'found_iou50'):>6s} {g(c,'view=side','mAP_50_95'):>6s} "
              f"{g(c,'view=front_back','mAP_50_95'):>6s} {e.get('no_detection', e.get('error','-')):>5}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("predict")
    p.add_argument("kind", choices=["rfdetr", "yolo", "rfdetr-coco", "yolo-coco"])
    p.add_argument("weights")
    p.add_argument("--name", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.set_defaults(f=predict)
    p = sp.add_parser("score")
    p.add_argument("names", nargs="+")
    p.set_defaults(f=score)
    a = ap.parse_args()
    a.f(a)
