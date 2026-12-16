"""Fine-tunes DeepLabCut's SuperAnimal-Quadruped (top-down HRNet-w32) on our 18-keypoint cow labels.

project: builds a DLC 3 project (PyTorch engine) from ../pose_data/pose_v1 (YOLO-pose: 246 video frames
  + the 39 photos in train, 77 frames in val). Visibility 1 (occluded) and 2 count as labelled, 0 as
  missing. train -> DLC train set, val -> DLC test set (DLC scores it during training and keeps the
  best snapshot on it). The held-out ../pose_data/seed_400_test_not_for_train is not touched.
  "Fine-tuning" in DLC's sense (with_decoder=True): backbone AND keypoint head start from SuperAnimal;
  each of our points is tied to one SuperAnimal point (SA_TABLE, a one-to-one version of the
  pose_prelabel.py mapping), so the head starts from what SuperAnimal already predicts there.
  --mode transfer starts only the backbone from SuperAnimal (new head).
train: trains the pose model only (detector_epochs 0): we run it top-down on our own boxes (RF-DETR /
  dataset boxes), like pose_prelabel.py, because SuperAnimal's detector misses ~1/3 of our cows.
eval: error of the fine-tuned model on a YOLO-pose folder (default: the held-out 30 test frames),
  top-down on the label boxes, with the metric and output of `pose_prelabel.py eval DIR`, which gives
  the zero-shot SuperAnimal baseline on the same frames.

Runs in ../.venv-dlc (deeplabcut[modelzoo] 3.0.0rc13). From the parent folder of "Cow Detection":
    .venv-dlc/bin/python "Cow Detection/pose_dlc_finetune.py" project [--mode finetune|transfer]
    .venv-dlc/bin/python "Cow Detection/pose_dlc_finetune.py" train [--epochs 200 --batch 8 --device cuda]
    .venv-dlc/bin/python "Cow Detection/pose_dlc_finetune.py" eval [--dir pose_data/seed_400_test_not_for_train]
    .venv-dlc/bin/python "Cow Detection/pose_dlc_finetune.py" dump   (both DLC models -> pose_yolo_vs_dlc.py)
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pose_prelabel import NAMES, SUPERANIMAL, MODEL  # noqa: E402  same points/model as the baseline

ROOT = Path(__file__).resolve().parent.parent
DETECTOR = "fasterrcnn_resnet50_fpn_v2"
SCORER = "cow"
GROUP = "pose_v1"  # the one "video" folder in labeled-data
# our point -> one SuperAnimal point (where pose_prelabel.MAP mixes or picks a side, the closest one)
SA_TABLE = {
    "nose": "nose", "eye": "right_eye", "head": "right_earbase", "neck": "neck_end",
    "back_front": "back_base", "back_mid": "back_middle", "back_rear": "back_end", "tail": "tail_base",
    "elbow": "front_left_thai",
    "front_left_knee": "front_left_knee", "front_left_hoof": "front_left_paw",
    "front_right_knee": "front_right_knee", "front_right_hoof": "front_right_paw",
    "rear_right_knee": "back_right_knee", "rear_right_hoof": "back_right_paw",
    "rear_thigh": "back_left_thai", "rear_left_knee": "back_left_knee", "rear_left_hoof": "back_left_paw",
}


def read_yolo(img, lbl):
    """-> (w, h, [(box_xyxy, kp (18, 3) in px with v)]) using the EXIF-rotated picture, like the labels."""
    w, h = ImageOps.exif_transpose(Image.open(img)).size
    cows = []
    for line in open(lbl):
        g = np.array(line.split(), float)
        if not len(g):
            continue
        cx, cy, bw, bh = g[1:5] * [w, h, w, h]
        cows.append(([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], g[5:].reshape(-1, 3) * [w, h, 1]))
    return w, h, cows


def project(a):
    proj = Path(a.project)
    if proj.exists():
        raise SystemExit(f"{proj} exists, remove it first")
    import deeplabcut
    from deeplabcut.core.engine import Engine
    from deeplabcut.modelzoo import build_weight_init
    from deeplabcut.modelzoo.utils import create_conversion_table

    src = Path(a.data)
    lab = proj / "labeled-data" / GROUP
    lab.mkdir(parents=True)
    rows, index, split = [], [], []
    for s in ("train", "val"):
        for img in sorted((src / "images" / s).glob("*.jpg")):
            w, h, cows = read_yolo(img, src / "labels" / s / (img.stem + ".txt"))
            if len(cows) != 1:  # single-animal project: the 2 photos with two cows are left out
                print("skipped (", len(cows), "cows):", img.name)
                continue
            # DLC reads the file as stored; bake the EXIF rotation in so pixels match the labels
            ImageOps.exif_transpose(Image.open(img)).convert("RGB").save(lab / (img.stem + ".png"))
            kp = cows[0][1]
            xy = np.where(kp[:, 2:3] > 0, kp[:, :2], np.nan)
            rows.append(xy.reshape(-1))
            index.append(("labeled-data", GROUP, img.stem + ".png"))
            split.append(s)
    cols = pd.MultiIndex.from_product([[SCORER], NAMES, ["x", "y"]], names=["scorer", "bodyparts", "coords"])
    df = pd.DataFrame(np.array(rows), index=pd.MultiIndex.from_tuples(index), columns=cols)
    df.to_hdf(lab / f"CollectedData_{SCORER}.h5", key="df_with_missing", mode="w")
    df.to_csv(lab / f"CollectedData_{SCORER}.csv")

    cfg = dict(Task="cow_pose", scorer=SCORER, date="Nov18", multianimalproject=False, identity=None,
               project_path=str(proj.resolve()), engine="pytorch",
               video_sets={str(proj.resolve() / "videos" / f"{GROUP}.mp4"): {"crop": "0, 1920, 0, 1440"}},
               bodyparts=NAMES, start=0, stop=1, numframes2pick=20,
               skeleton=[["nose", "eye"], ["eye", "head"], ["head", "neck"], ["neck", "back_front"],
                         ["back_front", "back_mid"], ["back_mid", "back_rear"], ["back_rear", "tail"],
                         ["back_front", "elbow"], ["elbow", "front_left_knee"], ["front_left_knee", "front_left_hoof"],
                         ["elbow", "front_right_knee"], ["front_right_knee", "front_right_hoof"],
                         ["back_rear", "rear_thigh"], ["rear_thigh", "rear_left_knee"],
                         ["rear_left_knee", "rear_left_hoof"], ["rear_thigh", "rear_right_knee"],
                         ["rear_right_knee", "rear_right_hoof"]],
               skeleton_color="black", pcutoff=0.3, dotsize=8, alphavalue=0.7, colormap="rainbow",
               # DLC names and looks up the shuffle by the fraction rounded to 2 digits (trainset79)
               TrainingFraction=[round(split.count("train") / len(split), 2)], iteration=0,
               default_net_type="top_down_hrnet_w32", default_augmenter="albumentations", snapshotindex=-1,
               detector_snapshotindex=-1, batch_size=8, cropping=False, x1=0, x2=640, y1=277, y2=624,
               corner2move2=[50, 50], move2corner=True)
    (proj / "videos").mkdir()
    config = proj / "config.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    create_conversion_table(config=str(config), super_animal=SUPERANIMAL, project_to_super_animal=SA_TABLE)

    weight_init = build_weight_init(cfg=str(config), super_animal=SUPERANIMAL, model_name=MODEL,
                                    detector_name=DETECTOR, with_decoder=a.mode == "finetune")
    train_idx = [i for i, s in enumerate(split) if s == "train"]
    test_idx = [i for i, s in enumerate(split) if s == "val"]
    deeplabcut.create_training_dataset(str(config), Shuffles=[1], trainIndices=[train_idx], testIndices=[test_idx],
                                       net_type=f"top_down_{MODEL}", detector_type=DETECTOR,
                                       weight_init=weight_init, engine=Engine.PYTORCH, userfeedback=False)
    print(f"project {proj}: {len(train_idx)} train, {len(test_idx)} test (= our val) images, mode {a.mode}")


def shuffle_dir(proj):
    d = sorted((Path(proj) / "dlc-models-pytorch").glob("iteration-0/*shuffle1"))
    if not d:
        raise SystemExit("no shuffle 1: run 'project' first")
    return d[0] / "train"


# mirror pairs (indices into NAMES): left/right are the cow's own sides, so a mirrored picture swaps them.
# eye, elbow and rear_thigh are labelled on the visible side only and stay as they are.
SYMMETRIES = [(NAMES.index(f"{e}_left_{p}"), NAMES.index(f"{e}_right_{p}"))
              for e in ("front", "rear") for p in ("knee", "hoof")]
# --aug strong: DLC's default (affine p 0.5, rotation 30, no scaling, noise) plus mirror, scale, box
# jitter (deployment boxes come from RF-DETR, not the labels), motion blur (handheld) and histogram eq.
STRONG_AUG = {
    "data.train.hflip": {"p": 0.5, "symmetries": [list(s) for s in SYMMETRIES]},
    "data.train.affine": {"p": 0.7, "rotation": 20, "scaling": [0.8, 1.2], "translation": 0},
    "data.train.random_bbox_transform": {"shift_factor": 0.08, "shift_prob": 0.5,
                                         "scale_factor": [0.85, 1.15], "scale_prob": 0.5},
    "data.train.motion_blur": True,
    "data.train.hist_eq": True,
}


def train(a):
    import deeplabcut
    upd = {"runner.eval_interval": a.eval_interval,
           # DLC's default is 0 workers: augmentation then runs in the
           # main process and the GPU waits (35% busy on a 3090)
           "train_settings.dataloader_workers": a.workers,
           "train_settings.dataloader_pin_memory": True,
           "runner.optimizer.params.lr": a.lr}
    if a.aug == "strong":
        upd.update(STRONG_AUG)
    deeplabcut.train_network(str(Path(a.project) / "config.yaml"), shuffle=1, epochs=a.epochs,
                             save_epochs=a.save_epochs, batch_size=a.batch, detector_epochs=0, device=a.device,
                             pytorch_cfg_updates=upd)
    print("snapshots:", sorted(p.name for p in shuffle_dir(a.project).glob("snapshot-*.pt")))


def finetuned_runner(a):
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
    d = shuffle_dir(a.project)
    snaps = sorted(d.glob("snapshot-best-*.pt")) or sorted(d.glob("snapshot-*.pt"), key=lambda p: p.stat().st_mtime)
    snap = snaps[-1]
    cfg = yaml.safe_load(open(d / "pytorch_config.yaml"))
    cfg["device"] = a.device
    print("fine-tuned snapshot:", snap.name)
    return get_pose_inference_runner(model_config=cfg, snapshot_path=str(snap), device=a.device, max_individuals=1)


def evaluate(a):
    """Same metric and output as `pose_prelabel.py eval DIR` (the zero-shot SuperAnimal baseline)."""
    src = Path(a.dir)
    runner = finetuned_runner(a)
    meta = pd.read_csv(src / "metadata.csv").set_index("file") if (src / "metadata.csv").exists() else None
    err = {n: [] for n in NAMES}
    frames = []  # per cow: view, camera, PCK@0.1 of its labelled points
    for img in sorted(src.glob("images/**/*.jpg")):
        w, h, cows = read_yolo(img, next(src.glob(f"labels/**/{img.stem}.txt")))
        im = np.array(ImageOps.exif_transpose(Image.open(img)).convert("RGB"))
        for box, gk in cows:
            bb = np.array([[box[0], box[1], box[2] - box[0], box[3] - box[1]]], float)
            k = np.asarray(runner.inference([(im, {"bboxes": bb})])[0]["bodyparts"][0])
            s = np.sqrt(bb[0, 2] * bb[0, 3])
            e = np.linalg.norm(k[:, :2] - gk[:, :2], axis=1) / s
            for j, n in enumerate(NAMES):
                if gk[j, 2] > 0:
                    err[n].append(e[j])
            m = gk[:, 2] > 0
            if meta is not None and img.name in meta.index and m.any():
                r = meta.loc[img.name]
                frames.append(dict(view=r["view"], camera=r["camera"], pck=np.mean(e[m] < .1),
                                   pck15=np.mean(e[m] < .15)))
    print("error / sqrt(box area): median, share < 0.1")
    for n in NAMES:
        e = np.array(err[n])
        print(f"  {n:17s} {np.median(e):.3f} {np.mean(e < .1):4.0%}  n={len(e)}")
    allv = np.concatenate([np.array(v) for v in err.values()])
    print(f"all: median {np.median(allv):.3f}, <0.1: {np.mean(allv < .1):.1%}, <0.15: {np.mean(allv < .15):.1%}")
    if frames:
        f = pd.DataFrame(frames)
        print("mean per-cow PCK by view/camera (n = cows):")
        for g in ("view", "camera"):
            for v, d in f.groupby(g):
                print(f"  {v:11s} @0.1 {d.pck.mean():.1%}  @0.15 {d.pck15.mean():.1%}  n={len(d)}")
        print(f"cows with >= 90% of points < 0.1: {np.mean(f.pck >= .9):.0%}, >= 80%: {np.mean(f.pck >= .8):.0%}")


def dump(a):
    """Predictions of the fine-tuned model and of zero-shot SuperAnimal (pose_prelabel mapping) on the
    label boxes of the given YOLO-pose folders -> JSON for pose_yolo_vs_dlc.py:
    {image path rel. to ROOT: [{"box": xyxy, "finetuned": [[x, y, conf] x18], "superanimal": [...]}]}"""
    import json
    from pose_prelabel import load_runner, map_points
    ft = finetuned_runner(a)
    sa, bodyparts = load_runner(a.device)
    out = {}
    for src in a.dirs:
        src = Path(src)
        for img in sorted(src.glob("images/**/*.jpg")):
            _, _, cows = read_yolo(img, next(src.glob(f"labels/**/{img.stem}.txt")))
            im = np.array(ImageOps.exif_transpose(Image.open(img)).convert("RGB"))
            recs = []
            for box, _ in cows:
                bb = [(im, {"bboxes": np.array([[box[0], box[1], box[2] - box[0], box[3] - box[1]]], float)})]
                k1 = np.asarray(ft.inference(bb)[0]["bodyparts"][0])
                k2 = map_points(np.asarray(sa.inference(bb)[0]["bodyparts"][0]), bodyparts)
                recs.append(dict(box=box, finetuned=k1.tolist(), superanimal=k2.tolist()))
            out[str(img.resolve().relative_to(ROOT))] = recs
    Path(a.out).write_text(json.dumps(out))
    print(len(out), "images in", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default=str(ROOT / "pose_data" / "dlc_superanimal_ft_aug"))  # DLC_pose: the delivered (augmented) model
    ap.add_argument("--device", default="cuda")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("project")
    p.add_argument("--data", default=str(ROOT / "pose_data" / "pose_v1"))
    p.add_argument("--mode", choices=["finetune", "transfer"], default="finetune")
    p.set_defaults(f=project)
    p = sp.add_parser("train")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--save-epochs", type=int, default=25)
    p.add_argument("--eval-interval", type=int, default=5, help="epochs between scoring the test (= our val) set")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5, help="DLC's fine-tune default is 1e-5 at batch 8")
    p.add_argument("--workers", type=int, default=8, help="data loader processes")
    p.add_argument("--aug", choices=["default", "strong"], default="default", help="see STRONG_AUG")
    p.set_defaults(f=train)
    p = sp.add_parser("eval")
    p.add_argument("--dir", default=str(ROOT / "pose_data" / "seed_400_test_not_for_train"))
    p.set_defaults(f=evaluate)
    p = sp.add_parser("dump")
    p.add_argument("dirs", nargs="*", default=[str(ROOT / "pose_data" / "pose_v1"),
                                               str(ROOT / "pose_data" / "seed_400_test_not_for_train")])
    p.add_argument("--out", default=str(ROOT / "pose_data" / "dlc_preds.json"))
    p.set_defaults(f=dump)
    a = ap.parse_args()
    a.f(a)
