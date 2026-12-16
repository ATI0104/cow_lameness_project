"""
Evaluates the machine GT (SAM 3 <stem>_tracks.csv) against the manual CVAT review, and merges the
review of *_random and *_worst (and the completed jobs of *_complete) into *_complete.

dump: reads every task's tracks and job states from CVAT's database (read-only, seconds instead
  of an hour of exports) into OUT/cvat_dump/.
eval: per-frame detection metrics on the completed jobs of *_random, written to OUT/eval_random.*
  Rejected jobs are left out. Also the same for clinical_random plus the completed jobs of
  clinical_complete, and the agreement between two reviews on videos that got reviewed twice.
merge: decides which annotations are final per video (OUT/review_decisions.csv):
  rejected in any project -> removed from the dataset; otherwise *_worst overrides *_random
  overrides *_complete, and only jobs in state "completed" count.
push: copies the chosen annotations into the *_complete tasks with the CVAT REST API, and sets
  the *_complete job of rejected videos to state "rejected" (nothing is deleted). The previous
  annotations are saved to OUT/cvat_complete_backup/.

Example (from /home/ati/Desktop/cow; first back up the database, see OUT/README):
    .venv/bin/python "Cow Detection/gt_review.py" dump && ... eval && ... merge && ... push --dry-run
"""

import argparse
import csv
import gzip
import json
import os
import random
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path("/home/ati/Desktop/cow")
OUT = ROOT / "final_dataset"
DUMP = OUT / "cvat_dump"
RAW = {"induced_final_25fps": "induced_bbox_raw", "clinical_25fps": "clinical_bbox_raw"}
DATASETS = {"induced_final_25fps": "induced", "clinical_25fps": "clinical"}
THRESHOLDS = [0.5, 0.75, 0.9, 0.95]
csv.field_size_limit(10**9)

JOBS_SQL = """select p.name project,t.id task,t.name tname,j.id job,j.state,j.stage,j.updated_date,
s.start_frame,s.stop_frame,u.username from engine_job j join engine_segment s on j.segment_id=s.id
join engine_task t on s.task_id=t.id join engine_project p on t.project_id=p.id
left join auth_user u on j.assignee_id=u.id"""
TRACKS_SQL = """select p.name project,t.name tname,tr.id track,ts.frame,ts.points,ts.outside
from engine_job j join engine_segment s on j.segment_id=s.id join engine_task t on s.task_id=t.id
join engine_project p on t.project_id=p.id join engine_labeledtrack tr on tr.job_id=j.id
join engine_trackedshape ts on ts.track_id=tr.id"""


def psql_copy(sql: str, path: Path):
    cmd = ["docker", "exec", "cvat_db", "psql", "-U", "root", "-d", "cvat", "-c",
           "\\copy (" + " ".join(sql.split()) + ") to stdout csv header"]
    with gzip.open(path, "wb") as f:
        f.write(subprocess.run(cmd, check=True, capture_output=True).stdout)


def dump():
    DUMP.mkdir(parents=True, exist_ok=True)
    psql_copy(JOBS_SQL, DUMP / "jobs.csv.gz")
    psql_copy(TRACKS_SQL, DUMP / "tracks.csv.gz")


def load_jobs() -> dict:
    with gzip.open(DUMP / "jobs.csv.gz", "rt") as f:
        return {(r["project"], r["tname"]): r for r in csv.DictReader(f)}


def load_tracks() -> dict:
    """{(project, task name): {track: [(frame, x1, y1, x2, y2, outside)]}}"""
    tracks = defaultdict(lambda: defaultdict(list))
    with gzip.open(DUMP / "tracks.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            tracks[r["project"], r["tname"]][int(r["track"])].append(
                (int(r["frame"]), *map(float, r["points"].split(",")), r["outside"] == "t"))
    return tracks


def expand(tracks: dict, stop_frame: int) -> dict:
    """Keyframes -> {frame: [box]} the way CVAT plays a track: linear between keyframes, held
    up to an "outside" keyframe, and held to the last frame after the final keyframe."""
    boxes = defaultdict(list)
    for shapes in tracks.values():
        shapes = sorted(shapes)
        for i, s in enumerate(shapes):
            if s[5]:
                continue
            p = np.array(s[1:5])
            if i + 1 < len(shapes):
                n = shapes[i + 1]
                q = p if n[5] else np.array(n[1:5])
                for k in range(s[0], n[0]):
                    boxes[k].append(tuple(p + (q - p) * (k - s[0]) / (n[0] - s[0])))
            else:
                for k in range(s[0], stop_frame + 1):
                    boxes[k].append(tuple(p))
    return boxes


def final_boxes() -> dict:
    """{task name: (frame count, {frame: [box]})} from the *_complete projects, which hold the final
    annotations once "push" has run. Rejected videos are left out."""
    jobs, tracks = load_jobs(), load_tracks()
    final = {}
    with open(OUT / "review_decisions.csv") as f:
        for r in csv.DictReader(f):
            if r["action"] == "reject":
                continue
            key = f"{r['dataset']}_complete", r["video"]
            stop = int(jobs[key]["stop_frame"])
            final[r["video"]] = (stop + 1, dict(expand(tracks.get(key, {}), stop)))
    return final


def read_machine(tname: str) -> dict:
    ds, rel = tname.split("/", 1)
    boxes = defaultdict(list)
    with open(ROOT / RAW[ds] / f"{rel}_tracks.csv") as f:
        for r in csv.DictReader(f):
            if r["track_id"]:
                boxes[int(r["frame"])].append(tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2")))
    return boxes


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def compare(pred: dict, gt: dict, n_frames: int) -> dict:
    """Greedy per-frame matching. Returns the counts of one video."""
    r = dict(frames=n_frames, gt_boxes=0, pred_boxes=0, frames_both_empty=0, ious=[], errs=[],
             unmatched_gt=0, unmatched_pred=0)
    for f in range(n_frames):
        p, g = list(pred.get(f, [])), list(gt.get(f, []))
        r["pred_boxes"] += len(p)
        r["gt_boxes"] += len(g)
        if not p and not g:
            r["frames_both_empty"] += 1
        pairs = sorted(((iou(a, b), i, j) for i, a in enumerate(p) for j, b in enumerate(g)), reverse=True)
        used_p, used_g = set(), set()
        for v, i, j in pairs:
            if v > 0 and i not in used_p and j not in used_g:
                used_p.add(i)
                used_g.add(j)
                r["ious"].append(v)
                r["errs"].append(np.abs(np.array(p[i]) - np.array(g[j])).mean())
        r["unmatched_pred"] += len(p) - len(used_p)
        r["unmatched_gt"] += len(g) - len(used_g)
    return r


def summarize(videos: list[dict]) -> dict:
    ious = np.array([v for r in videos for v in r["ious"]])
    errs = np.array([v for r in videos for v in r["errs"]])
    gt, pred = sum(r["gt_boxes"] for r in videos), sum(r["pred_boxes"] for r in videos)
    s = dict(videos=len(videos), frames=sum(r["frames"] for r in videos), gt_boxes=gt, pred_boxes=pred,
             videos_identical=sum(r["unmatched_gt"] + r["unmatched_pred"] == 0 and
                                  (not r["ious"] or min(r["ious"]) > 0.999) for r in videos))
    for t in THRESHOLDS:
        tp = int((ious >= t).sum())
        s[f"P@{t}"], s[f"R@{t}"] = tp / max(pred, 1), tp / max(gt, 1)
        s[f"F1@{t}"] = 2 * tp / max(pred + gt, 1)
    s["mean_IoU"], s["median_IoU"], s["p05_IoU"] = ious.mean(), np.median(ious), np.percentile(ious, 5)
    s["mean_edge_err_px"] = errs.mean()
    s["frames_machine_extra"] = sum(r["unmatched_pred"] for r in videos)
    s["frames_machine_missed"] = sum(r["unmatched_gt"] for r in videos)
    # the same quantity for each resampled set of videos (frames of one video are not independent)
    rng = random.Random(0)
    boot = []
    for _ in range(1000):
        sample = rng.choices(videos, k=len(videos))
        p = sum(r["pred_boxes"] for r in sample)
        g = sum(r["gt_boxes"] for r in sample)
        boot.append(2 * sum(sum(v >= 0.5 for v in r["ious"]) for r in sample) / max(p + g, 1))
    s["F1@0.5_ci95"] = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    return s


def evaluate():
    jobs, tracks = load_jobs(), load_tracks()
    def cvat_boxes(project, tname):
        return expand(tracks.get((project, tname), {}), int(jobs[project, tname]["stop_frame"]))
    def run(project, tname, pred=None):
        n = int(jobs[project, tname]["stop_frame"]) + 1
        return compare(read_machine(tname) if pred is None else pred, cvat_boxes(project, tname), n)

    done = lambda p: [t for (q, t), j in jobs.items() if q == p and j["state"] == "completed"]
    ind = [run("induced_random", t) for t in done("induced_random")]
    cli = [run("clinical_random", t) for t in done("clinical_random")]
    # completed jobs of clinical_complete: not a random sample (all lame, cows 868-944), and those
    # also in clinical_worst are excluded because that list was chosen for looking bad
    in_worst = {t for (q, t) in jobs if q == "clinical_worst"}
    seen = set(done("clinical_random"))
    sup = [run("clinical_complete", t) for t in done("clinical_complete")
           if t not in in_worst and t not in seen]
    groups = {"induced_random": ind, "clinical_random": cli, "all_random": ind + cli,
              "clinical_random+complete_supplement": cli + sup, "all_random+supplement": ind + cli + sup}
    # two independent reviews of one video: what's the best a machine could score?
    twice = []
    names = defaultdict(list)
    for (q, t), j in jobs.items():
        if j["state"] == "completed":
            names[t].append(q)
    machine_changed = lambda q, t: any(
        sorted(cvat_boxes(q, t).items()) != sorted(read_machine(t).items()) for _ in [0])
    for t, qs in names.items():
        qs = [q for q in qs if machine_changed(q, t)]
        if len(qs) >= 2:
            twice.append(run(qs[0], t, pred=cvat_boxes(qs[1], t)))
    groups["reviewer_vs_reviewer"] = twice
    res = {k: summarize(v) for k, v in groups.items()}
    with open(OUT / "eval_random.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    keys = list(res["all_random"])
    with open(OUT / "eval_random.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", *res])
        for k in keys:
            w.writerow([k, *[res[g][k] if not isinstance(res[g][k], float) else round(res[g][k], 4) for g in res]])
    for k in keys:
        print(k.ljust(24), *[f"{str(round(res[g][k], 4) if isinstance(res[g][k], float) else res[g][k]):>18}"[:22] for g in res])
    print(list(res))


def merge():
    """Chooses per video which project's annotations are final."""
    jobs = load_jobs()
    rows = []
    for (project, tname), job in sorted(jobs.items()):
        if not project.endswith("_complete"):
            continue
        ds = project.removesuffix("_complete")
        st = {s: jobs.get((f"{ds}_{s}", tname), {}).get("state") for s in ("random", "worst")}
        st["complete"] = job["state"]
        rejected = [s for s, v in st.items() if v == "rejected"]
        if rejected:
            source, action = rejected[0], "reject"
        else:
            source = next((s for s in ("worst", "random", "complete") if st[s] == "completed"), None)
            action = {None: "machine", "complete": "keep"}.get(source, "copy")
        rows.append(dict(video=tname, dataset=ds, final_source=source or "machine", action=action,
                         state_random=st["random"], state_worst=st["worst"], state_complete=st["complete"]))
    with open(OUT / "review_decisions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    counts = defaultdict(int)
    for r in rows:
        counts[r["dataset"], r["action"], r["final_source"]] += 1
    for k in sorted(counts):
        print(*k, counts[k])


def push(args):
    import requests
    jobs = load_jobs()
    auth = ("ati", os.environ.get("CVAT_PASSWORD", ""))
    if not auth[1]:
        raise SystemExit("Set CVAT_PASSWORD")
    s = requests.Session()
    s.auth = auth
    s.params = {"org": "cow"}
    api = "http://localhost:8080/api"
    def label_id(project_name):
        pid = next(j for (p, _), j in jobs.items() if p == project_name)["task"]
        r = s.get(f"{api}/labels", params={"task_id": pid, "org": "cow"})
        r.raise_for_status()
        return next(l["id"] for l in r.json()["results"] if l["name"] == "cow")
    labels = {}
    def get_label(p):
        return labels.setdefault(p, label_id(p))
    with open(OUT / "review_decisions.csv") as f:
        rows = list(csv.DictReader(f))
    if args.only:
        rows = [r for r in rows if r["video"] in args.only]
    backup = OUT / "cvat_complete_backup"
    backup.mkdir(exist_ok=True)
    n_copy = n_reject = 0
    for i, r in enumerate(rows, 1):
        dst_p = f"{r['dataset']}_complete"
        dst = jobs[dst_p, r["video"]]
        if r["action"] == "reject":
            n_reject += 1
            if not args.dry_run:
                s.patch(f"{api}/jobs/{dst['job']}", json={"state": "rejected"}).raise_for_status()
            continue
        if r["action"] != "copy":
            continue
        n_copy += 1
        if args.dry_run:
            continue
        src_p = f"{r['dataset']}_{r['final_source']}"
        src = jobs[src_p, r["video"]]
        got = s.get(f"{api}/tasks/{src['task']}/annotations")
        got.raise_for_status()
        old = s.get(f"{api}/tasks/{dst['task']}/annotations")
        old.raise_for_status()
        (backup / f"task_{dst['task']}.json.gz").write_bytes(gzip.compress(old.content))
        data = got.json()
        lab = get_label(dst_p)
        for tr in data["tracks"]:
            tr.pop("id", None)
            tr["label_id"] = lab
            for sh in tr["shapes"]:
                sh.pop("id", None)
        assert not data["shapes"] and not data["tags"], r["video"]
        data["version"] = old.json().get("version", 0)
        s.put(f"{api}/tasks/{dst['task']}/annotations", json=data).raise_for_status()
        if i % 50 == 0:
            print(i, r["video"], flush=True)
    print(f"{n_copy} videos copied, {n_reject} rejected")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["dump", "eval", "merge", "push"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", nargs="+", help="push: only these task names")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    {"dump": dump, "eval": evaluate, "merge": merge, "push": lambda: push(a)}[a.cmd]()
