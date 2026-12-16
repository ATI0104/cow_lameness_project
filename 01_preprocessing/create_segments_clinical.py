#!/usr/bin/env python3
"""
Cut segments out of cow videos and file them as lame / control.

Table (CSV, no header needed). Each row: <video path>[,<start>,<end>,<start>,<end>...]
  e.g.  .../Cows 805-868/805/CONTROL/M2_805.MP4,6883,8186,9619,11016
        .../Cows 805-868/805/CONTROL/Cam1_805_clipped_control.mp4
Frames are 0-based and BOTH start and end are inclusive.
A row without frames is copied over whole (no re-encode) under the new name.

Output:
  <output_dir>/<group>/cow_<CowID>_<n>.mp4      (group lame|control, n counts per cow from 1000)
  <output_dir>/manifest.csv                     (source_file,new_file,start_frame,end_frame;
                                                 start/end are empty for whole-video copies)

Group is read from the LAME / CONTROL folder in the video path.
Cow id is the numeric folder in the path (e.g. .../805/CONTROL/... -> 805).

Speed:   --workers N cuts N videos in parallel (default: CPU threads / 4).
Quality: the default engine lets ffmpeg decode, cut and encode the source directly
         (no BGR round trip), so the only loss is one H.264 re-encode:
           --codec x264 (default)  --crf 16   (18 = same size as an average source,
                                               14 = ~1.5x larger, 12 = even closer)
           --codec x265 | vp9      same engine, other codecs (not smaller at equal quality here)
         --codec mp4v | mjpg | ffv1 use OpenCV's own writers instead (mp4v = old behaviour,
         clearly lossier; ffv1 = lossless but ~10x larger).
"""
import argparse
import csv
import math
import multiprocessing as mp
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import CancelledError, ProcessPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path

import cv2 as cv

# ---- progress display ----
try:
    from tqdm import tqdm
except ImportError as exc:
    raise SystemExit("ERROR: tqdm is required; install it with `pip install tqdm`.") from exc


def make_bar(total, desc, leave, unit):
    return tqdm(total=total, desc=desc, leave=leave, unit=unit, dynamic_ncols=True)


def set_desc(bar, text):
    bar.set_description_str(text)


def log(msg=""):
    """print() that does not garble the progress bars."""
    tqdm.write(msg)


def with_progress(seq, desc, unit):
    """Iterate seq, advancing the bar after each item's body has finished (even on continue)."""
    bar = make_bar(len(seq), desc, True, unit)
    try:
        for item in seq:
            yield item
            bar.update(1)
    finally:
        bar.close()
# ------------------------------------------------------------------------------------------

GROUPS = ("lame", "control")
COW_IN_NAME = re.compile(r"Cow_?(\d+)", re.IGNORECASE)
FIRST_SEGMENT_ID = 1000


def parse_group(path):
    """'lame' or 'control' from the LAME / CONTROL folder in the path (innermost wins)."""
    for part in reversed(path.parts[:-1]):
        if part.lower() in GROUPS:
            return part.lower()
    return None


def parse_cow_id(path):
    # the numeric folder comes first: some files are misnamed (e.g. 504/LAME/Cam4_541_side1.MP4)
    for part in reversed(path.parts[:-1]):
        if part.isdigit():
            return str(int(part))
    m = COW_IN_NAME.search(path.name)
    return m.group(1) if m else None


def group_files(output_dir, pattern):
    return [f for g in GROUPS for f in (output_dir / g).glob(pattern)]


NEW_NAME = re.compile(r"cow_(\d+)_(\d+)\.[A-Za-z0-9]+$", re.IGNORECASE)
DEFAULT_HEADER = ["source_file", "new_file", "start_frame", "end_frame"]


def norm(path):
    return os.path.normcase(os.path.abspath(str(path)))


def load_existing(output_dir):
    """Read what is already in the dataset so nothing is overwritten or repeated.

    Returns (counters, done, copied, header_len):
      counters   cow id -> next free index, from the highest index found in
                 BOTH the manifest (new_file column) and the lame/control folders on disk
                 (so an index is never reused, even if a file was deleted later)
      done       {(abs source path, start, end)} segments already in the manifest
      copied     {abs source path} whole videos already copied (empty start/end)
      header_len number of columns the existing manifest uses (4 if none yet)
    """
    counters = {}

    def bump(name):
        m = NEW_NAME.search(name)
        if m:
            cow, n = m.group(1), int(m.group(2))
            counters[cow] = max(counters.get(cow, FIRST_SEGMENT_ID), n + 1)
            return True
        return False

    for f in group_files(output_dir, "cow_*_*.*"):
        bump(f.name)

    done, copied, header_len = set(), set(), len(DEFAULT_HEADER)
    manifest = output_dir / "manifest.csv"
    if manifest.exists():
        with open(manifest, newline="", encoding="utf-8-sig") as fh:
            for i, row in enumerate(csv.reader(fh)):
                if len(row) < 2:
                    continue
                if not bump(Path(row[1].replace("\\", "/")).name):
                    if i == 0:                      # header row
                        header_len = len(row)
                    continue
                if i == 0:                          # manifest without header
                    header_len = len(row)
                if len(row) >= 4 and row[2] == "" and row[3] == "":
                    copied.add(norm(row[0]))
                elif len(row) >= 4:
                    try:
                        done.add((norm(row[0]), int(row[2]), int(row[3])))
                    except ValueError:
                        pass
    return counters, done, copied, header_len


def parse_table(table_path, video_root):
    """Yield (line_no, video_path, [(start, end), ...]) or (line_no, None, error).
    An empty segment list means: copy the whole video."""
    with open(table_path, newline="", encoding="utf-8-sig") as fh:
        for line_no, row in enumerate(csv.reader(fh), start=1):
            fields = [c.strip() for c in row]
            while fields and fields[-1] == "":      # trailing commas
                fields.pop()
            if not fields:
                continue
            video = Path(fields[0])
            if video_root and not video.is_absolute():
                video = video_root / video
            try:
                nums = [int(x) for x in fields[1:]]
            except ValueError:
                yield line_no, None, f"non-integer frame value in {fields[1:]} (header row?)"
                continue
            if len(nums) % 2:
                yield line_no, None, f"{video}: odd number of frame values, need start/end pairs"
            else:
                yield line_no, video, list(zip(nums[0::2], nums[1::2]))


# ---------------------------------------------------------------- codecs
# ffmpeg engine: codec -> (ffmpeg encoder, extension, default crf, extra output args)
FFMPEG_CODECS = {
    "x264": ("libx264", ".mp4", 16, ["-preset", "{preset}", "-movflags", "+faststart"]),
    "x265": ("libx265", ".mp4", 18, ["-preset", "{preset}", "-tag:v", "hvc1",
                                      "-movflags", "+faststart"]),
    "vp9": ("libvpx-vp9", ".webm", 24, ["-b:v", "0", "-row-mt", "1", "-deadline", "good",
                                         "-cpu-used", "2"]),
}
# OpenCV engine: codec -> (extension, fourcc)
CV_CODECS = {"mp4v": (".mp4", "mp4v"), "mjpg": (".avi", "MJPG"), "ffv1": (".mkv", "FFV1")}


def ffmpeg_encoders():
    """(path to ffmpeg, set of encoder names) or (None, empty set)."""
    ff = shutil.which("ffmpeg")
    if not ff:
        return None, set()
    try:
        out = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True,
                             text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None, set()
    names = {l.split()[1] for l in out.splitlines() if len(l.split()) > 1}
    return ff, names


def count_frames(path):
    cap = cv.VideoCapture(str(path))
    try:
        n = int(cap.get(cv.CAP_PROP_FRAME_COUNT) or 0)
        if n <= 0:                      # container has no reliable count: decode and count
            n = 0
            while cap.grab():
                n += 1
        return n
    finally:
        cap.release()


# ---------------------------------------------------------------- planning
def plan_video(video, segments, make_out, fps, frame_count, min_duration, done, msgs):
    """Validate the segments of one video and assign output names (in table order)."""
    jobs = []
    for start, end in segments:
        if start < 0 or end <= start:
            msgs.append(f"SKIP   {video.name}: invalid range {start}-{end}")
        elif (norm(video), start, end) in done:
            msgs.append(f"SKIP   {video.name}: {start}-{end} already in the manifest")
        elif (end - start + 1) / fps < min_duration:
            msgs.append(f"SKIP   {video.name}: {start}-{end} is shorter than {min_duration}s")
        elif frame_count > 0 and start >= frame_count:
            msgs.append(f"SKIP   {video.name}: {start}-{end} is past the end "
                        f"of the video ({frame_count} frames)")
        else:
            jobs.append({"start": start, "end": end, "out": make_out()})
    return jobs


# ---------------------------------------------------------------- cutting: ffmpeg engine
def cut_task_ffmpeg(task, progress, stop):
    """ONE ffmpeg process per video: decode once, split into every requested segment
    (trim by frame number, counted exactly like OpenCV counts decoded frames), encode each
    to a temporary file, rename when complete."""
    video, opt = Path(task["video"]), task["opt"]
    enc, _ext, _crf, extra = FFMPEG_CODECS[opt["codec"]]
    extra = [a.format(preset=opt["preset"]) for a in extra]
    jobs = [dict(j, out=Path(j["out"])) for j in task["jobs"]]
    n = len(jobs)
    for j in jobs:
        j["out"].parent.mkdir(parents=True, exist_ok=True)
        j["tmp"] = j["out"].with_name(j["out"].stem + ".tmp" + j["out"].suffix)
        j["expected"] = j["end"] - j["start"] + 1

    chains = [f"[0:v:0]split={n}" + "".join(f"[s{k}]" for k in range(n))]
    for k, j in enumerate(jobs):
        chains.append(f"[s{k}]trim=start_frame={j['start']}:end_frame={j['end'] + 1},"
                      f"setpts=PTS-STARTPTS,pad=ceil(iw/2)*2:ceil(ih/2)*2[o{k}]")
    # thread budget: this worker owns opt["threads"] CPU threads; the decoder takes up to 4,
    # the rest is shared by the encoders of the n segments written at the same time
    dec_threads = max(1, min(4, opt["threads"]))
    enc_threads = max(1, opt["threads"] // n)
    cmd = [opt["ffmpeg"], "-v", "error", "-nostdin", "-y", "-threads", str(dec_threads),
           "-hwaccel", "cuda",
           "-i", str(video),
           "-filter_complex", ";".join(chains)]
    for k, j in enumerate(jobs):
        cmd += ["-map", f"[o{k}]", "-an", "-fps_mode", "passthrough",
                "-frames:v", str(j["expected"]), "-c:v", enc, "-crf", str(opt["crf"]), *extra,
                "-threads", str(enc_threads), "-pix_fmt", "yuv420p", str(j["tmp"])]

    def cleanup():
        for j in jobs:
            if j["tmp"].exists():
                j["tmp"].unlink()

    msgs, written = [], []
    errf = tempfile.TemporaryFile()
    try:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errf)
        while p.poll() is None:
            if stop is not None and stop.is_set():
                p.kill()
                p.wait()
                cleanup()
                return {"written": [], "msgs": ["ABORT  interrupted, partial files removed"],
                        "error": None}
            time.sleep(0.2)
        errf.seek(0)
        err = errf.read().decode(errors="replace").strip()[-500:]

        for j in jobs:
            ok = j["tmp"].exists() and j["tmp"].stat().st_size > 0
            got = count_frames(j["tmp"]) if ok else 0
            if got == 0:
                msgs.append(f"SKIP   {video.name}: {j['start']}-{j['end']} produced no frames "
                            f"(past the end of the video?)")
                continue
            if j["out"].exists():           # should be impossible; never overwrite
                raise RuntimeError(f"refusing to overwrite existing file {j['out']}")
            os.replace(j["tmp"], j["out"])
            if got < j["expected"]:
                msgs.append(f"WARN   {video.name}: {j['start']}-{j['end']} truncated, "
                            f"video ended after {got} of {j['expected']} frames")
            elif got > j["expected"]:
                msgs.append(f"WARN   {video.name}: {j['start']}-{j['end']} has {got} frames, "
                            f"expected {j['expected']}")
            written.append({"start": j["start"], "end": j["end"], "out": str(j["out"])})
        progress(task["frames"])
        if p.returncode != 0:
            if not written:
                return {"written": [], "msgs": msgs,
                        "error": f"ffmpeg exited with {p.returncode}: {err or 'no message'}"}
            msgs.append(f"WARN   {video.name}: ffmpeg exited with {p.returncode}: {err}")
        return {"written": written, "msgs": msgs, "error": None}
    except Exception as e:
        cleanup()
        return {"written": [], "msgs": msgs, "error": f"{type(e).__name__}: {e}"}
    finally:
        errf.close()


# ---------------------------------------------------------------- cutting: OpenCV engine
def cut_task_opencv(task, progress, stop):
    """One sequential pass through one video with OpenCV (decode -> BGR -> cv.VideoWriter).

    Seeking with CAP_PROP_POS_FRAMES is inaccurate for WMV and some MP4s, so frames are
    counted by decoding forward. Returns {"written": [...], "msgs": [...], "error": str|None}.
    """
    video, fps, opt = Path(task["video"]), task["fps"], task["opt"]
    ext, fourcc = CV_CODECS[opt["codec"]]
    msgs, written = [], []
    jobs = [dict(j, out=Path(j["out"]), writer=None, n=0) for j in task["jobs"]]

    def cleanup():
        for j in jobs:
            if j["writer"] is not None:
                j["writer"].release()
                j["writer"] = None
            tmp = j.get("tmp")
            if tmp and tmp.exists():
                tmp.unlink()

    cap = cv.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            return {"written": [], "msgs": [], "error": f"cannot open {video}"}
        width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        last = max(j["end"] for j in jobs)
        pending, i = 0, 0
        while i <= last:
            if not cap.grab():
                break
            active = [j for j in jobs if j["start"] <= i <= j["end"]]
            if active:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                for j in active:
                    if j["writer"] is None:
                        j["out"].parent.mkdir(parents=True, exist_ok=True)
                        j["tmp"] = j["out"].with_name(j["out"].stem + ".tmp" + j["out"].suffix)
                        j["writer"] = cv.VideoWriter(str(j["tmp"]), cv.VideoWriter_fourcc(*fourcc),
                                                     fps, (width, height))
                        if not j["writer"].isOpened():
                            raise RuntimeError(f"OpenCV cannot write {opt['codec']} to {j['tmp']}")
                    j["writer"].write(frame)
                    j["n"] += 1
            i += 1
            pending += 1
            if pending >= 25:
                progress(pending)
                pending = 0
                if stop is not None and stop.is_set():
                    cleanup()
                    return {"written": [], "msgs": ["ABORT  interrupted, partial files removed"],
                            "error": None}
        progress(pending)
        for j in jobs:
            if j["writer"] is not None:
                j["writer"].release()
                j["writer"] = None
        for j in jobs:
            expected = j["end"] - j["start"] + 1
            if j["n"] == 0:
                msgs.append(f"SKIP   {video.name}: {j['start']}-{j['end']} "
                            f"is past the end of the video")
                continue
            if j["out"].exists():           # should be impossible; never overwrite
                raise RuntimeError(f"refusing to overwrite existing file {j['out']}")
            os.replace(j["tmp"], j["out"])
            j["tmp"] = None
            if j["n"] < expected:
                msgs.append(f"WARN   {video.name}: {j['start']}-{j['end']} truncated, "
                            f"video ended after {j['n']} of {expected} frames")
            written.append({"start": j["start"], "end": j["end"], "out": str(j["out"])})
        return {"written": written, "msgs": msgs, "error": None}
    except Exception as e:
        cleanup()
        return {"written": [], "msgs": msgs, "error": f"{type(e).__name__}: {e}"}
    finally:
        cap.release()


def cut_task(task, progress, stop):
    fn = cut_task_ffmpeg if task["opt"]["codec"] in FFMPEG_CODECS else cut_task_opencv
    return fn(task, progress, stop)


# ---- worker-process plumbing
_Q = None
_STOP = None


def _init_worker(q, stop):
    global _Q, _STOP
    _Q, _STOP = q, stop
    signal.signal(signal.SIGINT, signal.SIG_IGN)    # the main process decides when to stop
    cv.setNumThreads(1)


def _worker_entry(task):
    return cut_task(task, lambda n: None, _STOP)


class ManifestWriter:
    def __init__(self, path, header_len):
        self.header_len = header_len
        is_new = not path.exists()
        need_newline = False
        if not is_new:
            with open(path, "rb") as rb:
                rb.seek(0, os.SEEK_END)
                if rb.tell():
                    rb.seek(-1, os.SEEK_END)
                    need_newline = rb.read(1) not in (b"\n", b"\r")
        self.fh = open(path, "a", newline="")
        self.w = csv.writer(self.fh)
        if need_newline:
            self.fh.write("\n")
        if is_new:
            self.w.writerow(DEFAULT_HEADER)

    def add(self, video, out, start, end):
        self.w.writerow([str(video), str(out), start, end][:self.header_len])
        self.fh.flush()

    def close(self):
        self.fh.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("segment_data", type=Path, help="CSV table: video,start,end[,start,end...]")
    ap.add_argument("--video-root", type=Path, default=None,
                    help="prefix for relative video paths in the table")
    ap.add_argument("--min-duration", type=float, default=5.0,
                    help="skip segments shorter than this many seconds (default 5)")
    ap.add_argument("--workers", type=int, default=0,
                    help="videos processed in parallel (default: CPU threads / 4)")
    ap.add_argument("--codec", default="auto",
                    choices=["auto"] + list(FFMPEG_CODECS) + list(CV_CODECS),
                    help="auto = x264 through ffmpeg if available, else OpenCV mp4v")
    ap.add_argument("--crf", type=int, default=None,
                    help="ffmpeg codecs: quality, lower = better/larger "
                         "(defaults: x264 16, x265 18, vp9 24)")
    ap.add_argument("--preset", default="medium",
                    help="x264/x265 speed/size trade-off: ultrafast .. veryslow (default medium)")
    ap.add_argument("--dry-run", action="store_true",
                    help="check the table and report what would be written")
    args = ap.parse_args()

    # ---- codec / engine
    ffmpeg, encoders = ffmpeg_encoders()
    codec = args.codec
    if codec == "auto":
        codec = "x264" if "libx264" in encoders else "mp4v"
        if codec == "mp4v":
            log("NOTE   ffmpeg with libx264 not found; using OpenCV mp4v (lossier).")
    if codec in FFMPEG_CODECS and FFMPEG_CODECS[codec][0] not in encoders:
        sys.exit(f"ERROR  --codec {codec} needs ffmpeg with {FFMPEG_CODECS[codec][0]} on the PATH")
    cpus = os.cpu_count() or 1
    workers = args.workers if args.workers > 0 else max(1, cpus // 4)
    crf = args.crf if args.crf is not None else (FFMPEG_CODECS[codec][2]
                                                  if codec in FFMPEG_CODECS else 0)
    ext = FFMPEG_CODECS[codec][1] if codec in FFMPEG_CODECS else CV_CODECS[codec][0]
    opt = {"codec": codec, "ffmpeg": ffmpeg, "crf": crf, "preset": args.preset, "threads": 1}
    log(f"Codec: {codec}" + (f" (crf {crf}, via ffmpeg)" if codec in FFMPEG_CODECS
                              else " (OpenCV writer)") + f" | workers: {workers}\n")

    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for stale in group_files(args.output_dir, "*.tmp.*"):   # leftovers of an interrupted run
            stale.unlink()
    counters, done, copied, header_len = load_existing(args.output_dir)
    manifest_path = args.output_dir / "manifest.csv"

    if header_len < len(DEFAULT_HEADER) and manifest_path.exists():
        # Older 2-column manifest (source_file,new_file): add start_frame,end_frame so
        # the frame ranges of new segments are kept and reruns can skip finished ones.
        if args.dry_run:
            log("NOTE   existing manifest has 2 columns; a real run will upgrade it "
                "to 4 (backup: manifest.backup.csv)\n")
        else:
            backup = manifest_path.with_name("manifest.backup.csv")
            if not backup.exists():
                shutil.copy2(manifest_path, backup)
            with open(manifest_path, newline="", encoding="utf-8-sig") as fh:
                old = [r for r in csv.reader(fh) if r]
            if old and not (len(old[0]) > 1
                            and NEW_NAME.search(Path(old[0][1].replace("\\", "/")).name)):
                old = old[1:]                           # first row is a header: replace it
            with open(manifest_path, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(DEFAULT_HEADER)
                for r in old:
                    w.writerow((r + ["", ""])[:len(DEFAULT_HEADER)] if len(r) == 2 else r)
            header_len = len(DEFAULT_HEADER)

    table = list(parse_table(args.segment_data, args.video_root))
    cows = sorted({parse_cow_id(v) for _, v, _ in table if v is not None} - {None}, key=int)
    log("Next free index per cow in this table: "
        + (", ".join(f"{c} -> {counters.get(c, FIRST_SEGMENT_ID)}" for c in cows) or "none")
        + f"  ({len(group_files(args.output_dir, 'cow_*_*.*'))} numbered files already "
          f"in the dataset)\n")

    # ---- plan: validate everything and assign file names (single process => deterministic)
    tasks, copies, total_frames, planned = [], [], 0, 0
    for line_no, video, payload in with_progress(table, "Checking", "video"):
        if video is None:
            log(f"ERROR  table line {line_no}: {payload}")
            continue
        group = parse_group(video)
        cow = parse_cow_id(video)
        if group is None or cow is None:
            log(f"ERROR  table line {line_no}: cannot read "
                f"{'LAME/CONTROL folder' if group is None else 'cow id'} from {video}")
            continue
        if not video.is_file():
            log(f"ERROR  table line {line_no}: file not found: {video}")
            continue

        def make_out(cow=cow, group=group, ext=ext):
            n = counters.get(cow, FIRST_SEGMENT_ID)
            # skip any index that already exists in EITHER group folder (never overwrite)
            while group_files(args.output_dir, f"cow_{cow}_{n}.*"):
                n += 1
            counters[cow] = n + 1
            return args.output_dir / group / f"cow_{cow}_{n}{ext}"

        if not payload:                 # no segments: copy the whole video under its new name
            if norm(video) in copied:
                log(f"SKIP   {video.name}: already copied (in the manifest)")
                continue
            out = make_out(ext=video.suffix.lower())
            if args.dry_run:
                log(f"PLAN   {video.name} (whole video) -> {out}")
                planned += 1
            else:
                copies.append((video, out))
            continue

        cap = cv.VideoCapture(str(video))
        fps = cap.get(cv.CAP_PROP_FPS) if cap.isOpened() else 0
        frame_count = int(cap.get(cv.CAP_PROP_FRAME_COUNT) or 0) if cap.isOpened() else 0
        cap.release()
        if not fps or math.isnan(fps) or fps <= 0:
            log(f"ERROR  table line {line_no}: cannot open or read fps of {video}")
            continue

        msgs = []
        jobs = plan_video(video, payload, make_out, fps, frame_count, args.min_duration,
                          done, msgs)
        for m in msgs:
            log(m)
        if not jobs:
            continue
        if args.dry_run:
            for j in jobs:
                log(f"PLAN   {video.name} {j['start']}-{j['end']} -> {j['out']}")
            planned += len(jobs)
            continue
        if codec in FFMPEG_CODECS:      # work = frames encoded
            need = sum(min(j["end"], frame_count - 1 if frame_count > 0 else j["end"])
                       - j["start"] + 1 for j in jobs)
        else:                           # work = frames decoded
            need = max(j["end"] for j in jobs) + 1
            if frame_count > 0:
                need = min(need, frame_count)
        total_frames += need
        tasks.append({"video": str(video), "fps": fps, "opt": opt, "frames": need,
                      "jobs": [{"start": j["start"], "end": j["end"], "out": str(j["out"])}
                               for j in jobs]})

    if args.dry_run:
        log(f"\nPlanned {planned} segment(s)/copies from {len(table)} table row(s). "
            f"Nothing was written.")
        return 0
    if not tasks and not copies:
        log("\nNothing to do.")
        return 0

    manifest = ManifestWriter(manifest_path, header_len)
    written_total, copied_total, failed, videos_done = 0, 0, 0, 0

    # ---- copy whole videos (rows without segments)
    try:
        for video, out in with_progress(copies, "Copying", "video"):
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.stem + ".tmp" + out.suffix)
            try:
                shutil.copy2(video, tmp)
                if out.exists():            # should be impossible; never overwrite
                    raise RuntimeError(f"refusing to overwrite existing file {out}")
                os.replace(tmp, out)
            except Exception as e:
                if tmp.exists():
                    tmp.unlink()
                failed += 1
                log(f"ERROR  {video.name}: copy failed: {type(e).__name__}: {e}")
                continue
            manifest.add(video, out, "", "")
            copied_total += 1
            log(f"COPY   {video.name} -> {out}")
    except KeyboardInterrupt:
        manifest.close()
        log(f"\nINTERRUPTED while copying - {copied_total} video(s) copied; rerun to continue.")
        return 1
    if not tasks:
        manifest.close()
        log(f"\nCopied {copied_total} video(s)." + (f" {failed} failed." if failed else "")
            + f" Manifest: {manifest_path}")
        return 1 if failed else 0

    # ---- cut
    workers = max(1, min(workers, len(tasks)))
    opt["threads"] = 4    # encoder threads per worker
    # The bar counts finished videos: the time per video depends on how far into the file
    # its last segment lies, so counting frames gave a misleading ETA.
    bar = make_bar(len(tasks), "Videos", True, "video")

    def handle(task, res):
        nonlocal written_total, failed, videos_done
        videos_done += 1
        bar.update(1)
        set_desc(bar, f"Videos ({written_total + len(res['written'])} segments written)")
        name = Path(task["video"]).name
        for m in res["msgs"]:
            log(m)
        if res["error"]:
            failed += 1
            log(f"ERROR  {name}: {res['error']}  (nothing kept for this video; rerun to retry)")
        for w in res["written"]:
            manifest.add(task["video"], w["out"], w["start"], w["end"])
            written_total += 1
            log(f"OK     {name} {w['start']}-{w['end']} -> {w['out']}")

    interrupted = False
    try:
        if workers == 1:
            for t in tasks:
                handle(t, cut_task(t, lambda n: None, None))
        else:
            ctx = mp.get_context("spawn")
            q, stop = ctx.Queue(), ctx.Event()
            ex = ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                     initializer=_init_worker, initargs=(q, stop))
            futs = {ex.submit(_worker_entry, t): t for t in tasks}
            pending = set(futs)

            def drain():
                while True:
                    try:
                        q.get_nowait()          # progress messages are no longer displayed
                    except queue.Empty:
                        return

            def collect(fs):
                for f in fs:
                    try:
                        handle(futs[f], f.result())
                    except CancelledError:
                        pass
                    except Exception as e:      # e.g. a worker process was killed
                        log(f"ERROR  {Path(futs[f]['video']).name}: worker failed: {e}")

            try:
                while pending:
                    fin, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
                    drain()
                    collect(fin)
            except KeyboardInterrupt:
                interrupted = True
                stop.set()
                for f in pending:
                    f.cancel()
                log("\nInterrupted - stopping workers and removing partial files...")
                fin, _ = wait([f for f in pending if not f.cancelled()])
                collect(fin)
            finally:
                ex.shutdown(wait=True, cancel_futures=True)
                drain()
    except KeyboardInterrupt:
        interrupted = True
    finally:
        bar.close()
        manifest.close()

    log(f"\nWrote {written_total} segment(s), copied {copied_total} whole video(s)."
        + (f" {failed} video(s) failed." if failed else "")
        + (" INTERRUPTED - finished segments are in the manifest; rerun to continue."
           if interrupted else "")
        + f" Manifest: {manifest_path}")
    return 1 if failed or interrupted else 0


if __name__ == "__main__":
    sys.exit(main())
