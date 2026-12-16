"""
SHIC-XE-style figures (Feighelstein et al., IJCV 2026) for the lameness classifiers: the regional attention of
lameness_explain.py regions painted onto a 3D Holstein mesh (../realistic-holstein-cow-game-ready-asset).

    ../.venv/bin/python cow_mesh_regions.py [--kp dlc18|sa39] prototype | figures [--example-dir DIR]

There is no dense 2D-3D correspondence model for cows here, so the mapping is region level: every mesh vertex
gets one of the DLC body regions of lameness_explain.REGIONS by its position on the mesh, drawn to match what the
2D part masks cover (tail = a disc around the tail base, not the hanging tail; hind legs from the thigh keypoint
down; head = head + neck up to the neck keypoint; back = the band along the top line). The hanging tail and the
udder are outside every 2D part mask (background / body) and are drawn grey / as body.

Regional attention per group (the paper's eq. 2): A_r = mean share of |attribution| in r / mean area of r
(attention per unit area), normalised over the 7 cow regions to sum 1. Direction: (towards lame - towards
healthy) / |all| in r, in [-1, 1].

--kp sa39: the 13 finer regions from the zero-shot SuperAnimal 39 keypoints (lameness_explain SA_PARTS: hooves,
lower/upper front and hind legs, eyes, ears, muzzle, rest of the face, neck + throat, back, whole tail, belly,
body; labels_sa39), from regions_test_sa39.csv, output in mesh/sa39/.

The mesh is rendered by cow_mesh_render.py in Blender. Output: ../runs/lameness_explain/mesh/ (sa39: mesh/sa39/).
"""

import argparse
import csv
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GLB = ROOT / "realistic-holstein-cow-game-ready-asset" / "source" / "scene 15.glb"
EXPL = ROOT / "runs" / "lameness_explain"
OUT = EXPL / "mesh"
REGIONS = ["hooves", "front_legs", "hind_legs", "head", "tail", "back", "body"]  # lameness_explain.REGIONS minus background
NAMES = {"hooves": "Hooves", "front_legs": "Front legs", "hind_legs": "Hind legs", "head": "Head + neck",
         "tail": "Tail base", "back": "Back", "body": "Rest of body", "background": "Background"}
COLORS = {"hooves": (0.85, 0.10, 0.10), "front_legs": (1.00, 0.55, 0.00), "hind_legs": (0.15, 0.70, 0.15),
          "head": (0.10, 0.35, 0.95), "tail": (0.90, 0.10, 0.85), "back": (0.55, 0.25, 0.85),
          "body": (0.92, 0.92, 0.92), "background": (0.55, 0.55, 0.55)}
GREY = (0.75, 0.75, 0.75)  # mesh parts outside every 2D region (hanging tail)
KP = "dlc18"  # --kp
# model: (figure title, regions CSV)
MODELS = {
    "baseline": ("Baseline (ft4, epoch 7)", EXPL / "regions_test.csv"),
    "center_delta": ("center_delta (main model)", EXPL / "dinov3_ft4_720_center_delta" / "regions_test.csv"),
    # center_delta + per-frame video adversary 0.1; select with --models
    "cd_advframe_video01": ("center_delta + video adversary (main model)",
                            EXPL / "dinov3_ft4_720_center_delta_advframe_video01" / "regions_test.csv"),
}
GROUPS = [("all", "All test clips"), ("clinical lame", "Clinical, lame"), ("clinical control", "Clinical, control"),
          ("induced lame", "Induced, lame"), ("induced control", "Induced, control")]


def blender(*args):
    """Runs cow_mesh_render.py in Blender with these arguments; raises if it did not render or dump."""
    result = subprocess.run(["blender", "-b", "-P", str(HERE / "cow_mesh_render.py"), "--", "--glb", str(GLB),
                             *map(str, args)], capture_output=True, text=True)
    if result.returncode or "rendered" not in result.stdout and "dumped" not in result.stdout:
        raise RuntimeError(result.stdout[-2000:] + result.stderr[-2000:])


def mesh() -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles of the mesh (dumped by Blender the first time)."""
    if not (OUT / "verts.npy").exists():
        OUT.mkdir(parents=True, exist_ok=True)
        blender("--dump", OUT)
    return np.load(OUT / "verts.npy"), np.load(OUT / "faces.npy")


def labels(vertices: np.ndarray) -> np.ndarray:
    """Region of every vertex (index into REGIONS; -1 = grey).

    Mesh: head towards +x, z up, ground at z = -0.527.

    Args:
        vertices (np.ndarray): [n, 3] world coordinates

    Returns:
        np.ndarray: [n] region indices
    """
    x, y, z = vertices.T
    region = np.full(len(vertices), REGIONS.index("body"))

    # back: band within 0.07 below the local top line, withers to hips (2D: discs 0.06 + lines along the back)
    bins = np.round(x / 0.02).astype(int)
    top = {x_bin: z[bins == x_bin].max() for x_bin in np.unique(bins)}
    back = (x > -1.06) & (x < -0.43) & (z > np.array([top[x_bin] for x_bin in bins]) - 0.07)
    hanging_tail = (x < -1.075) & (np.abs(y) < 0.035) & (z < -0.04)
    udder = (x > -0.99) & (x < -0.87) & (np.abs(y) < 0.045) & (z < -0.20)
    tail = np.linalg.norm(vertices - np.array([-1.105, 0.0, 0.015]), axis=1) < 0.07
    head = (x > -0.40) & (z > -0.26)
    hind = (x < -0.945) & (z < -0.20) & ~udder & ~hanging_tail
    front = (x > -0.58) & (x < -0.42) & (z < -0.27)
    hooves = z < -0.475

    # lowest precedence first, as lameness_explain.region_fractions (hooves win)
    for name, mask in (("back", back), ("tail", tail), ("head", head), ("hind_legs", hind), ("front_legs", front),
                       ("hooves", hooves)):
        region[mask] = REGIONS.index(name)
    region[hanging_tail & ~tail] = -1
    return region


SA39_REGIONS = ["hooves", "front_lower_legs", "hind_lower_legs", "eyes", "ears", "muzzle", "front_upper_legs",
                "hind_upper_legs", "tail", "face", "neck", "back", "belly", "body"]
SA39_NAMES = {"hooves": "Hooves", "front_lower_legs": "Front lower legs", "hind_lower_legs": "Hind lower legs",
              "eyes": "Eyes", "ears": "Ears", "muzzle": "Muzzle", "front_upper_legs": "Front upper legs",
              "hind_upper_legs": "Hind upper legs", "tail": "Tail", "face": "Rest of face", "neck": "Neck + throat",
              "back": "Back", "belly": "Belly", "body": "Rest of body", "background": "Background"}
SA39_COLORS = {"hooves": (0.85, 0.10, 0.10), "front_lower_legs": (1.00, 0.55, 0.00), "front_upper_legs": (1.00, 0.80, 0.45),
               "hind_lower_legs": (0.15, 0.62, 0.15), "hind_upper_legs": (0.60, 0.88, 0.50), "eyes": (1.00, 0.88, 0.00),
               "ears": (0.00, 0.80, 0.80), "muzzle": (0.95, 0.45, 0.60), "face": (0.10, 0.35, 0.95),
               "neck": (0.50, 0.72, 1.00), "tail": (0.90, 0.10, 0.85), "back": (0.55, 0.25, 0.85),
               "belly": (0.60, 0.40, 0.20), "body": (0.92, 0.92, 0.92), "background": (0.55, 0.55, 0.55)}


def labels_sa39(vertices: np.ndarray) -> np.ndarray:
    """Region of every vertex as index into SA39_REGIONS, matching the 2D SuperAnimal masks.

    Positions read off the textured asset: eye at x -0.215 z 0, ears x -0.31..-0.25 sticking out to |y| 0.135,
    muzzle x > -0.185, front knee (carpus) z -0.375, hock z -0.32, hoof z < -0.475.
    """
    x, y, z = vertices.T
    region = np.full(len(vertices), SA39_REGIONS.index("body"))

    bins = np.round(x / 0.02).astype(int)
    top = {x_bin: z[bins == x_bin].max() for x_bin in np.unique(bins)}
    back = (x > -1.06) & (x < -0.43) & (z > np.array([top[x_bin] for x_bin in bins]) - 0.07)
    # tail base and the hanging tail
    tail = ((np.linalg.norm(vertices - np.array([-1.105, 0.0, 0.015]), axis=1) < 0.06)
            | ((x < -1.075) & (np.abs(y) < 0.035) & (z < -0.04)))
    belly = (np.abs(x + 0.72) < 0.065) & (z < -0.235)
    neck = (x > -0.47) & (z > -0.22)
    face = (x > -0.31) & (z > -0.12)
    udder = (x > -0.99) & (np.abs(y) < 0.045) & (z < -0.20)
    hind = (x < -0.94) & ~tail & ~udder
    hind_upper = hind & (z < -0.17) & (z >= -0.32)
    front = (x > -0.58) & (x < -0.42)
    front_upper = front & (z < -0.27) & (z >= -0.375)
    muzzle = x > -0.185
    ears = (x > -0.315) & (x < -0.25) & (np.abs(y) > 0.06) & (z > -0.04)
    eyes = (np.abs(x + 0.213) < 0.014) & (np.abs(z + 0.003) < 0.012) & (np.abs(y) > 0.035)
    hind_lower = hind & (z < -0.32)
    front_lower = front & (z < -0.375)
    hooves = z < -0.475

    # lowest precedence first: SA_PARTS order reversed
    for name, mask in (("back", back), ("neck", neck), ("belly", belly), ("face", face), ("tail", tail),
                       ("hind_upper_legs", hind_upper), ("front_upper_legs", front_upper), ("muzzle", muzzle),
                       ("ears", ears), ("eyes", eyes), ("hind_lower_legs", hind_lower), ("front_lower_legs", front_lower),
                       ("hooves", hooves)):
        region[mask] = SA39_REGIONS.index(name)
    return region


def smooth_values(values: np.ndarray, faces: np.ndarray, iterations: int = 4) -> np.ndarray:
    """A few rounds of neighbour averaging so the region seams blend.

    Args:
        values (np.ndarray): [n] value per vertex; NaN = keep grey
        faces (np.ndarray): [m, 3] triangles
        iterations (int): rounds of averaging

    Returns:
        np.ndarray: [n] smoothed values (NaN stays NaN)
    """
    num_vertices = len(values)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    valid = ~np.isnan(values)
    smoothed = np.where(valid, values, 0.0)
    for _ in range(iterations):
        neighbour_sum = np.bincount(edges[:, 0], weights=smoothed[edges[:, 1]] * valid[edges[:, 1]], minlength=num_vertices)
        neighbour_count = np.bincount(edges[:, 0], weights=valid[edges[:, 1]].astype(float), minlength=num_vertices)
        smoothed = np.where(valid, (smoothed + neighbour_sum) / (1 + neighbour_count), 0.0)
    return np.where(valid, smoothed, np.nan)


def render_colors(colors: np.ndarray, prefix, views: str = "side,front34,rear34"):
    """Renders the mesh with per-vertex colours to <prefix>_<view>.png."""
    np.save(OUT / "_colors.npy", colors)
    blender("--colors", OUT / "_colors.npy", "--out", prefix, "--views", views)


def group_values(path: Path) -> dict:
    """Attention values per group and region from a regions CSV of lameness_explain.py.

    Args:
        path (Path): regions CSV

    Returns:
        dict: {group: {region: dict(A=normalised attention, enrich, direction, share, area), "n": clips}}
    """
    with open(path) as file:
        results = list(csv.DictReader(file))

    out = {}
    for group, _ in GROUPS:
        if group == "all":
            selected = results
        else:
            source, label = group.split()
            selected = [result for result in results
                        if result["source"] == source and int(result["label"]) == (label == "lame")]

        values = {}
        for region in REGIONS + ["background"]:
            region_results = [result for result in selected if result["region"] == region]
            means = {column: np.mean([float(result[column]) for result in region_results])
                     for column in ("area", "abs_share", "pos_share", "neg_share")}
            values[region] = dict(share=means["abs_share"], area=means["area"],
                                  enrich=means["abs_share"] / means["area"],
                                  direction=(means["pos_share"] - means["neg_share"]) / means["abs_share"])

        # normalised over the cow regions; the background on the same scale, but not part of the sum
        total = sum(values[region]["enrich"] for region in REGIONS)
        for region in REGIONS:
            values[region]["A"] = values[region]["enrich"] / total
        values["background"]["A"] = values["background"]["enrich"] / total
        out[group] = dict(values, n=len({result["clip"] for result in selected}))
    return out


def img(path) -> np.ndarray:
    """Loads a render on a white background, cropped to the cow with a small margin."""
    image = plt.imread(path)
    # transparent background -> white
    if image.shape[2] == 4:
        image = image[..., :3] * image[..., 3:] + (1 - image[..., 3:])
    ys, xs = np.where(image.min(2) < 0.98)
    pad = 10
    return image[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]


def prototype(vertices: np.ndarray, faces: np.ndarray, region: np.ndarray):
    """Figure of the body regions on the mesh with their colours and areas (fig_prototype)."""
    colors = np.array([COLORS[REGIONS[index]] if index >= 0 else GREY for index in region])
    render_colors(colors, OUT / "prototype")

    fig = plt.figure(figsize=(12, 4.2))
    grid = fig.add_gridspec(2, 3, width_ratios=[2.2, 1, 1.1], height_ratios=[1, 1])
    ax = fig.add_subplot(grid[:, 0])
    ax.imshow(img(OUT / "prototype_side.png"))
    ax.axis("off")
    for row, view in enumerate(("front34", "rear34")):
        ax = fig.add_subplot(grid[row, 1])
        ax.imshow(img(OUT / f"prototype_{view}.png"))
        ax.axis("off")

    # table: region, colour and its mean share of the 720 px crop (all test clips)
    ax = fig.add_subplot(grid[:, 2])
    ax.axis("off")
    baseline_path = MODELS["baseline"][1]
    if baseline_path.exists():
        area = group_values(baseline_path)["all"]
    else:
        area = {name: {"area": np.nan} for name in REGIONS + ["background"]}
    if KP == "dlc18":
        extra = [["Hanging tail*", "(191, 191, 191)", "-"]]
    else:
        extra = []
    rows = [[NAMES[name], "(%d, %d, %d)" % tuple(round(channel * 255) for channel in COLORS[name]),
             f"{area[name]['area']:.1%}"] for name in REGIONS]
    rows += extra + [[NAMES["background"], "-", f"{area['background']['area']:.1%}"]]
    table = ax.table(cellText=rows, colLabels=["Region", "RGB", "Area in frame"], loc="center", cellLoc="left",
                     colWidths=[0.42, 0.36, 0.3])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.4)

    if extra:
        table_regions = REGIONS + [None] + ["background"]
    else:
        table_regions = REGIONS + ["background"]
    for index, name in enumerate(table_regions):
        if name:
            table[index + 1, 0].set_facecolor(COLORS[name])
        else:
            table[index + 1, 0].set_facecolor(GREY)
        table[index + 1, 0].set_alpha(0.55)
    if extra:
        ax.text(0.0, 0.02, "* outside every 2D part mask (counted as background in 2D)", fontsize=7, transform=ax.transAxes)

    if KP == "dlc18":
        source = "DLC part masks)"
    else:
        source = "masks of the 39 SuperAnimal-Quadruped keypoints)"
    fig.suptitle("Body regions on the 3D prototype (from the 2D " + source, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_prototype.png", dpi=200)
    fig.savefig(OUT / "fig_prototype.pdf")
    plt.close(fig)


def value_colors(values_by_region: dict, region: np.ndarray, faces: np.ndarray, cmap: str, vmin: float, vmax: float,
                 smooth: bool = True) -> np.ndarray:
    """Per-vertex RGB of a value per region through a colour map (grey where the value is NaN)."""
    values = np.array([values_by_region[REGIONS[index]] if index >= 0 else np.nan for index in region], float)
    if smooth:
        values = smooth_values(values, faces)
    rgb = plt.get_cmap(cmap)(np.clip((values - vmin) / (vmax - vmin), 0, 1))[:, :3]
    rgb[np.isnan(values)] = GREY
    return rgb


def example_panel(ax, model: str, example_dir, clip: str):
    """2D attention of one frame: |attribution| over the crop frame (the paper's "model attention")."""
    import cv2

    path = Path(example_dir) / model / f"{clip}_maps.npz"
    if not path.exists():
        ax.text(0.5, 0.5, f"no maps for {clip}", ha="center")
        ax.axis("off")
        return

    saved = np.load(path)
    maps = saved["maps"]
    frame_indices = saved["idx"]
    # the middle embedded frame: the same frame for every model
    middle = len(maps) // 2
    with open(ROOT / "lameness_crops" / "s720" / "metadata.csv") as file:
        meta = {row["clip"]: row for row in csv.DictReader(file)}[clip]
    capture = cv2.VideoCapture(str(ROOT / "lameness_crops" / "s720" / meta["split"] / meta["label"] / f"{clip}.mp4"))
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_indices[middle]))
    ok, image = capture.read()
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0

    attention = cv2.resize(np.abs(maps[middle]).astype(np.float32), image.shape[:2][::-1], interpolation=cv2.INTER_CUBIC)
    attention = np.clip(attention / np.percentile(attention, 99.5), 0, 1)
    heat = plt.get_cmap("jet")(attention)[..., :3]
    ax.imshow(image * 0.45 + heat * 0.55)
    ax.axis("off")


def attention_figure(model: str, title: str, values: dict, vmax: float, region: np.ndarray, faces: np.ndarray,
                     example_dir, clips: list[str]):
    """Per model, all clips: (a) 2D attention, (b, c) 3D attention, (d) bars (the paper's fig. 9/10)."""
    render_colors(value_colors({name: values[name]["A"] for name in REGIONS}, region, faces, "viridis", 0, vmax),
                  OUT / f"att_{model}_all")
    fig = plt.figure(figsize=(13, 7.2))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.15, 1])

    for column, clip in enumerate(clips):
        ax = fig.add_subplot(grid[0, column])
        example_panel(ax, model, example_dir, clip)
        if column == 0:
            source = "induced"
        else:
            source = "clinical"
        ax.set_title(f"(a{column + 1}) 2D attention, {source} lame clip", fontsize=9)

    ax = fig.add_subplot(grid[0, 2:])
    ax.imshow(img(OUT / f"att_{model}_all_side.png"))
    ax.axis("off")
    ax.set_title("(b) Attention on the 3D prototype (all 824 test clips)", fontsize=9)
    scalar_map = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, vmax))
    fig.colorbar(scalar_map, ax=ax, fraction=0.03, pad=0.01, label="normalised attention")

    ax = fig.add_subplot(grid[1, :2])
    ax.imshow(np.hstack([_pad_to(img(OUT / f"att_{model}_all_{view}.png"), 600) for view in ("front34", "rear34")]))
    ax.axis("off")
    ax.set_title("(c) Front and rear three-quarter views", fontsize=9)

    ax = fig.add_subplot(grid[1, 2:])
    order = sorted(REGIONS, key=lambda name: values[name]["A"])
    ax.barh([NAMES[name] for name in order], [values[name]["A"] for name in order],
            color=[COLORS[name] for name in order], edgecolor="k", linewidth=0.5)
    ax.set_xlabel("Normalised attention per unit area (sum = 1)", fontsize=8)
    ax.set_title(f"(d) Regional quantification (background: {values['background']['A']:.3f} on the same scale, "
                 f"{values['background']['share']:.0%} of all attribution)", fontsize=8)
    ax.tick_params(labelsize=8)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_attention_{model}.png", dpi=200)
    fig.savefig(OUT / f"fig_attention_{model}.pdf")
    plt.close(fig)


def groups_figure(kind: str, cmap: str, lo: float, hi: float, key: str, colorbar_label: str, values: dict,
                  region: np.ndarray, faces: np.ndarray):
    """Groups x models side views of the magnitude or the direction (the paper's fig. 11, population level)."""
    fig, axs = plt.subplots(len(MODELS), len(GROUPS) - 1, figsize=(16, 3.6 * len(MODELS)))
    for row, model in enumerate(MODELS):
        for column, (group, group_title) in enumerate(GROUPS[1:]):
            group_values_ = values[model][group]
            prefix = OUT / f"{kind}_{model}_{group.replace(' ', '_')}"
            colors = value_colors({name: group_values_[name][key] for name in REGIONS}, region, faces, cmap, lo, hi)
            render_colors(colors, prefix, views="side")
            ax = axs[row, column]
            ax.imshow(img(f"{prefix}_side.png"))
            ax.axis("off")

            # the two regions with the largest values in the title
            top = sorted(REGIONS, key=lambda name: -abs(group_values_[name][key]))[:2]
            if key == "direction":
                top_text = ", ".join(f"{NAMES[name]} {group_values_[name][key]:+.2f}" for name in top)
            else:
                top_text = ", ".join(f"{NAMES[name]} {group_values_[name][key]:.2f}" for name in top)
            ax.set_title(f"{group_title} ({group_values_['n']} clips)\n" + top_text, fontsize=8)
        axs[row, 0].text(-0.05, 0.5, MODELS[model][0], transform=axs[row, 0].transAxes, rotation=90, va="center",
                         ha="right", fontsize=10)

    scalar_map = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi))
    fig.colorbar(scalar_map, ax=axs, fraction=0.015, pad=0.01, label=colorbar_label)
    if kind == "magnitude":
        title = "Regional attention per unit area by group"
    else:
        title = "Direction of the attribution per region (red = towards lame, blue = towards healthy)"
    fig.suptitle(title, fontsize=12)
    fig.savefig(OUT / f"fig_groups_{kind}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"fig_groups_{kind}.pdf", bbox_inches="tight")
    plt.close(fig)


def figures(example_dir, clips: list[str]):
    """All attention figures and the numbers behind them (regional_values.csv)."""
    vertices, faces = mesh()
    region = labels(vertices)
    values = {model: group_values(path) for model, (_, path) in MODELS.items()}
    vmax = max(values[model][group][name]["A"] for model in values for group, _ in GROUPS for name in REGIONS)

    for model, (title, _) in MODELS.items():
        attention_figure(model, title, values[model]["all"], vmax, region, faces, example_dir, clips)

    # magnitude (viridis) and direction (RdBu, red = towards lame)
    groups_figure("magnitude", "viridis", 0, vmax, "A", "normalised attention", values, region, faces)
    groups_figure("direction", "RdBu_r", -0.75, 0.75, "direction", "(towards lame - towards healthy) / all", values,
                  region, faces)

    # the numbers behind the figures
    with open(OUT / "regional_values.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "group", "n_clips", "region", "area", "share", "enrichment", "normalised_attention",
                         "direction"])
        for model in values:
            for group, _ in GROUPS:
                for name in REGIONS + ["background"]:
                    value = values[model][group][name]
                    writer.writerow([model, group, values[model][group]["n"], name, round(value["area"], 4),
                                     round(value["share"], 4), round(value["enrich"], 3), round(value["A"], 4),
                                     round(value["direction"], 3)])


def _pad_to(image: np.ndarray, height: int) -> np.ndarray:
    """Scales an image to a height (nearest neighbour) for side-by-side panels."""
    scale = height / image.shape[0]
    ys = (np.arange(height) / scale).astype(int).clip(0, image.shape[0] - 1)
    xs = (np.arange(int(image.shape[1] * scale)) / scale).astype(int).clip(0, image.shape[1] - 1)
    return image[ys][:, xs]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("cmd", choices=["prototype", "figures"])
    parser.add_argument("--kp", choices=["dlc18", "sa39"], default="dlc18")
    parser.add_argument("--example-dir", default=str(OUT / "examples"),
                        help="<dir>/<model>/<clip>_maps.npz from lameness_explain.py video --maps-only")
    parser.add_argument("--clips", nargs=2, default=["cow_864_26_s00", "cow_666_1016_s00"],
                        help="example clips for panel (a): induced lame, clinical lame")
    parser.add_argument("--models", nargs="+", default=["baseline", "center_delta"], choices=list(MODELS),
                        help="models of the figures (rows of the group figures), in order")
    parser.add_argument("--out-sub", default="", help="write into this subfolder of the output (keeps the default figures)")
    args = parser.parse_args()

    KP = args.kp
    MODELS = {model: MODELS[model] for model in args.models}
    # SuperAnimal regions: their own names, colours, vertex labels, regions CSVs and output folder
    if KP == "sa39":
        REGIONS, NAMES, COLORS, labels = SA39_REGIONS, SA39_NAMES, SA39_COLORS, labels_sa39
        MODELS = {model: (title, path.with_name(path.stem + "_sa39.csv")) for model, (title, path) in MODELS.items()}
        OUT = OUT / "sa39"
        (OUT / "verts.npy").parent.mkdir(parents=True, exist_ok=True)
        for name in ("verts.npy", "faces.npy"):
            if not (OUT / name).exists():
                (OUT / name).symlink_to(OUT.parent / name)
    # the mesh dump (verts/faces) is shared with the subfolder
    if args.out_sub:
        sub = OUT / args.out_sub
        sub.mkdir(parents=True, exist_ok=True)
        for name in ("verts.npy", "faces.npy"):
            if not (sub / name).exists():
                (sub / name).symlink_to((OUT / name).resolve())
        OUT = sub
    OUT.mkdir(parents=True, exist_ok=True)

    if args.cmd == "prototype":
        vertices, faces = mesh()
        prototype(vertices, faces, labels(vertices))
    else:
        figures(args.example_dir, args.clips)
    print("->", OUT)
