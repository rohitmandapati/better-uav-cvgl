import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(".")
OUT = ROOT / "outputs/report_figures"
OUT.mkdir(parents=True, exist_ok=True)

RUNS = {
    "E1": "E1_cached_9189222",
    "E2": "E2_cached_9189223",
    "E3": "E3_9189228",
    "E4": "E4_9189226",
    "E5": "E5_9189227",
    "E6": "E6_9189229",
    "E7": "E7_cached_9193454",
    "E8": "E8_9193455",
    "E9": "E9_9196968",
    "E10": "E10_9196969",
}

COLORS = {
    "baseline": "#64748b",
    "softmax": "#9ca3af",
    "cosine": "#2563eb",
    "a1": "#9333ea",
    "frozen": "#2563eb",
    "finetune": "#d97706",
    "selective": "#059669",
    "oracle": "#111827",
    "failure": "#dc2626",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def save(fig, name):
    for ext in ("png", "pdf"):
        path = OUT / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
        print(f"Saved {path}")

    plt.close(fig)


def load_validation(exp):
    path = (
        ROOT / "outputs/training"
        / RUNS[exp]
        / "validation_metrics.json"
    )

    with open(path) as f:
        return json.load(f)


def model_predictions(exp, split, constrained=False):
    checkpoint = (
        "best_pose_constrained"
        if constrained else "best_model"
    )

    directory = (
        ROOT / "outputs/test1_models"
        / f"{RUNS[exp]}_{checkpoint}"
    )

    paths = sorted(directory.glob("shift_*.csv"))

    paths = [
        p for p in paths
        if p.name.endswith("_grid.csv") == (split == "grid")
    ]

    if not paths:
        raise FileNotFoundError(directory)

    return pd.read_csv(paths[-1], float_precision="round_trip")


def baseline_predictions(split):
    name = (
        "shift_20261119_165201_grid.csv"
        if split == "grid"
        else "shift_20261119_151202.csv"
    )

    return pd.read_csv(
        ROOT / "outputs/test1" / name,
        float_precision="round_trip",
    )


def similarities(df):
    return df[["sim1", "sim2", "sim3", "sim4"]].to_numpy()


def max_cosine(df):
    return similarities(df).max(axis=1)


def max_softmax(df):
    s = similarities(df)
    e = np.exp(s - s.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True)).max(axis=1)


# ==========================================================
# FIGURE 1: Architecture trade-off
# ==========================================================

def figure_architecture():

    fig, ax = plt.subplots(figsize=(5.6, 3.6))

    validation = {
        exp: load_validation(exp)
        for exp in RUNS
    }

    reference = validation["E9"]["checkpoint_policies"][
        "pose_constrained"
    ]["reference"]

    reference_error = reference["unshifted_pos_err_m"]
    position_limit = 1.1 * reference_error

    ax.axvspan(
        0, position_limit,
        color=COLORS["selective"],
        alpha=0.07,
    )

    ax.axvline(
        position_limit,
        color=COLORS["selective"],
        linestyle="--",
        linewidth=0.9,
        label="110% pretrained position error",
    )

    offsets = {
        "E1": (5, -2),
        "E2": (-35, 22),
        "E3": (5, -2),
        "E4": (-20, 6),
        "E6": (6, -8),
        "E7": (-35, -25),
        "E8": (5, 4),
        "E9": (12, 16),
        "E10": (5, 4),
        "E9-C": (12, -18),
    }

    categories = [
        ("E1", "frozen"),
        ("E2", "frozen"),
        ("E3", "finetune"),
        ("E4", "finetune"),
        ("E6", "finetune"),
        ("E7", "frozen"),
        ("E8", "finetune"),
        ("E9", "selective"),
        ("E10", "selective"),
        ("E9-C", "selective"),
    ]

    for exp, category in categories:

        if exp == "E9-C":
            p = validation["E9"]["checkpoint_policies"][
                "pose_constrained"
            ]
        else:
            p = validation[exp]["checkpoint_policies"][
                "unconstrained"
            ]

        x = p["unshifted_pos_err_m"]
        y = p["validation_selection_value"]

        ax.scatter(
            x, y,
            s=24 if exp in ("E2", "E7") else 35,
            marker="X" if exp == "E10" else "o",
            color=COLORS[category],
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
        )

        ax.annotate(
            exp,
            (x, y),
            xytext=offsets[exp],
            textcoords="offset points",
            fontsize=8,
            color=COLORS[category],
            fontweight="medium",
            arrowprops=dict(
                arrowstyle="-",
                color=COLORS[category],
                linewidth=0.6,
                shrinkA=2,
                shrinkB=3,
            ) if exp in ("E2", "E7", "E9", "E9-C") else None,
        )

    for category, label in [
        ("frozen", "Frozen"),
        ("finetune", "Fine-tuned"),
        ("selective", "Selective pose supervision"),
    ]:
        ax.scatter(
            [], [],
            s=30,
            color=COLORS[category],
            label=label,
        )

    ax.set_xlabel("Unshifted position error (m)")
    ax.set_ylabel("Mean validation AUROC")
    ax.set_xlim(7.5, 18)
    ax.set_ylim(0.64, 0.96)

    ax.grid(alpha=0.15)
    ax.scatter(
        [], [],
        marker="X",
        s=35,
        color=COLORS["selective"],
        label="Selective gradients (E10)",
    )

    ax.legend(
        loc="lower left",
        frameon=False,
        fontsize=7,
    )

    fig.tight_layout()
    save(fig, "fig_architecture_tradeoff")


# ==========================================================
# FIGURE 2: Held-out risk-coverage
# ==========================================================

def risk_coverage(scores, bad):

    scores = np.asarray(scores, dtype=float)
    bad = np.asarray(bad, dtype=bool)

    order = np.argsort(-scores, kind="stable")

    sorted_scores = scores[order]
    sorted_bad = bad[order]

    cumulative_bad = np.cumsum(sorted_bad)
    counts = np.arange(1, len(scores) + 1)

    # Equal scores must be accepted or rejected together.
    ends = np.r_[
        np.flatnonzero(
            sorted_scores[1:] != sorted_scores[:-1]
        ),
        len(scores) - 1,
    ]

    coverage = counts[ends] / len(scores)
    risk = cumulative_bad[ends] / counts[ends]

    return coverage, risk


def calibrate(scores, bad, budget=0.10):

    coverage, risk = risk_coverage(scores, bad)

    eligible = np.flatnonzero(risk <= budget)

    if len(eligible) == 0:
        return np.inf

    k = eligible[-1]

    scores_sorted = np.sort(scores)[::-1]
    accepted = int(round(coverage[k] * len(scores)))

    return scores_sorted[accepted - 1]


def operating_point(scores, bad, threshold):

    accepted = scores >= threshold

    coverage = accepted.mean()

    if not accepted.any():
        return coverage, np.nan

    return coverage, bad[accepted].mean()


def a1_features(df):

    s = similarities(df)

    return np.column_stack([
        np.sort(s, axis=1),
        s.mean(axis=1),
        s.std(axis=1),
    ])


def figure_risk_coverage():

    val_paths = {
        "grid":
            ROOT / "outputs/a1/"
            "shift_20261206_113831_grid_val.csv",
        "continuous":
            ROOT / "outputs/a1/"
            "shift_20261206_114540_val.csv",
    }

    val_data = {
        split: pd.read_csv(
            path, float_precision="round_trip"
        )
        for split, path in val_paths.items()
    }

    pooled = pd.concat(
        list(val_data.values()),
        ignore_index=True,
    )

    a1 = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(32, 16),
            early_stopping=True,
            max_iter=500,
            random_state=0,
        ),
    )

    a1.fit(
        a1_features(pooled),
        (pooled["case"] <= 2).astype(int),
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(6.8, 2.8),
        sharex=True,
        sharey=True,
    )

    model_specs = [
        ("E2", "containment_logit", "coverage_head",
         "#2563eb", "Learned coverage (E2)"),

        ("E4", "containment_logit", "coverage_head",
         "#d97706", "Fine-tuned coverage (E4)"),

        ("E9", "adaptive_fifth_valid_logit",
         "adaptive_fifth_logit",
         "#059669", "Adaptive rejection (E9)"),
    ]

    baseline_specs = [
        (
            "Max softmax",
            max_softmax,
            COLORS["softmax"],
            ":",
        ),
        (
            "Max cosine",
            max_cosine,
            "#64748b",
            "--",
        ),
        (
            "A1 (MLP)",
            lambda df: a1.predict_proba(
                a1_features(df)
            )[:, 1],
            COLORS["a1"],
            "-.",
        ),
    ]

    for ax, split in zip(
        axes, ["grid", "continuous"]
    ):

        test = baseline_predictions(split)
        val = val_data[split]

        bad_test = test["pos_err_m"].to_numpy() > 64
        bad_val = val["pos_err_m"].to_numpy() > 64

        # Original Bearing-UAV confidence baselines.
        for name, score_fn, color, linestyle in baseline_specs:

            test_scores = score_fn(test)
            val_scores = score_fn(val)

            threshold = calibrate(
                val_scores, bad_val
            )

            c, r = risk_coverage(
                test_scores, bad_test
            )

            ax.plot(
                c * 100,
                r * 100,
                label=name,
                color=color,
                linestyle=linestyle,
                linewidth=1.4,
            )

            op_c, op_r = operating_point(
                test_scores, bad_test, threshold
            )

            ax.scatter(
                op_c * 100, op_r * 100,
                color=color,
                s=20,
                zorder=5,
            )

        # Learned detector checkpoints.
        for exp, column, detector, color, label in model_specs:

            df = model_predictions(exp, split)
            scores = df[column].to_numpy()
            bad = df["pos_err_m"].to_numpy() > 64

            metrics = load_validation(exp)
            threshold = metrics["thresholds"][
                split
            ][detector]["threshold"]

            c, r = risk_coverage(scores, bad)

            ax.plot(
                c * 100,
                r * 100,
                label=label,
                color=color,
                linewidth=1.7,
            )

            op_c, op_r = operating_point(
                scores, bad, threshold
            )

            ax.scatter(
                op_c * 100, op_r * 100,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                s=28,
                zorder=6,
            )

        # Oracle ranks original model predictions by true error.
        c, r = risk_coverage(
            -test["pos_err_m"].to_numpy(),
            bad_test,
        )

        ax.plot(
            c * 100,
            r * 100,
            color=COLORS["oracle"],
            linestyle="--",
            linewidth=1.1,
            label="Pretrained pose oracle",
        )

        ax.axhline(
            10,
            color="#dc2626",
            linestyle=":",
            linewidth=1.1,
            label="10% risk budget",
        )

        ax.set_title(
            "(a) Grid shifts"
            if split == "grid"
            else "(b) Continuous shifts"
        )

        ax.set_xlabel("Acceptance coverage (%)")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 70)
        ax.grid(alpha=0.15)

    axes[0].set_ylabel("Severe-error risk (%)")

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=7,
    )

    fig.tight_layout(rect=(0, 0.15, 1, 1))

    save(fig, "fig_risk_coverage")


# ==========================================================
# FIGURE 3: Sequential and closed-loop trajectories
# ==========================================================

MAP_DIR = (
    ROOT / "external/bearinguav/"
    "Bearing_UAV_90K/city_rsi"
)


def map_background(ax, city):

    candidates = sorted([
        p for p in MAP_DIR.rglob("*")
        if p.suffix.lower() in {
            ".png", ".jpg", ".jpeg", ".tif", ".tiff"
        }
        and city.lower() in str(p).lower()
    ])

    for path in candidates:

        try:
            img = plt.imread(path)

            if min(img.shape[:2]) < 1024:
                continue

            ax.imshow(
                img,
                extent=(0, 1024, 0, 1024),
                origin="upper",
                alpha=0.45,
                zorder=0,
            )

            return

        except Exception:
            continue

    print(f"Warning: no map background found for {city}")



def plot_line(
    ax,
    df,
    true=True,
    arrows=False,
    endpoints=False,
    **kwargs
):
    df = df.sort_values("step")

    if true:
        xcol, ycol = "gt_x_m", "gt_y_m"
    else:
        xcol, ycol = "estimate_x_m", "estimate_y_m"

    xy = df[[xcol, ycol]].to_numpy(dtype=float)
    xy = xy[np.isfinite(xy).all(axis=1)]

    if len(xy) == 0:
        return

    color = kwargs.get("color", "#111827")

    ax.plot(
        xy[:, 0],
        xy[:, 1],
        solid_capstyle="butt",
        dash_capstyle="butt",
        solid_joinstyle="round",
        dash_joinstyle="round",
        **kwargs
    )

    if arrows and len(xy) > 2:

        delta = np.diff(xy, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        valid = np.flatnonzero(lengths > 1e-6)

        if len(valid):

            indices = valid[
                np.linspace(
                    0,
                    len(valid) - 1,
                    min(5, len(valid)),
                    dtype=int
                )
            ]

            for i in indices:

                p = xy[i]
                q = xy[i + 1]

                tail = p + 0.20 * (q - p)
                tip = p + 0.80 * (q - p)

                ax.annotate(
                    "",
                    xy=tip,
                    xytext=tail,
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": color,
                        "lw": 1.3,
                        "mutation_scale": 9,
                        "shrinkA": 0,
                        "shrinkB": 0,
                    },
                    zorder=6,
                )

    if endpoints:

        ax.scatter(
            xy[0, 0],
            xy[0, 1],
            marker="o",
            s=30,
            facecolor=color,
            edgecolor="white",
            linewidth=0.7,
            zorder=7,
        )

        ax.scatter(
            xy[-1, 0],
            xy[-1, 1],
            marker="s",
            s=30,
            facecolor=color,
            edgecolor="white",
            linewidth=0.7,
            zorder=7,
        )


def trajectory_axes(ax):

    ax.set_aspect("equal")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.grid(alpha=0.12)


def fit_bounds(ax, frames, margin=35):

    xs, ys = [], []

    for df in frames:

        for column in ["gt_x_m", "estimate_x_m"]:
            xs.extend(df[column].dropna())

        for column in ["gt_y_m", "estimate_y_m"]:
            ys.extend(df[column].dropna())

    ax.set_xlim(
        min(xs) - margin,
        max(xs) + margin,
    )

    ax.set_ylim(
        min(ys) - margin,
        max(ys) + margin,
    )



def figure_navigation():

    seq = pd.read_csv(
        ROOT / "outputs/navigation/"
        "test23_9053700/steps.csv"
    )

    seq = seq[seq["stride"] == 1]

    goal = pd.read_csv(
        ROOT / "outputs/goal_navigation/"
        "test4_9065703/steps.csv"
    )

    tasks = pd.read_csv(
        ROOT / "outputs/goal_navigation/"
        "test4_9065703/tasks.csv"
    )

    episodes = pd.read_csv(
        ROOT / "outputs/goal_navigation/"
        "test4_9065703/episodes.csv"
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12.5, 4.8),
    )

    BLACK = "#111827"
    RED = "#dc2626"
    BLUE = "#2563eb"
    GREEN = "#059669"
    ORANGE = "#d97706"

    route = sorted(seq["route_id"].unique())[0]
    r = seq[seq["route_id"] == route]
    city = r["city"].iloc[0]

    oracle = r[r["mode"] == "oracle"]
    raw = r[r["mode"] == "closed-loop"]
    heading = r[r["mode"] == "closed-loop-heading"]
    gated = r[r["mode"] == "gated-heading@0.5562"]

    # Panel A: Uncompensated localization
    ax = axes[0]

    map_background(ax, city)

    plot_line(
        ax,
        oracle,
        color=BLACK,
        linewidth=2.0,
        label="Ground truth",
        arrows=True,
        endpoints=True,
    )

    plot_line(
        ax,
        raw,
        true=False,
        color=RED,
        linewidth=1.8,
        linestyle="--",
        label="Uncompensated estimate",
        endpoints=True,
    )

    trajectory_axes(ax)
    fit_bounds(ax, [raw, oracle], margin=45)

    ax.set_title(
        "(a) Uncompensated",
        fontsize=12,
        pad=12,
    )

    # Panel B: Motion-compensated localization
    ax = axes[1]

    map_background(ax, city)

    plot_line(
        ax,
        oracle,
        color=BLACK,
        linewidth=2.0,
        label="Ground truth",
        arrows=True,
        endpoints=True,
    )

    plot_line(
        ax,
        heading,
        true=False,
        color=BLUE,
        linewidth=1.6,
        linestyle="--",
        label="Heading prior",
    )

    plot_line(
        ax,
        gated,
        true=False,
        color=GREEN,
        linewidth=1.6,
        label="Gated heading prior",
    )

    trajectory_axes(ax)

    ax.set_xlim(axes[0].get_xlim())
    ax.set_ylim(axes[0].get_ylim())

    ax.set_title(
        "(b) Motion compensated",
        fontsize=12,
        pad=12,
    )

    # Panel C: Closed-loop navigation
    ax = axes[2]

    g = goal[
        (goal["spacing_m"] == 25)
        & (goal["motion"] == "noisy")
    ]

    e = episodes[
        (episodes["spacing_m"] == 25)
        & (episodes["motion"] == "noisy")
        & (episodes["mode"] == "gated-heading@0.5008")
        & (episodes["termination"] == "arrived")
    ]

    task_id = sorted(e["task_id"].unique())[0]

    g = g[g["task_id"] == task_id]
    task = tasks[tasks["task_id"] == task_id].iloc[0]

    map_background(ax, task["city"])

    modes = [
        ("closed-loop", RED, "Uncompensated"),
        ("dead-reckoning", ORANGE, "Dead reckoning"),
        ("gated-heading@0.5008", GREEN, "Gated localization"),
    ]

    for mode, color, label in modes:

        subset = g[g["mode"] == mode]

        plot_line(
            ax,
            subset,
            true=True,
            color=color,
            linewidth=1.9,
            label=label,
            arrows=True,
        )

        if len(subset):

            last = subset.sort_values("step").iloc[-1]

            ax.scatter(
                last["gt_x_m"],
                last["gt_y_m"],
                color=color,
                marker="s",
                edgecolor="white",
                linewidth=0.6,
                s=35,
                zorder=7,
            )

    start = (
        task["start_x_m"],
        task["start_y_m"],
    )

    destination = (
        task["goal_x_m"],
        task["goal_y_m"],
    )

    ax.scatter(
        *start,
        color=BLACK,
        marker="o",
        s=40,
        zorder=8,
    )

    ax.scatter(
        *destination,
        color=BLACK,
        marker="*",
        s=90,
        zorder=8,
    )

    ax.add_patch(
        Circle(
            destination,
            radius=20,
            edgecolor=BLACK,
            fill=False,
            linestyle=":",
            linewidth=1.2,
        )
    )

    selected = g[
        g["mode"].isin([m[0] for m in modes])
    ]

    x = np.r_[
        selected["gt_x_m"],
        start[0],
        destination[0],
    ]

    y = np.r_[
        selected["gt_y_m"],
        start[1],
        destination[1],
    ]

    ax.set_xlim(x.min() - 45, x.max() + 45)
    ax.set_ylim(y.min() - 45, y.max() + 45)

    trajectory_axes(ax)

    ax.set_title(
        "(c) Closed-loop navigation",
        fontsize=12,
        pad=12,
    )


    # Shared formatting.
    # Expand coordinate limits rather than distort geographic scale.
    # This keeps all three physical plotting areas equally sized.

    target_ratio = 1.65

    for ax in axes:

        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()

        dx = xmax - xmin
        dy = ymax - ymin

        cx = (xmin + xmax) / 2
        cy = (ymin + ymax) / 2

        if dx / dy > target_ratio:
            dy = dx / target_ratio
        else:
            dx = dy * target_ratio

        ax.set_xlim(cx - dx / 2, cx + dx / 2)
        ax.set_ylim(cy - dy / 2, cy + dy / 2)

        ax.set_aspect("equal", adjustable="box")
        ax.set_box_aspect(1 / target_ratio)
        ax.set_anchor("N")

        ax.tick_params(labelsize=10)

        ax.xaxis.label.set_size(11)
        ax.yaxis.label.set_size(11)

        ax.grid(alpha=0.12)

    fig.subplots_adjust(
        left=0.065,
        right=0.985,
        top=0.88,
        bottom=0.33,
        wspace=0.32,
    )

    # Draw first so the final axis positions are known.
    fig.canvas.draw()

    # Legends use figure coordinates, not individual axes
    # coordinates. All legends therefore share the same height.
    for ax in axes:

        handles, labels = ax.get_legend_handles_labels()
        bounds = ax.get_position()

        center_x = (bounds.x0 + bounds.x1) / 2

        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(center_x, 0.18),
            bbox_transform=fig.transFigure,
            frameon=False,
            fontsize=10,
            ncol=1,
            handlelength=2.5,
            labelspacing=0.55,
        )

    print(f"Sequential route: {route}")
    print(f"Closed-loop task: {task_id}")

    save(fig, "fig_navigation")



# ==========================================================
# RUN
# ==========================================================

if __name__ == "__main__":

    print("Generating report figures...")

    figure_architecture()
    figure_risk_coverage()
    figure_navigation()

    print("Done.")
