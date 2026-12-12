"""Summarize by independent fit and render fixed-history figures."""
import argparse
import csv
import json
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from centre_study import OUTPUT, TOLERANCES


def save_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, n, out):
    if not rows:
        raise ValueError("No qualifying snapshots. Inspect the screen before reporting rates.")
    save_rows(out / "snapshots.csv", rows)
    metrics = [f"hit_{r}" for r in TOLERANCES] + ["rmse", "rel_l2", "matched_distance"]
    results, summary = [], []
    for mark in (0, 1):
        group = []
        for rep in range(1, n+1):
            selected = [r for r in rows if r["replicate"] == rep and r["type"] == mark]
            row = dict(type=mark, replicate=rep, eligible=len(selected),
                       recovered=sum(r["hit_0.2"] for r in selected))
            for key in metrics:
                samples = [r[key] for r in selected if r[key] != ""]
                row[key] = np.mean(samples) if samples else ""
            group.append(row)
        results.extend(group)
        for key in metrics:
            x = [row[key] for row in group if row[key] != ""]
            summary.append(dict(type=mark, metric=key, contributing_fits=len(x),
                                eligible=sum(r["eligible"] for r in group),
                                recovered_at_02=sum(r["recovered"] for r in group),
                                mean=np.mean(x) if x else "", sd=np.std(x, ddof=1) if len(x)>1 else ""))
            if key == "hit_0.2":
                print(summary[-1])
    save_rows(out / "per_fit.csv", results)
    save_rows(out / "summary.csv", summary)


def render(data, maps, curves, out):
    truth = data["truth"]
    s, i, k = data["case"]
    print("Replicate 1, reference sequence, middle event, type:", s, i, k)
    print("Snapshot times:", data["times"])
    mean, sd = maps.mean(0), maps.std(0, ddof=1)
    lower, upper = np.quantile(curves, [.025, .975], axis=0)
    avg = curves.mean(0)
    np.savez_compressed(out / "fixed_summary.npz", **data, spatial_rep1=maps[0], spatial_mean=mean,
                        spatial_sd=sd, temporal_mean=avg, temporal_low=lower, temporal_high=upper)
    fig, axes = plt.subplots(4, 3, figsize=(8, 9.5), constrained_layout=True, sharex=True, sharey=True)
    lo, hi = min(truth.min(), mean.min(), maps[0].min()), max(truth.max(), mean.max(), maps[0].max())
    for row, (values, title) in enumerate(((truth, "True"), (maps[0], "Fit 1"), (mean, "Mean fit"), (sd, "Fit SD"))):
        axes[row, 0].set_ylabel(title)
        for j, field in enumerate(values):
            ax = axes[row, j]
            image = ax.imshow(field.reshape(80, 80), extent=(-1, 1, -1, 1), origin="lower",
                              cmap="viridis" if row < 3 else "magma", interpolation="nearest",
                              vmin=lo if row < 3 else 0, vmax=hi if row < 3 else max(sd.max(), 1e-12))
            if row == 0:
                ax.set_title(f't = {data["times"][j]:.4f}')
            if row < 3:
                ax.plot(*data["recent"][:j].T, "wo", mfc="none", ms=4)
                ax.plot(*data["recent"][j], "w+", ms=9)
            ax.set_xticks([-1, 0, 1])
            ax.set_yticks([-1, 0, 1])
        if row == 2:
            fig.colorbar(image, ax=axes[:3, :], shrink=.8)
        if row == 3:
            fig.colorbar(image, ax=axes[3, :], shrink=.85)
    fig.savefig(out / "spatial.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True, constrained_layout=True)
    for mark, ax in enumerate(axes):
        t = data["ts"]
        ax.fill_between(t, lower[:, mark], upper[:, mark], color="#a8cced", alpha=.75,
                        label="Pointwise 2.5–97.5 percentiles")
        ax.plot(t, avg[:, mark], color="#14588c", lw=1.1, label="Mean fit")
        ax.plot(t, data["reference"][:, mark], color="#262421", lw=.9, label="True")
        ax.set_ylabel(f"Type {mark}")
        ax.margins(x=0)
    axes[0].legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1))
    axes[-1].set_xlabel("Time")
    fig.savefig(out / "temporal.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=50)
    parser.add_argument("--run", default="v1")
    args = parser.parse_args()
    if args.replicates < 2 or not args.run.isidentifier():
        parser.error("Expected at least two fits and a simple run label")
    root = OUTPUT / args.run
    rows, maps, curves = [], [], []
    for rep in range(1, args.replicates+1):
        folder = root / f"rep_{rep:03d}"
        scores = json.loads((folder / "scores.json").read_text())
        if any(r["replicate"] != rep for r in scores):
            raise ValueError(f"Wrong scores in {folder}")
        rows.extend(scores)
        with np.load(folder / "fixed.npz") as data:
            if rep == 1:
                shared = {k: data[k] for k in data.files if k not in ("maps", "curve")}
            for key, value in shared.items():
                np.testing.assert_allclose(data[key], value, rtol=1e-10, atol=1e-12)
            maps.append(data["maps"])
            curves.append(data["curve"])
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp) / "summary"
        out.mkdir()
        summarize(rows, args.replicates, out)
        render(shared, np.stack(maps), np.stack(curves), out)
        out.rename(root / "summary")
    print(root / "summary")


if __name__ == "__main__":
    main()
