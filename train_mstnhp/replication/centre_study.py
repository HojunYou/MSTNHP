"""Instantaneous two-centre recovery on held-out Biv1 histories, plus fixed-history bands."""
import argparse
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import label, maximum_filter

TRAIN = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TRAIN), str(TRAIN.parent)]
from evaluation.intensity_metrics import BIV1_PARAMETERS as P, biv1_reference, spatial_grid

GRID, _ = spatial_grid(80)
COARSE, _ = spatial_grid(40)
OUTPUT = TRAIN / "evaluation_results/biv1_centres_v2"
TOLERANCES = (0.1, 0.2, 0.3)


def test_data(rep):
    folder = TRAIN / "data/biv1_replicates" / f"rep_{rep:03d}"
    info = json.loads((folder / "generation.json").read_text())
    if info["setting"] != "bivariate_1" or info["seed"] != 10000 + rep:
        raise ValueError(f"Wrong simulation metadata for replicate {rep}")
    with (folder / "test.pkl").open("rb") as stream:
        sequences = pickle.load(stream)["test"]
    if len(sequences) != info["splits"][2]:
        raise ValueError("Incomplete test split")
    return sequences


def arrays(seq):
    t = np.array([r["time_since_start"] for r in seq], dtype=float)
    xy = np.array([r["location_from_origin"] for r in seq], dtype=float)
    marks = np.array([r["type_event"] for r in seq], dtype=int)
    if not (0 <= t[0] < t[-1] < P["horizon"] and np.all(np.diff(t) > 0)):
        raise ValueError("Expected strictly increasing Biv1 times")
    return t, xy, marks


def after(t, i):
    end = t[i+1] if i+1 < len(t) else P["horizon"]
    return t[i] + min(0.01, (end - t[i]) / 2)


def peaks(values, grid, baseline):
    """Identify distinct interior peaks above baseline, separated by a saddle."""
    n = int(np.sqrt(len(grid)))
    field = values.reshape(n, n)
    mask = (field == maximum_filter(field, size=3)) & (field >= baseline + 0.01)
    mask[[0, -1], :] = False
    mask[:, [0, -1]] = False
    candidates = np.flatnonzero(mask)
    kept = []
    for j in candidates[np.argsort(-values[candidates], kind="stable")]:
        if kept:
            if np.any(np.linalg.norm(grid[kept] - grid[j], axis=1) < 0.5):
                continue
            level = baseline + 0.90 * (values[j] - baseline)
            regions, _ = label(field >= level, structure=np.ones((3, 3)))
            if regions.flat[j] in regions.ravel()[kept]:
                continue
        kept.append(j)
    return grid[kept]


def match(truth, fitted):
    """Minimize the worst distance across distinct assignments to the two true peaks."""
    if len(fitted) < 2:
        return np.inf, np.nan
    d = np.linalg.norm(truth[:2, None] - fitted[None, :], axis=2)
    return min((max(a, b), (a+b)/2) for i, a in enumerate(d[0])
               for j, b in enumerate(d[1]) if i != j)


def screen(seq):
    """The exponential kernel permits an exact recurrence for the coarse screening grid."""
    t, xy, marks = arrays(seq)
    excess = np.zeros((len(COARSE), 2))
    alpha = np.asarray(P["alpha"])
    for i, mark in enumerate(marks):
        if i:
            excess *= np.exp(-P["beta"] * (t[i] - t[i-1]))
        sq = np.sum((COARSE - xy[i])**2, axis=1)
        kernel = np.exp(-sq / (2*P["sigma2"])) / (2*np.pi*P["sigma2"])
        excess += P["beta"] * kernel[:, None] * alpha[:, mark]
        if i == 0 or i == len(t)-1:
            continue
        time = after(t, i)
        coarse = P["baseline"] + excess * np.exp(-P["beta"] * (time - t[i]))
        fine = None
        for k, base in enumerate(P["baseline"]):
            pair = peaks(coarse[:, k], COARSE, base)
            if len(pair) < 2:
                continue
            if fine is None:
                fine = biv1_reference(time, GRID, t, xy, marks)
            target = peaks(fine[:, k], GRID, base)
            if len(target) >= 2 and match(target, pair[:2])[0] <= 0.1:
                yield i, k, time, target, fine[:, k]


def example(sequences):
    """Prefer a short three-event window with two nearby events. Use truth only."""
    best = None
    for s, seq in enumerate(sequences):
        t, xy, _ = arrays(seq)
        for i, k, time, target, field in screen(seq):
            a, b, c = xy[i-1:i+2]
            nearest = min(np.linalg.norm(a-b), np.linalg.norm(b-c), np.linalg.norm(a-c))
            key = (nearest > 0.30, t[i+1]-t[i-1], s, i, k)
            if best is None or key < best:
                best = key
    if best is None:
        raise ValueError("No qualifying two-centre example on the reference replicate")
    return best[2:]


def load_fit(rep):
    import torch
    import yaml
    from evaluation.model_intensity import load_model
    torch.set_num_threads(1)
    folder = TRAIN / "checkpoints/biv1_replicates" / f"rep_{rep:03d}"
    info = json.loads((folder / "completed.json").read_text())
    if info["simulation_seed"] != 10000 + rep:
        raise ValueError("Fit seed mismatch")
    cfg = yaml.safe_load((folder / "train.yaml").read_text())
    exp = cfg["STNHP_train"]
    specs = cfg["data"][exp["base_config"]["dataset_id"]]["data_specs"]
    model, dims = load_model(folder / info["best_checkpoint"], exp["model_config"], specs)
    print(rep, info["best_checkpoint"], dims)
    return model


def predictor(model, seq):
    import torch
    from evaluation.model_intensity import distances_to_history, event_states, fitted_intensity
    t, xy, marks = arrays(seq)
    states = event_states(model, t, xy, marks)
    history = torch.from_numpy(xy)

    def evaluate(i, time, grid):
        ds = distances_to_history(torch.from_numpy(grid), history[:i+1], model.n_comps)
        values = fitted_intensity(model, states[i], time - t[i], ds)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite fitted intensity")
        return values
    return evaluate


def score(model, sequences, rep):
    for s, seq in enumerate(sequences):
        evaluate = None
        for i, k, time, target, field in screen(seq):
            if evaluate is None:
                evaluate = predictor(model, seq)
            values = evaluate(i, time, GRID)[:, k]
            fitted = peaks(values, GRID, P["baseline"][k])
            worst, mean = match(target, fitted)
            row = dict(replicate=rep, sequence=s, event=i, type=k, time=time,
                       true_peaks=len(target), fitted_peaks=len(fitted),
                       x1=target[0, 0], y1=target[0, 1], x2=target[1, 0], y2=target[1, 1],
                       rmse=np.sqrt(np.mean((field-values)**2)),
                       rel_l2=np.linalg.norm(field-values)/np.linalg.norm(field),
                       matched_distance=mean if worst <= 0.2 else "")
            for radius in TOLERANCES:
                row[f"hit_{radius}"] = int(worst <= radius)
            yield row


def fixed_history(model, seq, case):
    """Evaluate every fit on the identical held-out history from replicate 1."""
    s, i, k = case
    t, xy, marks = arrays(seq)
    evaluate = predictor(model, seq)
    indices = list(range(i-1, i+2))
    times = [after(t, j) for j in indices]
    maps = [evaluate(j, time, GRID)[:, k] for j, time in zip(indices, times)]
    truth = [biv1_reference(time, GRID, t, xy, marks)[:, k] for time in times]
    # Both sides of each jump are plotted using the respective event histories.
    curve, reference, ts = [], [], []
    for j, start in enumerate(t):
        end = t[j+1] if j+1 < len(t) else P["horizon"]
        # The true excess above background decays exponentially on this interval.
        initial = biv1_reference(np.nextafter(start, end), COARSE, t, xy, marks).mean(0)
        for time in np.linspace(start, end, max(3, int(np.ceil((end-start)/0.2))+1)):
            ts.append(time)
            curve.append(4 * evaluate(j, time, COARSE).mean(0))
            reference.append(4 * (P["baseline"] + (initial-P["baseline"])*np.exp(-P["beta"]*(time-start))))
    return dict(case=case, times=times, maps=maps, truth=truth, ts=ts, curve=curve,
                reference=reference, recent=xy[i-1:i+2], event_times=t[i-1:i+2])


def run(rep, out):
    sequences = test_data(rep)
    common = sequences if rep == 1 else test_data(1)
    case = example(common)
    print("Reference sequence, event, type (zero-based):", case)
    model = load_fit(rep)
    rows = list(score(model, sequences, rep))
    fixed = fixed_history(model, common[case[0]], case)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp) / f"rep_{rep:03d}"
        stage.mkdir()
        with (stage / "scores.json").open("w") as f:
            json.dump(rows, f, allow_nan=False)
        np.savez_compressed(stage / "fixed.npz", **fixed)
        stage.rename(out / stage.name)
    print("Qualifying type-specific snapshots:", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicate", type=int, required=True)
    parser.add_argument("--run", default="v1")
    args = parser.parse_args()
    if args.replicate < 1 or not args.run.isidentifier():
        parser.error("Use a positive replicate and a simple run label such as v1.")
    run(args.replicate, OUTPUT / args.run)
