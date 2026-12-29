import json
import random
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from .config import Config, GraphConfig, ModelConfig
from .data import load_section
from .graphs import prepare
from .losses import loss
from .model import Branch, combine
from .preprocessing import Preprocessor

GROUPS = {
    "Breast": ["Breast_Cancer"],
    "Brain": ["Glioblastoma"],
    "Tonsil": ["Tonsil", "Tonsil_AddOns"],
}
SECTIONS = sum(GROUPS.values(), [])
SEEDS = [17, 29, 43, 71, 89]
VARIANTS = {
    "full": ("image", "adaptive", True),
    "image_expert_only": ("image", "image", True),
    "fixed_early_gate": ("static", "adaptive", True),
    "fixed_late_gate": ("image", "equal", True),
    "no_adaptive_gating": ("static", "equal", True),
    "no_histology": ("second_rna", "adaptive", False),
    "no_image_fusion": ("second_rna", "adaptive", True),
    "permuted": ("shuffle", "adaptive", True),
}


def fit(train, test, seed, kind, proteins, cfg, device, checkpoint=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = Branch(train[0]["x"].shape[1], proteins, cfg.model, kind).to(device)
    hp = cfg.training
    params = list(model.parameters())
    opt = torch.optim.AdamW(
        [
            dict(
                params=[p for p in params if p.ndim >= 2], weight_decay=hp.weight_decay
            ),
            dict(params=[p for p in params if p.ndim < 2], weight_decay=0.0),
        ],
        lr=hp.learning_rate,
    )
    order = np.random.default_rng(seed)
    for epoch in range(1, hp.epochs + 1):
        model.train()
        for i in order.permutation(len(train)):
            graph = train[i]
            opt.zero_grad(set_to_none=True)
            objective = loss(model(graph), graph, cfg, epoch)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(
                params, hp.grad_clip, error_if_nonfinite=True
            )
            opt.step()
    model.eval()
    if checkpoint is not None:
        torch.save(model.state_dict(), checkpoint)
    with torch.inference_mode():
        return [model.predict(g)["prediction"] for g in test]


def scores(section, pred, labels, weights):
    truth = section["y"]
    if pred.shape != truth.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid predicted matrix")
    for j, name in enumerate(labels):
        a, b = pred[:, j], truth[:, j]
        rho = (
            np.corrcoef(rankdata(a), rankdata(b))[0, 1]
            if np.ptp(a) and np.ptp(b)
            else np.nan
        )
        yield dict(
            section=section["name"],
            protein=name,
            rho=rho,
            rmse=np.mean((a - b) ** 2) ** 0.5,
            mae=np.mean(np.abs(a - b)),
            spots=len(a),
            weight_second=weights[j],
        )


def run_fold(data, out, group, seeds, cfg, device, ablations):
    names = GROUPS[group]
    raw = [
        load_section(data / (name + ".npz")) for name in SECTIONS if name not in names
    ]
    prep = Preprocessor(cfg.preprocess).fit(raw, seed=0)
    folder = out / group
    folder.mkdir()
    prep.save(folder / "preprocessor.npz")
    tr = [prep.transform(s) for s in raw]
    del raw
    te = [prep.transform(load_section(data / (n + ".npz"))) for n in names]
    train = [prepare(v, cfg, device, True) for v in tr]
    test = [prepare(v, cfg, device, False) for v in te]
    rows = []
    for seed in seeds:
        print(group, seed, flush=True)
        root = folder / str(seed)
        root.mkdir()

        def branch(kind, offset=0, save=False):
            path = root / (kind + ".pt") if save else None
            return fit(
                train, test, seed + offset, kind, len(prep.proteins), cfg, device, path
            )

        rna = branch("rna", save=True)
        predictions = {"image": branch("image", save=True)}
        if ablations:
            predictions["static"] = branch("static")
            predictions["second_rna"] = branch("rna", 1000)
            rng = np.random.default_rng(seed)
            shuffled_train = [prepare(v, cfg, device, True, rng) for v in tr]
            shuffled_test = [prepare(v, cfg, device, False, rng) for v in te]
            predictions["shuffle"] = fit(
                shuffled_train,
                shuffled_test,
                seed,
                "image",
                len(prep.proteins),
                cfg,
                device,
            )
            del shuffled_train
        for method, (kind, gate, diffuse) in VARIANTS.items():
            if not ablations and method != "full":
                continue
            for i, v in enumerate(te):
                graph = (shuffled_test if kind == "shuffle" else test)[i]
                value, w = combine(
                    rna[i],
                    predictions[kind][i],
                    graph,
                    gate,
                    diffuse,
                    kind != "second_rna",
                )
                pred = value.cpu().numpy()
                if method == "full":
                    np.savez_compressed(
                        root / (v["name"] + ".npz"),
                        pred=pred,
                        truth=v["y"],
                        proteins=prep.proteins,
                        barcodes=v["spot_ids"],
                    )
                rows.extend(
                    dict(item, method=method, group=group, seed=seed)
                    for item in scores(v, pred, prep.proteins, w.cpu().tolist())
                )
        del graph
        if ablations:
            del shuffled_test
    return rows


def summarize(table, out):
    keys = ["method", "seed", "group", "section"]
    sections = (
        table.groupby(keys)
        .agg(
            rho=("rho", "median"),
            rmse=("rmse", lambda x: np.sqrt(np.mean(x**2))),
            mae=("mae", "mean"),
            valid_proteins=("rho", "count"),
        )
        .reset_index()
    )
    sections.to_csv(out / "sections.csv", index=False)
    if sections.valid_proteins.min() < table.protein.nunique():
        raise ValueError(
            "Undefined correlation or incomplete panel. Inspect sections.csv before averaging."
        )
    runs = (
        sections.groupby(keys[:3])[["rho", "rmse", "mae"]]
        .mean()
        .groupby(level=[0, 1])
        .mean()
    )
    runs.to_csv(out / "runs.csv")
    summary = runs.groupby(level=0).mean()
    summary["sd"] = runs.rho.groupby(level=0).std()
    wide = runs.rho.unstack(0)
    delta = wide.rsub(wide.full, axis=0)
    summary["full_minus_variant"] = delta.mean()
    summary["full_wins"] = (delta > 0).sum()
    summary.loc["full", ["full_minus_variant", "full_wins"]] = np.nan
    summary.to_csv(out / "summary.csv")
    print(summary.to_string())


def train_model(data, out, groups, seeds, device, ablations=False, cfg=None):
    cfg = cfg or Config()
    if not all(0 <= s <= 2**32 - 1001 for s in seeds):
        raise ValueError("Seed outside the supported range")
    if (
        cfg.training.epochs < 1
        or len(set(groups)) != len(groups)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Use positive epochs and unique groups and seeds")
    out.mkdir(parents=True, exist_ok=False)
    settings = dict(config=asdict(cfg), groups=groups, seeds=seeds, ablations=ablations)
    (out / "run.json").write_text(json.dumps(settings, indent=2), encoding="utf8")
    rows = []
    for group in groups:
        rows.extend(run_fold(data, out, group, seeds, cfg, device, ablations))
        pd.DataFrame(rows).to_csv(out / "proteins.csv", index=False)
    summarize(pd.DataFrame(rows), out)


@torch.inference_mode()
def predict(root, group, seed, path, device):
    spec = json.loads((root / "run.json").read_text(encoding="utf8"))["config"]
    cfg = Config(model=ModelConfig(**spec["model"]), graph=GraphConfig(**spec["graph"]))
    folder = root / group
    prep = Preprocessor.load(folder / "preprocessor.npz")
    raw = load_section(path, paired=False)
    v = prep.transform(raw, include_protein=False)
    g = prepare(v, cfg, device, False)

    def forward(kind):
        model = Branch(len(prep.genes), len(prep.proteins), cfg.model, kind)
        state = torch.load(
            folder / str(seed) / (kind + ".pt"), map_location="cpu", weights_only=True
        )
        model.load_state_dict(state)
        return model.to(device).eval().predict(g)["prediction"]

    pred, _ = combine(forward("rna"), forward("image"), g)
    return dict(barcodes=v["spot_ids"], proteins=prep.proteins, pred=pred.cpu().numpy())
