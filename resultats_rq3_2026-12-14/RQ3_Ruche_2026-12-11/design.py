"""Paired synthetic worlds and frozen representations for Microbio RQ3."""

import os
import tempfile
import time
from pathlib import Path

import numpy as np


DESIGN = {
    "smoke": (("er",), (10,), 1, 1, 1),
    "pilot": (("er", "layered"), (10, 30), 5, 1, 1),
    "main": (("er", "layered"), (10, 30), 20, 3, 3),
    "confirm": (("hub", "modular"), (10, 30), 30, 3, 3),
}
BASE_SEED = 20261211
FAMILY_CODES = {"er": 1, "layered": 2, "hub": 3, "modular": 4}


def tasks(stage, part):
    families, dimensions, worlds, draws, fits = DESIGN[stage]
    plan = [
        dict(stage=stage, family=family, d=d, world=world, draw=draw, fits=fits)
        for family in families for d in dimensions
        for world in range(worlds) for draw in range(draws)
    ]
    if stage == "pilot":
        plan = [case for case in plan if case["world"] % len(families) == families.index(case["family"])
                and case["world"] % 4 // 2 == dimensions.index(case["d"])]
    if stage == "main":
        plan = [dict(case, world=case["world"] + 100) for case in plan]
    plan = [dict(case, task=index) for index, case in enumerate(plan)]
    if part == "kci":
        plan = [case for case in plan if case["d"] == 10 and case["draw"] == 0]
    return plan


def graph(case):
    d = case["d"]
    family = case["family"]
    rng = np.random.default_rng([BASE_SEED, FAMILY_CODES[family], d, case["world"]])
    i, j = np.triu_indices(d, 1)
    if family == "er":
        weights = np.ones(len(i))
    elif family == "layered":
        layer = np.arange(d) * 4 // d
        weights = np.choose(np.clip(layer[j] - layer[i], 0, 2), [0, 4, 1])
    elif family == "hub":
        hubs = rng.choice(d, size=2, replace=False)
        weights = np.where(np.isin(i, hubs) | np.isin(j, hubs), 12, 1)
    else:
        module = rng.permutation(np.arange(d) % 3)
        weights = np.where(module[i] == module[j], 10, 1)
    chosen = rng.choice(len(i), size=d, replace=False, p=weights / weights.sum())
    coefficients = np.zeros((d, d))
    coefficients[i[chosen], j[chosen]] = rng.uniform(.25, .65, d) * rng.choice([-1, 1], d)
    loadings = np.zeros((3, d))
    for row in loadings:
        children = rng.choice(d, 4, replace=False)
        row[children] = rng.uniform(.45, .85, 4) * rng.choice([-1, 1], 4)
    return coefficients, loadings


def sample(case, train_n=2000, cal_n=500, test_n=1200):
    coefficients, loadings = graph(case)
    d = case["d"]
    rng = np.random.default_rng([BASE_SEED, FAMILY_CODES[case["family"]], d,
                                 case["world"], case["draw"], 119])
    env = np.concatenate((np.resize(np.arange(4), train_n), np.zeros(cal_n + test_n, int)))
    scale = np.vstack((np.ones(3), 1 + np.eye(3)))
    h = rng.normal(size=(len(env), 3)) * scale[env]
    x = h @ loadings + rng.normal(size=(len(env), d))
    for j in range(d):
        x[:, j] += x[:, :j] @ coefficients[:j, j]
    # Shuffle training rows while leaving calibration and evaluation contiguous.
    order = np.concatenate((rng.permutation(train_n), np.arange(train_n, len(env))))
    return x[order], h[order], np.eye(4)[env[order]], coefficients, loadings


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def fit(case, cache):
    if cache.is_file():
        return
    import torch
    from chris_src.models import IVAEConfig
    from chris_src.training import TrainConfig, encode_latents, train_ivae

    start = time.perf_counter()
    torch.set_num_threads(1)
    smoke = case["stage"] == "smoke"
    train_n, cal_n, test_n = (160, 60, 80) if smoke else (2000, 500, 1200)
    x, h, u, coefficients, loadings = sample(case, train_n, cal_n, test_n)
    train, cal, test = np.split(x, [train_n, train_n + cal_n])
    u_train, u_cal, u_test = np.split(u, [train_n, train_n + cal_n])
    pca_train = train[:train_n - round(.15 * train_n)]
    location, scale = pca_train.mean(0), pca_train.std(0)
    _, _, axes = np.linalg.svd((pca_train - location) / scale, full_matrices=False)
    arrays = dict(X=(test - location) / scale, H=h[-test_n:], H_cal=h[train_n:train_n + cal_n],
                  B=coefficients, L=loadings, PCA=(((test - location) / scale) @ axes[:3].T)[None],
                  PCA_cal=(((cal - location) / scale) @ axes[:3].T)[None])
    for family in ("VAE", "iVAE"):
        if family == "VAE":
            u_fit, u_ref, u_eval = (part[:, :0] for part in (u_train, u_cal, u_test))
        else:
            u_fit, u_ref, u_eval = u_train, u_cal, u_test
        estimates, calibration, epochs, train_rows, valid_rows, seeds = [], [], [], [], [], []
        for replicate in range(case["fits"]):
            seed = int(np.random.SeedSequence(
                [BASE_SEED, FAMILY_CODES[case["family"]], case["d"], case["world"],
                 case["draw"], replicate, 42]).generate_state(1)[0])
            optimizer = TrainConfig(
                epochs=2 if smoke else 60, batch_size=128, lr=2e-3, beta=1.,
                kl_warmup_epochs=8, val_fraction=.15, early_stopping_patience=12,
                lr_patience=5, seed=seed, device="cpu", log_every=0,
            )
            config = IVAEConfig(latent_dim=3, hidden_dim=32, n_layers=2,
                                prior_mean="learn", decoder_var="learn")
            # Match the split in train_ivae so normalization sees only optimizer rows.
            order = np.random.default_rng(seed).permutation(train_n)
            fit_rows = order[round(optimizer.val_fraction * train_n):]
            location, scale = train[fit_rows].mean(0), train[fit_rows].std(0)
            model = train_ivae((train - location) / scale, u_fit, config, optimizer)
            np.testing.assert_array_equal(fit_rows, model.train_idx)
            calibration.append(encode_latents(model.model, (cal - location) / scale, u_ref))
            estimates.append(encode_latents(model.model, (test - location) / scale, u_eval))
            epochs.append(model.best_epoch)
            train_rows.append(model.train_idx)
            valid_rows.append(model.val_idx)
            seeds.append(seed)
        arrays.update({family: estimates, f"{family}_cal": calibration, f"{family}_epoch": epochs,
                       f"{family}_train": train_rows, f"{family}_val": valid_rows,
                       f"{family}_seed": seeds})
    save_npz(cache, **arrays, fit_seconds=time.perf_counter() - start)
