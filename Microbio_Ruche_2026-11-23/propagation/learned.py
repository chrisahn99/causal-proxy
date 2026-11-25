"""Bridge from controlled error to errors of an actually fitted iVAE."""

import numpy as np
from chris_src.synthetic.scm import SCMConfig, generate
from records import recovery


def split_indices(env, seed):
    rng = np.random.default_rng([20261123, seed, 77])
    in_env = rng.permutation(np.flatnonzero(env == 0))
    if len(in_env) < 561:
        raise ValueError("Environnement e00 trop petit pour le protocole fixé.")
    test, calibration = in_env[:400], in_env[400:560]
    rest = np.setdiff1d(np.arange(len(env)), in_env[:560])
    fit = rng.choice(rest, 1800, replace=False)
    return fit, calibration, test


def one_hot(table, column, fit):
    if column == "none":
        return np.empty((len(table), 0), dtype=np.float32), []
    values = table[column].to_numpy()
    levels = sorted(set(values[fit].tolist()))
    if set(values) - set(levels):
        raise ValueError("Modalité absente de l'entraînement.")
    return np.asarray(values[:, None] == levels, dtype=np.float32), levels


def graph_pair(records, rid, x, labels, estimate, latent_names, **kwargs):
    data = np.column_stack((x, estimate))
    for alpha in (.01, .05):
        records.graph(rid, data, labels + latent_names, alpha, "raw", len(labels), **kwargs)


def run_learned(records, seed, auxiliary):
    import torch
    from chris_src.models import IVAEConfig
    from chris_src.training import TrainConfig, encode_latents, train_ivae
    torch.set_num_threads(1)
    conf = SCMConfig(n_samples=6000, n_observed=6, n_hidden=2, hidden_children=3,
                     masking="confounder", expected_degree=1.5, mechanism="linear",
                     noise="gaussian", n_envs=8, env_strength="medium", env_target="hidden")
    sim = generate(conf, seed)
    x = sim.df[sim.observed_names].to_numpy(dtype=np.float64)
    h = sim.H
    fit, cal, test = split_indices(sim.env, seed)
    u, levels = one_hot(sim.df, auxiliary, fit)
    labels = list(sim.observed_names)
    world = f"chris_s{seed}"
    hidden = np.asarray(sim.hidden_idx, dtype=int)
    observed = np.setdiff1d(np.arange(len(sim.A)), hidden)
    full_order = np.concatenate((observed, hidden))
    named_dag = sim.A[np.ix_(full_order, full_order)]
    if not np.array_equal(named_dag[:len(labels), :len(labels)], sim.dag_observed):
        raise ValueError("L'ordre des nœuds ne correspond pas à la cible observée du SCM.")
    # H is observed for scoring and controls only. Within a fixed environment
    # its roots have independent Gaussian noises in this simulation.
    records.world(world, seed=seed, generator="chris_scm", config=conf.to_dict(),
                  scm_parameters=sim.params, names=labels, full_names=labels + sim.hidden_names,
                  full_dag=named_dag, full_order_generator=full_order,
                  observed_idx_generator=observed, hidden_idx_generator=hidden,
                  projected_directed_X=sim.D, projected_bidirected_X=sim.B, mag_skeleton_X=sim.mag,
                  target_dag=sim.dag_observed,
                  target_skeleton=((sim.dag_observed + sim.dag_observed.T) != 0).astype(int),
                  reference="direct_observed_skeleton", env_for_pc="e00",
                  n_fit=len(fit), n_calibration=len(cal), n_pc=len(test))
    arrays = dict(fit_rows=fit, calibration_rows=cal, test_rows=test,
                  X_test=x[test], H_test=h[test], H_calibration=h[cal],
                  U_fit=u[fit], U_test=u[test], U_calibration=u[cal])
    if auxiliary == "env":
        for key, latent, latent_names in [
            ("observed_only", np.empty((len(test), 0)), []),
            ("true_H", h[test], list(sim.hidden_names)),
        ]:
            rid = f"{world}__{key}"
            records.representation(rid, world, kind=key, n=len(test))
            graph_pair(records, rid, x[test], labels, latent, latent_names)
    rng = np.random.default_rng([20261123, seed, 99])
    eta = rng.standard_normal(h[test].shape)
    for k in (1, 2, 4):
        optimizer = TrainConfig(epochs=45, batch_size=128, lr=2e-3, beta=1.,
                                kl_warmup_epochs=8, val_fraction=.1, early_stopping_patience=10,
                                lr_patience=5, seed=18000 + seed, device="cpu", log_every=0)
        model = IVAEConfig(latent_dim=k, hidden_dim=32, n_layers=2, prior_mean="learn",
                           decoder_var="learn")
        result = train_ivae(x[fit], u[fit], model, optimizer)
        z_cal, z_test = (encode_latents(result.model, x[index], u[index]) for index in (cal, test))
        matched_cal = recovery(h[cal], z_cal)
        rid = f"{world}__{auxiliary}__k{k}"
        history = result.history
        arrays[f"Z_test_k{k}"] = z_test
        arrays[f"Z_calibration_k{k}"] = z_cal
        arrays[f"optim_train_rows_k{k}"] = fit[result.train_idx]
        arrays[f"optim_valid_rows_k{k}"] = fit[result.val_idx]
        records.representation(rid, world, kind="ivae", auxiliary=auxiliary, levels=levels, k=k,
                               n=len(test), model=model.to_dict(), training=optimizer.to_dict(),
                               best_epoch=result.best_epoch, history=history, recovery_calibration=matched_cal,
                               recovery_test=recovery(h[test], z_test), runtime_s=result.runtime_s)
        graph_pair(records, rid, x[test], labels, z_test, [f"L{i+1}" for i in range(k)],
                   allow_degenerate=True)
        if k == h.shape[1]:
            # Match on a disjoint calibration split. The proxy's *realized*
            # quality on the PC split is recorded independently.
            r = np.empty(k)
            r[matched_cal["true_index"]] = np.clip(matched_cal["matched_abs_corr"], 0., 1.)
            std = h[cal].std(axis=0)
            h_std = (h[test] - h[cal].mean(axis=0)) / std
            proxy = h_std * r + np.sqrt(1. - r*r) * eta
            proxy_id = rid + "__independent_error"
            arrays["proxy_test"] = proxy
            records.representation(proxy_id, world, kind="independent_error", matched_to=rid,
                                   calibration_r=r, n=len(test), recovery_test=recovery(h[test], proxy))
            graph_pair(records, proxy_id, x[test], labels, proxy, list(sim.hidden_names))
    np.savez_compressed(records.folder / "draws.npz", **arrays)
