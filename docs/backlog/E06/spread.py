"""E06, designed after reading the tables: why are the corrected tests off, and does it fade with c?

The corrected test divides by the residual variance of the *corrected* covariance (1 here, noise of the pair), while its
sampling noise is roughly that of the uncorrected one. With unit loadings and noise, the uncorrected residual variance is
2 - (c+1)/c = 1 - 1/c with full input and 2 - (c-2)/(c-1) = c/(c-1) with the pair withheld. Rough guess of the standard deviation of
the statistic: that ratio. An approximation, not a proof: it is compared here with the measured value.

    PYTHONPATH=src python docs/backlog/E06/spread.py"""
from pathlib import Path

import pandas as pd
from scipy.stats import norm

OUT = Path(__file__).parent
t = pd.concat([pd.read_csv(OUT / "signed_bias.csv"), pd.read_csv(OUT / "signed_bias_22dec_c10.csv")])
t = t[(t.cell == "pure_child") & (((t.arm == "variance") & t.proxy.str.endswith("full")) | (t.arm == "calibrated"))].copy()
t["sd_guess"] = [1 - 1 / c if a == "variance" else c / (c - 1) for c, a in zip(t.c, t.arm)]
t["reject_guess"] = 2 * norm.sf(2.5758 / t.sd_guess)
t = t[["proxy", "arm", "c", "n", "worlds", "z_sd", "sd_guess", "reject", "reject_lo", "reject_hi", "reject_guess"]].sort_values(["arm", "proxy", "c", "n"])
t.to_csv(OUT / "spread.csv", index=False, float_format="%.5g")
print(t.round(4).to_string(index=False))
