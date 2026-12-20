"""Cross-check full edge sets against the team's SVD-based implementation."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from evaluate import check_case
from pc import gram, rotate, skeleton
from study import fresh_plan


def check(job):
    import skeleton as reference
    case, folder = job
    t = case["task"]
    with np.load(folder / f"{t:04d}.npz", allow_pickle=False) as ff:
        a = {name: ff[name] for name in ff.files}
    check_case(case, a, True)
    count = 0
    for n in (300, 1200):
        x, h = a["X"][:n], a["H"][:n]
        params = [20261219, 1, t, n]
        ext = h + np.random.default_rng(params + [0]).normal(size=h.shape)
        bank = np.column_stack([*a["iVAE"][:, :n], ext])
        z = bank[:, :3]
        zr = rotate(h, bank, np.random.default_rng(params + [1]))[0][:, :3]
        augmented = np.c_[x, z]
        for data, block in ((x, None), (x, h), (x, z), (x, zr), (augmented, None)):
            controls = np.empty((n, 0)) if block is None else block
            test = reference.ci_test(data, controls, "fisher")
            expected = reference.pc(test, data.shape[1])[0]
            actual = skeleton(gram(data, block), n, controls.shape[1])
            if expected != actual:
                raise ArithmeticError((case, n, count, actual ^ expected))
            count += 1
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        count = sum(pool.map(check, [(case, args.cache) for case in fresh_plan()]))
    if count != 480:
        raise ValueError(f"{count} comparisons")
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "crosscheck.json").write_text(json.dumps(
        dict(skeletons=count, different=0, worlds=48, member=0, rotation=1,
             methods=["X", "H", "iVAE", "iVAE_rot", "nodes_full"]), indent=2) + "\n", encoding="utf-8")
    print(f"{count} skeletons identical to the team's reference.")
