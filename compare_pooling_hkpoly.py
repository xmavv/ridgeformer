"""
Run BASE (mean) vs A (attention) vs B (Gabor) on the SAME HKPoly test subset.

Example:
  python compare_pooling_hkpoly.py --n 0 --subset-seed 42 ^
    --base-checkpoint ridgeformer_checkpoints/phase2_ft_hkpoly.pt ^
    --attn-checkpoint ridgeformer_checkpoints/exp_attn_pooling_ep10.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from datasets.hkpoly_test import hktest
from hkpoly_evaluation_phase2 import print_metrics, run_eval, subset_dataset


ROWS = [
    ("ROCAUC ↑", "rocauc", False),
    ("EER ↓", "eer", True),
    ("TAR@1e-2 ↑", "tar_far_1e-2", False),
    ("TAR@1e-3 ↑", "tar_far_1e-3", False),
    ("TAR@1e-4 ↑", "tar_far_1e-4", False),
    ("R@1 ↑", "r1", False),
    ("R@10 ↑", "r10", False),
    ("R@50 ↑", "r50", False),
    ("R@100 ↑", "r100", False),
]


def _fmt(x):
    if x is None or (isinstance(x, float) and (x != x)):
        return "n/a"
    return f"{x:.4f}"


def _best_name(values, lower_is_better):
    items = [(k, v) for k, v in values.items() if v is not None]
    if not items:
        return "?"
    best = min(v for _, v in items) if lower_is_better else max(v for _, v in items)
    winners = [k for k, v in items if abs(v - best) < 1e-6]
    return "remis" if len(winners) > 1 else winners[0]


def compare_many(results: dict) -> str:
    names = list(results.keys())
    lines = ["", "=" * 88, "PORÓWNANIE  " + "  vs  ".join(names)]
    ref = next(iter(results.values()))
    lines.append(
        f"N_eval={ref['n_eval']} / full={ref['full_n']}  "
        f"seed={ref['subset_seed']}  (ten sam subset)"
    )
    for name, metrics in results.items():
        lines.append(f"{name:<6} ckpt: {metrics['checkpoint']}  pooling={metrics['pooling']}")
    lines.append("-" * 88)
    header = f"{'metryka':<14}" + "".join(f"{n:>12}" for n in names) + f"{'wygrywa':>10}"
    lines.append(header)
    lines.append("-" * 88)

    for label, key, lower_better in ROWS:
        vals = {n: results[n].get(key) for n in names}
        if all(v is None for v in vals.values()):
            continue
        win = _best_name(vals, lower_better)
        row = f"{label:<14}" + "".join(f"{_fmt(vals[n]):>12}" for n in names) + f"{win:>10}"
        lines.append(row)

    lines.append("-" * 88)
    eer_win = _best_name({n: results[n].get("eer") for n in names}, True)
    tar_win = _best_name({n: results[n].get("tar_far_1e-2") for n in names}, False)
    if eer_win == "remis" and tar_win == "remis":
        verdict = "REMIS — brak wyraźnej różnicy na EER/TAR@1e-2."
    elif eer_win == tar_win:
        verdict = f"{eer_win} lepsze (EER i TAR@1e-2)."
    else:
        verdict = f"Mieszane: EER→{eer_win}, TAR@1e-2→{tar_win}."
    lines.append(f"Werdykt: {verdict}")
    lines.append("=" * 88)
    return "\n".join(lines)


def parse_args():
    p = argparse.ArgumentParser(description="Compare BASE / A / B pooling on HKPoly")
    p.add_argument("--n", "--max-samples", dest="n", type=int, default=96)
    p.add_argument("--subset-seed", type=int, default=42)
    p.add_argument(
        "--base-checkpoint",
        type=str,
        default="ridgeformer_checkpoints/phase2_ft_hkpoly.pt",
    )
    p.add_argument(
        "--attn-checkpoint",
        type=str,
        default="ridgeformer_checkpoints/exp_attn_pooling_best.pt",
    )
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--shard-size", type=int, default=4)
    p.add_argument("--skip-attn", action="store_true", help="Compare only BASE vs B")
    p.add_argument("--skip-gabor", action="store_true", help="Compare only BASE vs A")
    p.add_argument("--out-json", type=str, default="docs/compare_pooling_last.json")
    return p.parse_args()


def resolve_attn_ckpt(path: str) -> str:
    p = Path(path)
    if p.is_file():
        return str(p)
    alt = Path("ridgeformer_checkpoints/exp_attn_pooling_ep10.pt")
    if alt.is_file():
        print(f"[warn] {path} not found — using {alt}")
        return str(alt)
    cands = sorted(Path("ridgeformer_checkpoints").glob("exp_attn_pooling_ep*.pt"))
    if cands:
        print(f"[warn] {path} not found — using {cands[-1]}")
        return str(cands[-1])
    raise FileNotFoundError(f"No attention checkpoint found ({path})")


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    full = hktest(split="test")
    full_n = len(full)
    print(f"Full test size: {full_n}")
    if full_n == 0:
        raise RuntimeError("Empty hkpolyu_test.json")
    if args.n == 0:
        print(f"--n 0 → using full test N={full_n}")
    elif args.n > full_n:
        print(f"[warn] --n {args.n} > full {full_n}; using full set")
        args.n = 0

    data, _ = subset_dataset(full, args.n, args.subset_seed)
    print(f"Comparing on N_eval={len(data)} / full={full_n} (seed={args.subset_seed})")

    common = dict(
        max_samples=args.n,
        subset_seed=args.subset_seed,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
        device=device,
        data=data,
        full_n=full_n,
    )

    results = {}
    print("\n>>> BASE (pooling=mean)")
    results["BASE"] = run_eval(
        checkpoint=args.base_checkpoint, pooling="mean", **common
    )
    print_metrics(results["BASE"])

    if not args.skip_attn:
        attn_ckpt = resolve_attn_ckpt(args.attn_checkpoint)
        print("\n>>> A (pooling=attention)")
        results["A"] = run_eval(checkpoint=attn_ckpt, pooling="attention", **common)
        print_metrics(results["A"])

    if not args.skip_gabor:
        print("\n>>> B (pooling=gabor)")
        results["B"] = run_eval(
            checkpoint=args.base_checkpoint, pooling="gabor", **common
        )
        print_metrics(results["B"])

    report = compare_many(results)
    print(report)

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {k.lower(): v for k, v in results.items()}
    payload["verdict_text"] = report
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
