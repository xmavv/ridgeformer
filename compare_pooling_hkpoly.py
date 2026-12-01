"""
Run BASE (mean) vs A (attention) on the SAME HKPoly test subset and print a comparison.

Example:
  python compare_pooling_hkpoly.py --n 96 --subset-seed 42 ^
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


def _fmt(x):
    if x is None or (isinstance(x, float) and (x != x)):  # NaN
        return "n/a"
    return f"{x:.4f}"


def _winner(metric, base_v, attn_v, lower_is_better):
    if base_v is None or attn_v is None:
        return "?"
    if abs(base_v - attn_v) < 1e-6:
        return "remis"
    if lower_is_better:
        return "BASE" if base_v < attn_v else "A"
    return "A" if attn_v > base_v else "BASE"


def compare(base: dict, attn: dict) -> str:
    rows = [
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
    lines = []
    lines.append("")
    lines.append("=" * 72)
    lines.append("PORÓWNANIE  BASE (mean)  vs  A (attention)")
    lines.append(
        f"N_eval={base['n_eval']} / full={base['full_n']}  "
        f"seed={base['subset_seed']}  (ten sam subset)"
    )
    lines.append(f"BASE ckpt: {base['checkpoint']}")
    lines.append(f"A    ckpt: {attn['checkpoint']}")
    lines.append("-" * 72)
    lines.append(f"{'metryka':<14} {'BASE':>12} {'A':>12} {'Δ(A-BASE)':>12} {'wygrywa':>10}")
    lines.append("-" * 72)

    score_a = 0
    score_base = 0
    for name, key, lower_better in rows:
        if key not in base and key not in attn:
            continue
        b = base.get(key)
        a = attn.get(key)
        if b is None or a is None:
            continue
        delta = a - b
        win = _winner(key, b, a, lower_better)
        if win == "A":
            score_a += 1
        elif win == "BASE":
            score_base += 1
        lines.append(
            f"{name:<14} {_fmt(b):>12} {_fmt(a):>12} {delta:>+12.4f} {win:>10}"
        )

    lines.append("-" * 72)
    # Primary verdict: EER then TAR@1e-2
    eer_win = _winner("eer", base.get("eer"), attn.get("eer"), True)
    tar_win = _winner("tar", base.get("tar_far_1e-2"), attn.get("tar_far_1e-2"), False)
    if eer_win == "remis" and tar_win == "remis":
        verdict = "REMIS — brak istotnej różnicy na tym N (patrz EER/TAR)."
    elif eer_win == "A" or (eer_win == "remis" and tar_win == "A"):
        verdict = "A lepsze (głównie EER/TAR@1e-2)."
    elif eer_win == "BASE" or (eer_win == "remis" and tar_win == "BASE"):
        verdict = "BASE lepsze (głównie EER/TAR@1e-2)."
    else:
        verdict = f"Mieszane (EER→{eer_win}, TAR@1e-2→{tar_win}); metryki {score_base}:{score_a} (BASE:A)."

    lines.append(f"Werdykt: {verdict}")
    lines.append("=" * 72)
    return "\n".join(lines)


def parse_args():
    p = argparse.ArgumentParser(description="Compare BASE mean vs attention pooling on HKPoly")
    p.add_argument(
        "--n",
        "--max-samples",
        dest="n",
        type=int,
        default=96,
        help="Test subset size N (0 = full test set). Same N for BASE and A.",
    )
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
        help="Falls back to ep10 if best missing — pass explicitly if needed.",
    )
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--shard-size", type=int, default=4)
    p.add_argument(
        "--out-json",
        type=str,
        default="docs/compare_pooling_last.json",
        help="Where to save raw metrics JSON",
    )
    return p.parse_args()


def resolve_attn_ckpt(path: str) -> str:
    p = Path(path)
    if p.is_file():
        return str(p)
    # common fallback when training used --eval-every 0
    alt = Path("ridgeformer_checkpoints/exp_attn_pooling_ep10.pt")
    if alt.is_file():
        print(f"[warn] {path} not found — using {alt}")
        return str(alt)
    # any ep*.pt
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
    n_eval = len(data)
    print(f"Comparing on N_eval={n_eval} / full={full_n} (seed={args.subset_seed})")

    attn_ckpt = resolve_attn_ckpt(args.attn_checkpoint)

    print("\n>>> BASE (pooling=mean)")
    base = run_eval(
        checkpoint=args.base_checkpoint,
        pooling="mean",
        max_samples=args.n,
        subset_seed=args.subset_seed,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
        device=device,
        data=data,
        full_n=full_n,
    )
    print_metrics(base)

    print("\n>>> A (pooling=attention)")
    attn = run_eval(
        checkpoint=attn_ckpt,
        pooling="attention",
        max_samples=args.n,
        subset_seed=args.subset_seed,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
        device=device,
        data=data,
        full_n=full_n,
    )
    print_metrics(attn)

    report = compare(base, attn)
    print(report)

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"base": base, "attention": attn, "verdict_text": report}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
