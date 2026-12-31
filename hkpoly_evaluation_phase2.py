# Evaluate HKPolyU test set on Stage 2 (fusion) + attention pooling
import argparse
import torch
from torch.utils.data import Subset
from datasets.hkpoly_test import hktest
from utils import compute_recall_at_k
import numpy as np
from tqdm import tqdm
from model import SwinModel_Fusion as Model, load_checkpoint_flexible
from quality_maps import batch_token_weights
from sklearn.metrics import roc_curve, auc


def get_fused_cross_score_matrix(
    model, cl_tokens, cb_tokens, device, shard_size=4, cl_weights=None, cb_weights=None
):
    """Pairwise Stage-2 scores. Tokens kept on CPU; shards moved to GPU."""
    cl_tokens = torch.cat(cl_tokens, dim=0).cpu()
    cb_tokens = torch.cat(cb_tokens, dim=0).cpu()
    if cl_weights is not None:
        cl_weights = torch.cat(cl_weights, dim=0).cpu()
    if cb_weights is not None:
        cb_weights = torch.cat(cb_weights, dim=0).cpu()
    if cl_tokens.ndim != 3 or cb_tokens.ndim != 3:
        raise RuntimeError(
            "Token tensors must be [N, T, D] (full ViT sequence). "
            f"Got CL={tuple(cl_tokens.shape)}, CB={tuple(cb_tokens.shape)}. "
            "Model should use vit_token_sequence (not pooled CLS)."
        )
    n_cl, n_cb = cl_tokens.shape[0], cb_tokens.shape[0]
    if n_cl == 0 or n_cb == 0:
        raise RuntimeError(f"Empty token set: n_cl={n_cl}, n_cb={n_cb}. Check hkpolyu_test.json.")
    t, d = cl_tokens.shape[1], cl_tokens.shape[2]
    n_shards = ((n_cl + shard_size - 1) // shard_size) * ((n_cb + shard_size - 1) // shard_size)
    print(
        f"Score matrix CL={n_cl} x CB={n_cb} (T={t}, D={d}), "
        f"shard={shard_size}, forward passes≈{n_shards}"
    )
    similarity_matrix = torch.zeros((n_cl, n_cb))
    model.eval()
    with torch.no_grad():
        for i_start in tqdm(range(0, n_cl, shard_size), desc="score matrix"):
            i_end = min(i_start + shard_size, n_cl)
            shard_i = cl_tokens[i_start:i_end]
            ni = shard_i.shape[0]
            if ni == 0:
                continue
            for j_start in range(0, n_cb, shard_size):
                j_end = min(j_start + shard_size, n_cb)
                shard_j = cb_tokens[j_start:j_end]
                nj = shard_j.shape[0]
                if nj == 0:
                    continue
                pairwise_i = (
                    shard_i.unsqueeze(1).expand(ni, nj, t, d).reshape(ni * nj, t, d).to(device)
                )
                pairwise_j = (
                    shard_j.unsqueeze(0).expand(ni, nj, t, d).reshape(ni * nj, t, d).to(device)
                )
                w_i = w_j = None
                if cl_weights is not None and cb_weights is not None:
                    wi = cl_weights[i_start:i_end]
                    wj = cb_weights[j_start:j_end]
                    tw = wi.shape[1]
                    w_i = wi.unsqueeze(1).expand(ni, nj, tw).reshape(ni * nj, tw).to(device)
                    w_j = wj.unsqueeze(0).expand(ni, nj, tw).reshape(ni * nj, tw).to(device)
                similarity_scores, distances = model.combine_features(
                    pairwise_i, pairwise_j, weights_1=w_i, weights_2=w_j
                )
                scores = (similarity_scores - 0.1 * distances).reshape(ni, nj)
                similarity_matrix[i_start:i_end, j_start:j_end] = scores.detach().cpu()
                del pairwise_i, pairwise_j, similarity_scores, distances, scores
    return similarity_matrix


def _tar_at_far(fpr, tpr, far):
    """Safe TAR@FAR for small test sets (avoids empty max/min)."""
    if len(fpr) == 0:
        return float("nan")
    if fpr[0] >= far:
        return float(tpr[0])
    below = [i for i, v in enumerate(fpr) if v < far]
    above = [i for i, v in enumerate(fpr) if v >= far]
    if not above:
        return float(tpr[-1])
    if not below:
        return float(tpr[above[0]])
    lo, hi = below[-1], above[0]
    return float((tpr[lo] + tpr[hi]) / 2)


def subset_dataset(dataset, max_samples, seed):
    """Fixed-seed subsample of CL probes (same subset every run → fair A vs BASE)."""
    n = len(dataset)
    if max_samples is None or max_samples <= 0 or max_samples >= n:
        print(f"Using full test set: N={n}")
        return dataset, n
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=max_samples, replace=False)).tolist()
    print(f"Subsample test: N={max_samples}/{n} (seed={seed})")
    return Subset(dataset, idx), n


def run_eval(
    checkpoint,
    pooling="attention",
    max_samples=48,
    subset_seed=42,
    batch_size=2,
    shard_size=4,
    device=None,
    data=None,
    full_n=None,
):
    """
    Run one HKPoly Phase-2 eval. Returns metrics dict (values in %).
    Pass shared `data` (already subsetted) to compare BASE vs A on identical probes.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    own_data = data is None
    if own_data:
        data = hktest(split="test")
        print(f"Test set size (full): {len(data)}")
        if len(data) == 0:
            raise RuntimeError("hkpolyu_test.json dał pusty dataset")
        data, full_n = subset_dataset(data, max_samples, subset_seed)

    dataloader = torch.utils.data.DataLoader(
        data, batch_size=batch_size, num_workers=0, pin_memory=torch.cuda.is_available()
    )
    model = Model().to(device)
    model.set_pooling_mode(pooling)
    missing, _ = load_checkpoint_flexible(model, checkpoint, map_location="cpu")
    if pooling == "mean":
        print("[note] BASE mode: equal mean after fusion (AttentionPool ignored).")
    elif pooling == "gabor":
        print("[note] B mode: Gabor quality weights after fusion (no AttentionPool training).")
    elif any("attention_pool" in k for k in missing):
        print(
            "[note] Checkpoint has no AttentionPool weights — "
            "pool stays randomly initialized."
        )
    model.eval()

    cl_feats, cb_feats, cl_labels, cb_labels = [], [], [], []
    cl_w, cb_w = [], []
    with torch.no_grad():
        for (x_cl, x_cb, label) in tqdm(dataloader, desc=f"extract tokens [{pooling}]"):
            if pooling == "gabor":
                cl_w.append(batch_token_weights(x_cl).cpu())
                cb_w.append(batch_token_weights(x_cb).cpu())
            x_cl, x_cb = x_cl.to(device), x_cb.to(device)
            cl_feats.append(model.get_tokens(x_cl, "contactless").detach().cpu())
            cb_feats.append(model.get_tokens(x_cb, "contactbased").detach().cpu())
            lab = label.cpu().numpy()
            cl_labels.append(lab)
            cb_labels.append(lab)

    cl_label = torch.from_numpy(np.concatenate(cl_labels))
    cb_label = torch.from_numpy(np.concatenate(cb_labels))
    print(f"Tokens: CL={sum(t.shape[0] for t in cl_feats)}  CB={sum(t.shape[0] for t in cb_feats)}")

    scores_mat = get_fused_cross_score_matrix(
        model,
        cl_feats,
        cb_feats,
        device=device,
        shard_size=shard_size,
        cl_weights=cl_w if pooling == "gabor" else None,
        cb_weights=cb_w if pooling == "gabor" else None,
    )
    scores = scores_mat.cpu().numpy().flatten().tolist()
    labels = torch.eq(cl_label.view(-1, 1) - cb_label.view(1, -1), 0.0).flatten().tolist()

    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=True)
    fnr = 1 - tpr
    eer = float(fpr[np.nanargmin(np.absolute(fnr - fpr))] * 100)
    roc_auc = float(auc(fpr, tpr) * 100)
    metrics = {
        "checkpoint": checkpoint,
        "pooling": pooling,
        "n_eval": int(cl_label.shape[0]),
        "full_n": int(full_n) if full_n is not None else int(cl_label.shape[0]),
        "max_samples": max_samples,
        "subset_seed": subset_seed,
        "rocauc": roc_auc,
        "eer": eer,
        "tar_far_1e-2": _tar_at_far(fpr, tpr, 0.01) * 100,
        "tar_far_1e-3": _tar_at_far(fpr, tpr, 0.001) * 100,
        "tar_far_1e-4": _tar_at_far(fpr, tpr, 0.0001) * 100,
    }
    k_cap = int(cl_label.shape[0])
    for k in (1, 10, 50, 100):
        if k <= k_cap:
            metrics[f"r{k}"] = float(compute_recall_at_k(scores_mat, cl_label, cb_label, k) * 100)

    # free GPU before next run
    del model, cl_feats, cb_feats, scores_mat
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def print_metrics(metrics):
    print(f"checkpoint={metrics['checkpoint']}")
    print(f"pooling={metrics['pooling']}")
    print(
        f"subset: N_eval={metrics['n_eval']} / full={metrics['full_n']} "
        f"(max_samples={metrics['max_samples']}, seed={metrics['subset_seed']})"
    )
    print(f"ROCAUC for CB2CL: {metrics['rocauc']} %")
    print(f"EER for CB2CL: {metrics['eer']} %")
    print(f"TAR@FAR=10^-2 for CB2CL: {metrics['tar_far_1e-2']} %")
    print(f"TAR@FAR=10^-3 for CB2CL: {metrics['tar_far_1e-3']} %")
    print(f"TAR@FAR=10^-4 for CB2CL: {metrics['tar_far_1e-4']} %")
    for k in (1, 10, 50, 100):
        key = f"r{k}"
        if key in metrics:
            print(f"R@{k} for CB2CL: {metrics[key]} %")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HKPolyU Phase 2 evaluation")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="ridgeformer_checkpoints/exp_attn_pooling_best.pt",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--shard-size", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=48)
    parser.add_argument("--subset-seed", type=int, default=42)
    parser.add_argument(
        "--pooling",
        type=str,
        choices=["mean", "attention", "gabor"],
        default="attention",
    )
    args = parser.parse_args()
    metrics = run_eval(
        checkpoint=args.checkpoint,
        pooling=args.pooling,
        max_samples=args.max_samples,
        subset_seed=args.subset_seed,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
    )
    print_metrics(metrics)
