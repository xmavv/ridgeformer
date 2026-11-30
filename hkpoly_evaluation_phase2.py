# Evaluate HKPolyU test set on Stage 2 (fusion) + attention pooling
import argparse
import torch
from datasets.hkpoly_test import hktest
from utils import compute_recall_at_k
import numpy as np
from tqdm import tqdm
from model import SwinModel_Fusion as Model, load_checkpoint_flexible
from sklearn.metrics import roc_curve, auc


def get_fused_cross_score_matrix(model, cl_tokens, cb_tokens, shard_size=4):
    """Pairwise Stage-2 scores. Small shard_size for 3GB GPUs."""
    cl_tokens = torch.cat(cl_tokens, dim=0)
    cb_tokens = torch.cat(cb_tokens, dim=0)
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
    print(f"Score matrix over CL={n_cl}, CB={n_cb}, tokens T={t}, D={d}")
    similarity_matrix = torch.zeros((n_cl, n_cb))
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
            # explicit sizes — expand(..., -1, ...) breaks on empty/leading dims in newer torch
            pairwise_i = shard_i.unsqueeze(1).expand(ni, nj, t, d).reshape(ni * nj, t, d)
            pairwise_j = shard_j.unsqueeze(0).expand(ni, nj, t, d).reshape(ni * nj, t, d)
            similarity_scores, distances = model.combine_features(pairwise_i, pairwise_j)
            scores = (similarity_scores - 0.1 * distances).reshape(ni, nj)
            similarity_matrix[i_start:i_end, j_start:j_end] = scores.detach().cpu()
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="HKPolyU Phase 2 evaluation (attention pooling)")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="ridgeformer_checkpoints/exp_attn_pooling_best.pt",
        help="Path to checkpoint (official phase2 or your exp_attn_pooling_*.pt)",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--shard-size", type=int, default=4, help="Pairwise shard (lower = less VRAM)")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = hktest(split='test')
    print(f"Test set size: {len(data)}")
    if len(data) == 0:
        raise RuntimeError("hkpolyu_test.json dał pusty dataset — odpal ponownie prepare_hkpolyu_split.py")
    dataloader = torch.utils.data.DataLoader(
        data, batch_size=args.batch_size, num_workers=0, pin_memory=torch.cuda.is_available()
    )
    model = Model().to(device)
    missing, _ = load_checkpoint_flexible(model, args.checkpoint, map_location='cpu')
    if any("attention_pool" in k for k in missing):
        print(
            "[note] Official Stage2 ckpt has no AttentionPool weights — "
            "pool layer stays randomly initialized until you train it."
        )
    model.eval()

    cl_feats, cb_feats, cl_labels, cb_labels = [], [], [], []
    with torch.no_grad():
        for (x_cl, x_cb, label) in tqdm(dataloader, desc="extract tokens"):
            x_cl, x_cb = x_cl.to(device), x_cb.to(device)
            cl_feats.append(model.get_tokens(x_cl, 'contactless').detach())
            cb_feats.append(model.get_tokens(x_cb, 'contactbased').detach())
            lab = label.cpu().numpy()
            cl_labels.append(lab)
            cb_labels.append(lab)

    cl_label = torch.from_numpy(np.concatenate(cl_labels))
    cb_label = torch.from_numpy(np.concatenate(cb_labels))
    print(f"Tokens: CL={sum(t.shape[0] for t in cl_feats)}  CB={sum(t.shape[0] for t in cb_feats)}")

    scores_mat = get_fused_cross_score_matrix(
        model, cl_feats, cb_feats, shard_size=args.shard_size
    )
    scores = scores_mat.cpu().numpy().flatten().tolist()
    labels = torch.eq(cl_label.view(-1, 1) - cb_label.view(1, -1), 0.0).flatten().tolist()

    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=True)
    tar_far_102 = _tar_at_far(fpr, tpr, 0.01)
    tar_far_103 = _tar_at_far(fpr, tpr, 0.001)
    tar_far_104 = _tar_at_far(fpr, tpr, 0.0001)
    fnr = 1 - tpr
    EER = fpr[np.nanargmin(np.absolute(fnr - fpr))]
    roc_auc = auc(fpr, tpr)

    print(f"checkpoint={args.checkpoint}")
    print(f"ROCAUC for CB2CL: {roc_auc * 100} %")
    print(f"EER for CB2CL: {EER * 100} %")
    print(f"TAR@FAR=10^-2 for CB2CL: {tar_far_102 * 100} %")
    print(f"TAR@FAR=10^-3 for CB2CL: {tar_far_103 * 100} %")
    print(f"TAR@FAR=10^-4 for CB2CL: {tar_far_104 * 100} %")
    print(f"R@1 for CB2CL: {compute_recall_at_k(scores_mat, cl_label, cb_label, 1) * 100} %")
    print(f"R@10 for CB2CL: {compute_recall_at_k(scores_mat, cl_label, cb_label, 10) * 100} %")
    print(f"R@50 for CB2CL: {compute_recall_at_k(scores_mat, cl_label, cb_label, 50) * 100} %")
    print(f"R@100 for CB2CL: {compute_recall_at_k(scores_mat, cl_label, cb_label, 100) * 100} %")
