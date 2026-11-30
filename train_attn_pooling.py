"""
Finetune only AttentionPool on top of a frozen Ridgeformer Stage 2 checkpoint.

Example:
  python train_attn_pooling.py \\
    --checkpoint ridgeformer_checkpoints/phase2_ft_hkpoly.pt \\
    --manifest-list hkpolyu.json ridgebase.json \\
    --batch-size 8 --epochs 10 --lr 1e-3 \\
    --model-name attn_pooling
"""
from __future__ import print_function
import argparse
import os
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR
from datasets.hkpoly_test import hktest
from datasets.original_combined_train import Combined_original
from loss import DualMSLoss_FineGrained
from utils import compute_recall_at_k, count_parameters
from tqdm import tqdm
from combined_sampler import BalancedSampler
from torch.utils.data.sampler import BatchSampler
from model import SwinModel_Fusion as Model, load_checkpoint_flexible
import numpy as np
from sklearn.metrics import roc_curve, auc
from torch.utils.tensorboard import SummaryWriter


DEFAULT_MANIFESTS = [
    "hkpolyu.json",
    "ridgebase.json",
    "ispfdv1_blackback.json",
    "ispfdv1_colorback.json",
    "ispfdv2_blackback.json",
    "ispfdv2_colorback.json",
]


def get_fused_cross_score_matrix(model, cl_tokens, cb_tokens, shard_size=4):
    cl_tokens = torch.cat(cl_tokens, dim=0)
    cb_tokens = torch.cat(cb_tokens, dim=0)
    if cl_tokens.ndim != 3 or cb_tokens.ndim != 3:
        raise RuntimeError(
            "Token tensors must be [N, T, D]. "
            f"Got CL={tuple(cl_tokens.shape)}, CB={tuple(cb_tokens.shape)}."
        )
    n_cl, n_cb = cl_tokens.shape[0], cb_tokens.shape[0]
    if n_cl == 0 or n_cb == 0:
        raise RuntimeError(f"Empty token set: n_cl={n_cl}, n_cb={n_cb}")
    t, d = cl_tokens.shape[1], cl_tokens.shape[2]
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
            pairwise_i = shard_i.unsqueeze(1).expand(ni, nj, t, d).reshape(ni * nj, t, d)
            pairwise_j = shard_j.unsqueeze(0).expand(ni, nj, t, d).reshape(ni * nj, t, d)
            similarity_scores, distances = model.combine_features(pairwise_i, pairwise_j)
            scores = (similarity_scores - 0.1 * distances).reshape(ni, nj)
            similarity_matrix[i_start:i_end, j_start:j_end] = scores.detach().cpu()
    return similarity_matrix


@torch.no_grad()
def evaluate_hkpoly(model, device, test_loader):
    model.eval()
    cl_feats, cb_feats, cl_labels, cb_labels = [], [], [], []
    for (x_cl, x_cb, label) in tqdm(test_loader, desc="extract tokens"):
        x_cl, x_cb = x_cl.to(device), x_cb.to(device)
        cl_feats.append(model.get_tokens(x_cl, "contactless"))
        cb_feats.append(model.get_tokens(x_cb, "contactbased"))
        label_np = label.cpu().numpy()
        cl_labels.append(label_np)
        cb_labels.append(label_np)

    cl_label = torch.from_numpy(np.concatenate(cl_labels))
    cb_label = torch.from_numpy(np.concatenate(cb_labels))
    scores_mat = get_fused_cross_score_matrix(model, cl_feats, cb_feats)
    scores = scores_mat.numpy().flatten().tolist()
    labels = torch.eq(cb_label.view(-1, 1) - cl_label.view(1, -1), 0.0).flatten().tolist()

    fpr, tpr, _ = roc_curve(labels, scores)

    def tar_at(far):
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
        return float((tpr[below[-1]] + tpr[above[0]]) / 2)

    fnr = 1 - tpr
    eer = fpr[np.nanargmin(np.absolute(fnr - fpr))]
    metrics = {
        "eer": eer * 100,
        "auc": auc(fpr, tpr) * 100,
        "tar_far_1e-2": tar_at(0.01) * 100,
        "tar_far_1e-3": tar_at(0.001) * 100,
        "tar_far_1e-4": tar_at(0.0001) * 100,
        "r1": compute_recall_at_k(scores_mat, cl_label, cb_label, 1) * 100,
    }
    print(
        f"CB2CL  EER={metrics['eer']:.3f}%  "
        f"TAR@1e-2={metrics['tar_far_1e-2']:.3f}%  "
        f"TAR@1e-3={metrics['tar_far_1e-3']:.3f}%  "
        f"TAR@1e-4={metrics['tar_far_1e-4']:.3f}%  "
        f"R@1={metrics['r1']:.3f}%"
    )
    return metrics


def train_one_epoch(args, model, device, train_loader, optimizer, loss_func):
    model.train()
    # Keep frozen modules in eval for stable BN/dropout; only pooling trains.
    model.swin_cl.eval()
    model.fusion.eval()
    steplosses = []
    for batch_idx, (x_cl, x_cb, target, _, _) in enumerate(pbar := tqdm(train_loader)):
        x_cl, x_cb, target = x_cl.to(device), x_cb.to(device), target.to(device)
        optimizer.zero_grad()
        x_cl_tokens, x_cb_tokens = model(x_cl, x_cb)

        N, M, D = x_cl_tokens.shape
        index_i = torch.arange(N, device=device).unsqueeze(1)
        index_j = torch.arange(N, device=device).unsqueeze(0)
        x = x_cl_tokens[index_i].expand(N, N, M, D).reshape(N * N, M, D)
        y = x_cb_tokens[index_j].expand(N, N, M, D).reshape(N * N, M, D)

        sim_matrix, _ = model.combine_features(x, y)
        sim_matrix = sim_matrix.view(N, N)
        loss = loss_func.ms_sample(sim_matrix, target) + loss_func.ms_sample(sim_matrix.t(), target.t())
        loss.backward()
        optimizer.step()

        steplosses.append(loss.detach())
        pbar.set_description(f"Loss {loss.item():.4f}")
        if args.dry_run:
            break
    return (sum(steplosses) / len(steplosses)).item()


def parse_args():
    parser = argparse.ArgumentParser(description="Finetune AttentionPool on Ridgeformer Stage 2")
    parser.add_argument(
        "--manifest-list",
        nargs="+",
        default=DEFAULT_MANIFESTS,
        help="Manifest JSON filenames under datasets/manifest_jsons/",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Smaller default for consumer GPUs")
    parser.add_argument("--test-batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3, help="LR for AttentionPool only")
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--model-name", type=str, default="attn_pooling")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="ridgeformer_checkpoints/phase2_ft_hkpoly.pt",
        help="Stage 2 checkpoint to load (strict=False; AttentionPool init random)",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="ridgeformer_checkpoints",
        help="Where to write exp_attn_pooling_*.pt",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=1,
        help="Run HKPoly eval every N epochs (0 = never during training)",
    )
    parser.add_argument("--skip-init-eval", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    use_cuda = (not args.no_cuda) and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    torch.manual_seed(args.seed)

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(os.path.join("experiment_logs", args.model_name), exist_ok=True)
    log_writer = SummaryWriter(
        os.path.join("experiment_logs", args.model_name),
        comment=f"bs{args.batch_size}_lr{args.lr}",
    )

    print(f"Device: {device}")
    print("Building SwinModel_Fusion with AttentionPool ...")
    model = Model().to(device)

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}\n"
            "Download official Stage 2 weights into ridgeformer_checkpoints/ (see README)."
        )
    load_checkpoint_flexible(model, args.checkpoint, map_location="cpu")
    model.freeze_for_attn_pooling()
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    print(f"Trainable params: {count_parameters(model)}")
    print(f"Trainable names: {trainable}")
    if not trainable:
        raise RuntimeError("No trainable parameters — expected attention_pool.*")

    train_dataset = Combined_original(args.manifest_list, split="train")
    val_dataset = hktest(split="test")
    balanced_sampler = BalancedSampler(train_dataset, batch_size=args.batch_size, images_per_class=2)
    batch_sampler = BatchSampler(balanced_sampler, batch_size=args.batch_size, drop_last=True)

    train_kwargs = {"batch_sampler": batch_sampler}
    test_kwargs = {"batch_size": args.test_batch_size}
    if use_cuda:
        cuda_kwargs = {"num_workers": 1, "pin_memory": True}
        train_kwargs.update(cuda_kwargs)
        test_kwargs.update(cuda_kwargs)

    train_loader = torch.utils.data.DataLoader(train_dataset, **train_kwargs)
    test_loader = torch.utils.data.DataLoader(val_dataset, **test_kwargs)

    loss_func = DualMSLoss_FineGrained()
    optimizer = optim.AdamW(
        model.attention_pool.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = MultiStepLR(optimizer, milestones=[3, 6, 9], gamma=0.5)

    if not args.skip_init_eval and not args.dry_run:
        print("=== Eval before training (random AttentionPool init) ===")
        evaluate_hkpoly(model, device, test_loader)

    best_eer = float("inf")
    for epoch in range(1, args.epochs + 1):
        print(f"=== Epoch {epoch}/{args.epochs}  lr={scheduler.get_last_lr()[0]} ===")
        avg_loss = train_one_epoch(args, model, device, train_loader, optimizer, loss_func)
        log_writer.add_scalar("AvgLoss/epoch", avg_loss, epoch)
        scheduler.step()

        ckpt_path = os.path.join(args.save_dir, f"exp_attn_pooling_ep{epoch}.pt")
        torch.save(model.state_dict(), ckpt_path)
        print(f"Saved {ckpt_path}")

        if args.eval_every > 0 and (epoch % args.eval_every == 0) and not args.dry_run:
            metrics = evaluate_hkpoly(model, device, test_loader)
            log_writer.add_scalar("EER/CB2CL", metrics["eer"], epoch)
            log_writer.add_scalar("TARFAR1e-2/CB2CL", metrics["tar_far_1e-2"], epoch)
            log_writer.add_scalar("R1/CB2CL", metrics["r1"], epoch)
            if metrics["eer"] < best_eer:
                best_eer = metrics["eer"]
                best_path = os.path.join(args.save_dir, "exp_attn_pooling_best.pt")
                torch.save(model.state_dict(), best_path)
                print(f"New best EER={best_eer:.3f}% -> {best_path}")

        if args.dry_run:
            break

    log_writer.close()
    print("Done.")


if __name__ == "__main__":
    main()
