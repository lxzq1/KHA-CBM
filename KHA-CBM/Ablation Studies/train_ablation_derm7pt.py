import os
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
import pandas as pd
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, WeightedRandomSampler

from data.dataset_derm7pt import get_derm7pt_loaders
from models.kha_cbm_derm7pt import KHACBM

os.environ['TORCH_HOME'] = '/root/autodl-tmp/torch_cache'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_pos_weight(loader):
    all_c = []
    for _, c, _ in loader:
        all_c.append(c)
        if len(all_c) * c.shape[0] > 1000: break
    all_c = torch.cat(all_c, dim=0).numpy()
    pos = all_c.sum(axis=0)
    neg = all_c.shape[0] - pos
    weight = neg / (pos + 1e-6)
    return torch.tensor(np.clip(weight, 1.0, 20.0), dtype=torch.float32)


criterion_c = None
criterion_y = None


def masked_bce_with_logits(logits, targets, criterion):
    return criterion(logits, targets).mean()


@torch.no_grad()
def validate(model, loader, epoch_idx, lambda_c=1.0, lambda_y=1.0):
    model.eval()
    c_true_list, c_pred_list, y_true_list, y_prob1_list = [], [], [], []
    total_loss, steps = 0.0, 0
    epoch_for_model = epoch_idx if isinstance(epoch_idx, int) else None

    for imgs, c_true, y_idx in loader:
        imgs, c_true, y_idx = imgs.to(DEVICE), c_true.to(DEVICE), y_idx.to(DEVICE)

        c_logits1, y_logits1, _ = model(imgs, epoch=epoch_for_model)
        c_logits2, y_logits2, _ = model(torch.flip(imgs, dims=[3]), epoch=epoch_for_model)  # TTA

        c_logits, y_logits = (c_logits1 + c_logits2) / 2, (y_logits1 + y_logits2) / 2
        loss = lambda_c * masked_bce_with_logits(c_logits, c_true, criterion_c) + lambda_y * criterion_y(y_logits,
                                                                                                         y_idx)

        total_loss += float(loss.item())
        steps += 1

        c_true_list.append(c_true.detach().cpu().numpy())
        c_pred_list.append(torch.sigmoid(c_logits).detach().cpu().numpy())
        y_true_list.append(y_idx.detach().cpu().numpy())
        y_prob1_list.append(torch.softmax(y_logits, dim=1)[:, 1].detach().cpu().numpy())

    avg_loss = total_loss / max(steps, 1)
    y_true, y_prob1 = np.concatenate(y_true_list, axis=0), np.concatenate(y_prob1_list, axis=0)
    y_auc = float(roc_auc_score(y_true, y_prob1)) if len(np.unique(y_true)) >= 2 else 0.5
    y_hat = (y_prob1 >= 0.5).astype(np.int32)
    y_acc, y_f1 = float(accuracy_score(y_true, y_hat)), float(f1_score(y_true, y_hat, zero_division=0))

    c_true_all, c_pred_all = np.concatenate(c_true_list, axis=0), np.concatenate(c_pred_list, axis=0)
    c_hat_all = (c_pred_all >= 0.5).astype(np.int32)
    aucs, accs = [], []
    for j in range(c_true_all.shape[1]):
        if len(np.unique(c_true_all[:, j])) >= 2:
            aucs.append(roc_auc_score(c_true_all[:, j], c_pred_all[:, j]))
            accs.append(float((c_hat_all[:, j] == c_true_all[:, j]).mean()))

    return {"loss": avg_loss, "auc_y": y_auc, "acc_y": y_acc, "f1_y": y_f1,
            "auc_c": float(np.mean(aucs)) if aucs else 0.5, "acc_c": float(np.mean(accs)) if accs else 0.0}


# ================= 🚀 主流程 =================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="full", choices=["full", "wo_kg", "wo_hg", "wo_concept"])
    parser.add_argument("--data_root", type=str, default=r"/root/autodl-tmp/Derm7pt")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    SAVE_PATH = f"ckpt_derm7pt_{args.mode}_seed{args.seed}.pth"
    LOG_PATH = f"log_derm7pt_{args.mode}.csv"

    print("=" * 60)
    print(f"🚀 [Derm7pt] 启动实验 | 模式: {args.mode.upper()} | Device: {DEVICE}")
    print("=" * 60)

    train_loader, val_loader, test_loader, meta = get_derm7pt_loaders(args.data_root, args.batch_size)

    # 权重采样
    y_train = np.array([train_loader.dataset[i][2].item() for i in range(len(train_loader.dataset))])
    sample_weights = torch.from_numpy((1. / np.bincount(y_train))[y_train]).double()
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
    train_loader = DataLoader(train_loader.dataset, batch_size=args.batch_size, sampler=sampler, num_workers=4,
                              pin_memory=True)

    pw_c = compute_pos_weight(train_loader).to(DEVICE)
    global criterion_c, criterion_y
    criterion_c = nn.BCEWithLogitsLoss(reduction='none', pos_weight=pw_c)
    criterion_y = nn.CrossEntropyLoss(label_smoothing=0.02)

    model = KHACBM(n_concepts=meta['n_concepts'], n_tasks=meta['n_targets'], mode=args.mode).to(DEVICE)

    optimizer = optim.AdamW([
        {'params': model.backbone.parameters(), 'lr': 2e-5},
        {'params': [p for n, p in model.named_parameters() if "backbone" not in n], 'lr': 1e-4}
    ], weight_decay=1e-2)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)

    PRETRAIN_C_EPOCHS, MIXUP_ALPHA = 2, 0.4
    best_score = -1e9

    for epoch in range(1, args.epochs + 1):
        for p in model.backbone.parameters(): p.requires_grad = (epoch > 3)
        optimizer.param_groups[0]['lr'] = 2e-5 if epoch > 3 else 0.0

        model.train()
        train_loss = 0.0

        for imgs, c, y_idx in train_loader:
            imgs, c, y_idx = imgs.to(DEVICE), c.to(DEVICE), y_idx.to(DEVICE)
            optimizer.zero_grad()

            if epoch > PRETRAIN_C_EPOCHS and np.random.rand() < 0.5:
                lam = np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA)
                idx = torch.randperm(imgs.size(0)).to(DEVICE)
                c_logits, y_logits, _ = model(lam * imgs + (1 - lam) * imgs[idx], epoch=epoch)
                loss_c = lam * criterion_c(c_logits, c).mean() + (1 - lam) * criterion_c(c_logits, c[idx]).mean()
                loss_y = lam * criterion_y(y_logits, y_idx) + (1 - lam) * criterion_y(y_logits, y_idx[idx])
            else:
                c_logits, y_logits, _ = model(imgs, epoch=epoch)
                loss_c, loss_y = criterion_c(c_logits, c).mean(), criterion_y(y_logits, y_idx)

            loss = 1.5 * loss_c if epoch <= PRETRAIN_C_EPOCHS else 0.5 * loss_c + 5.0 * loss_y
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            train_loss += loss.item()

        val_res = validate(model, val_loader, epoch, 1.0, 0.0 if epoch <= PRETRAIN_C_EPOCHS else 1.0)
        current_score = val_res["auc_y"] + 0.1 * val_res["auc_c"]

        if current_score > best_score:
            best_score = current_score
            torch.save(model.state_dict(), SAVE_PATH)

        scheduler.step()

    print(f"\n🏁 Final Test for [{args.mode.upper()}]...")
    model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))
    test_res = validate(model, test_loader, "TEST", 1.0, 1.0)

    print("\n" + "=" * 50)
    print(f"🏆 DERM7PT RESULTS | MODE: {args.mode.upper()}")
    print("=" * 50)
    print(
        f"[Disease] AUC: {test_res['auc_y'] * 100:.2f}% | ACC: {test_res['acc_y'] * 100:.2f}% | F1: {test_res['f1_y'] * 100:.2f}%")
    print(f"[Concept] AUC: {test_res['auc_c'] * 100:.2f}% | ACC: {test_res['acc_c'] * 100:.2f}%")
    print("=" * 50)


if __name__ == "__main__":
    main()