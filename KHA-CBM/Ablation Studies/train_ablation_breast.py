import os
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
import pandas as pd

from data.dataset_breast import get_breast_folds
from models.kha_cbm_breast import KHACBM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_pos_weight(loader):
    all_c, count = [], 0
    for batch in loader:
        c = batch[1]
        all_c.append(c)
        if (count := count + c.shape[0]) > 500: break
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

    y_true, y_prob1 = np.concatenate(y_true_list, axis=0), np.concatenate(y_prob1_list, axis=0)
    y_auc = float(roc_auc_score(y_true, y_prob1)) if len(np.unique(y_true)) >= 2 else 0.5
    y_hat = (y_prob1 >= 0.5).astype(np.int32)

    c_true_all, c_pred_all = np.concatenate(c_true_list, axis=0), np.concatenate(c_pred_list, axis=0)
    c_hat_all = (c_pred_all >= 0.5).astype(np.int32)
    aucs, accs = [], []
    for j in range(c_true_all.shape[1]):
        if len(np.unique(c_true_all[:, j])) >= 2:
            aucs.append(roc_auc_score(c_true_all[:, j], c_pred_all[:, j]))
            accs.append(float((c_hat_all[:, j] == c_true_all[:, j]).mean()))

    return {"loss": total_loss / max(steps, 1), "auc_y": y_auc, "acc_y": float(accuracy_score(y_true, y_hat)),
            "f1_y": float(f1_score(y_true, y_hat, zero_division=0)),
            "auc_c": float(np.mean(aucs)) if aucs else 0.5, "acc_c": float(np.mean(accs)) if accs else 0.0}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="full", choices=["full", "wo_kg", "wo_hg", "wo_concept"])
    parser.add_argument("--data_root", type=str, default=r"/root/autodl-tmp/breast/BrEaST-Lesions_USG-images_and_masks")
    parser.add_argument("--excel_path", type=str,
                        default=r"/root/autodl-tmp/breast/BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    set_seed(42)
    SAVE_ROOT = "ckpts/breast_5fold"
    os.makedirs(SAVE_ROOT, exist_ok=True)
    fold_metrics = []

    print("=" * 60)
    print(f"🚀 [BrEaST 5-Fold] 启动实验 | 模式: {args.mode.upper()} | Device: {DEVICE}")
    print("=" * 60)

    for fold, train_loader, val_loader, concept_names, _ in get_breast_folds(
            excel_path=args.excel_path, root_dir=args.data_root, batch_size=args.batch_size, n_splits=5, num_workers=4,
            seed=42):

        model = KHACBM(
            n_concepts=len(concept_names),
            n_tasks=2,
            concept_names=concept_names
        ).to(DEVICE)

        pw_c = compute_pos_weight(train_loader).to(DEVICE)
        global criterion_c, criterion_y
        criterion_c = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pw_c)
        criterion_y = nn.CrossEntropyLoss(label_smoothing=0.1)

        optimizer = optim.AdamW([
            {'params': model.backbone.parameters(), 'lr': 2e-5},
            {'params': [p for n, p in model.named_parameters() if "backbone" not in n], 'lr': 1e-4}
        ], weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        SAVE_PATH = os.path.join(SAVE_ROOT, f"fold{fold}_{args.mode}_best.pth")
        best_auc, PRETRAIN_C_EPOCHS, MIXUP_ALPHA = -1.0, 5, 0.4

        for epoch in range(1, args.epochs + 1):
            for p in model.backbone.parameters(): p.requires_grad = (epoch > 3)
            optimizer.param_groups[0]['lr'] = 2e-5 if epoch > 3 else 0.0

            model.train()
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

                loss = 2.0 * loss_c if epoch <= PRETRAIN_C_EPOCHS else 1.0 * loss_c + 5.0 * loss_y
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

            val_res = validate(model, val_loader, epoch, 1.0, 0.0 if epoch <= PRETRAIN_C_EPOCHS else 1.0)
            if val_res["auc_y"] > best_auc:
                best_auc = val_res["auc_y"]
                torch.save(model.state_dict(), SAVE_PATH)
            scheduler.step()

        model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))
        fold_metrics.append(validate(model, val_loader, "TEST", 1.0, 1.0))

    def _avg(k):
        return float(np.mean([m[k] for m in fold_metrics]))

    def _std(k):
        return float(np.std([m[k] for m in fold_metrics]))

    print("\n" + "=" * 60)
    print(f"🏆 BREAST 5-FOLD SUMMARY | MODE: {args.mode.upper()}")
    print("=" * 60)
    print(
        f"[Disease] AUC: {_avg('auc_y') * 100:.2f} | ACC: {_avg('acc_y') * 100:.2f} | F1: {_avg('f1_y') * 100:.2f}")
    print(
        f"[Concept] AUC: {_avg('auc_c') * 100:.2f}| ACC: {_avg('acc_c') * 100:.2f}")


if __name__ == "__main__":
    main()