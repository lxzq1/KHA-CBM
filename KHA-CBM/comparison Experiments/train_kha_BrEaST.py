import os
import sys
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
import pandas as pd

from data.dataset_breast import get_breast_folds, default_concepts

from models.kha_cbm_breast import KHACBM
import torch.nn.functional as F

BATCH_SIZE = 32
LR_HEAD = 1e-4
LR_BACKBONE = 2e-5
EPOCHS = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


LAMBDA_C_PRETRAIN = 2.0
LAMBDA_C_JOINT = 1.0
LAMBDA_Y_JOINT = 5.0
MIXUP_ALPHA = 0.4
PRETRAIN_C_EPOCHS = 5

DATA_ROOT = r"/root/autodl-tmp/breast/BrEaST-Lesions_USG-images_and_masks"
EXCEL_PATH = r"/root/autodl-tmp/breast/BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx"
SAVE_ROOT = "ckpts/breast_5fold"
os.makedirs(SAVE_ROOT, exist_ok=True)

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_pos_weight(loader):
    print("⚖️ 计算概念权重...")
    all_c = []
    count = 0
    for batch in loader:
        c = batch[1]  # c is at index 1
        all_c.append(c)
        count += c.shape[0]
        if count > 500: break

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
    c_true_list, c_pred_list = [], []
    y_true_list, y_prob1_list = [], []

    total_loss = 0.0
    steps = 0
    prefix = "Val" if epoch_idx != "TEST" else "Test"

    epoch_for_model = epoch_idx if isinstance(epoch_idx, int) else None

    for imgs, c_true, y_idx in loader:
        imgs = imgs.to(DEVICE)
        c_true = c_true.to(DEVICE)
        y_idx = y_idx.to(DEVICE)

        c_logits1, y_logits1, _ = model(imgs, epoch=epoch_for_model)
        imgs_flip = torch.flip(imgs, dims=[3])
        c_logits2, y_logits2, _ = model(imgs_flip, epoch=epoch_for_model)

        c_logits = (c_logits1 + c_logits2) / 2
        y_logits = (y_logits1 + y_logits2) / 2

        loss_c = masked_bce_with_logits(c_logits, c_true, criterion_c)
        loss_y = criterion_y(y_logits, y_idx)
        loss = lambda_c * loss_c + lambda_y * loss_y

        total_loss += float(loss.item())
        steps += 1

        c_true_list.append(c_true.detach().cpu().numpy())
        c_pred_list.append(torch.sigmoid(c_logits).detach().cpu().numpy())

        y_prob1 = torch.softmax(y_logits, dim=1)[:, 1]
        y_true_list.append(y_idx.detach().cpu().numpy())
        y_prob1_list.append(y_prob1.detach().cpu().numpy())

    avg_loss = total_loss / max(steps, 1)

    y_true = np.concatenate(y_true_list, axis=0)
    y_prob1 = np.concatenate(y_prob1_list, axis=0)

    y_auc = float(roc_auc_score(y_true, y_prob1)) if len(np.unique(y_true)) >= 2 else 0.5
    y_hat = (y_prob1 >= 0.5).astype(np.int32)
    y_acc = float(accuracy_score(y_true, y_hat))
    y_f1 = float(f1_score(y_true, y_hat, zero_division=0))

    c_true_all = np.concatenate(c_true_list, axis=0)
    c_pred_all = np.concatenate(c_pred_list, axis=0)

    aucs, accs = [], []
    c_hat_all = (c_pred_all >= 0.5).astype(np.int32)
    valid_k = 0
    for j in range(c_true_all.shape[1]):
        yt = c_true_all[:, j]
        yp = c_pred_all[:, j]
        if len(np.unique(yt)) < 2: continue
        valid_k += 1
        aucs.append(roc_auc_score(yt, yp))
        accs.append(float((c_hat_all[:, j] == yt).mean()))

    c_auc = float(np.mean(aucs)) if valid_k > 0 else 0.5
    c_acc = float(np.mean(accs)) if valid_k > 0 else 0.0

    return {
        "loss": avg_loss,
        "auc_y": y_auc, "acc_y": y_acc, "f1_y": y_f1,
        "auc_c": c_auc, "acc_c": c_acc
    }

if __name__ == "__main__":
    set_seed(42)
    fold_metrics = []

    for fold, train_loader, val_loader, concept_names, (mean, std) in get_breast_folds(
            excel_path=EXCEL_PATH,
            root_dir=DATA_ROOT,
            batch_size=BATCH_SIZE,
            n_splits=5,
            num_workers=4,
            seed=42,
    ):
        print("\n" + "=" * 60)
        print(f"🚀 Fold {fold}/5 | concepts={len(concept_names)}")
        print("=" * 60)

        model = KHACBM(
            n_concepts=len(concept_names),
            n_tasks=2,
            concept_names=concept_names
        ).to(DEVICE)

        pw_c = compute_pos_weight(train_loader).to(DEVICE)

        criterion_c = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pw_c)
        criterion_y = nn.CrossEntropyLoss(label_smoothing=0.1)

        param_groups = [
            {'params': model.backbone.parameters(), 'lr': LR_BACKBONE},
            {'params': [p for n, p in model.named_parameters() if "backbone" not in n], 'lr': LR_HEAD}
        ]
        optimizer = optim.AdamW(param_groups, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        SAVE_PATH = os.path.join(SAVE_ROOT, f"fold{fold}_best.pth")
        best_auc = -1.0

        for epoch in range(1, EPOCHS + 1):
            if epoch <= 3:
                for p in model.backbone.parameters(): p.requires_grad = False
                optimizer.param_groups[0]['lr'] = 0.0
            else:
                for p in model.backbone.parameters(): p.requires_grad = True
                optimizer.param_groups[0]['lr'] = LR_BACKBONE

            model.train()
            train_loss = 0.0

            for i, (imgs, c, y_idx) in enumerate(train_loader):
                imgs, c, y_idx = imgs.to(DEVICE), c.to(DEVICE), y_idx.to(DEVICE)
                optimizer.zero_grad()

                use_mixup = (epoch > PRETRAIN_C_EPOCHS) and (np.random.rand() < 0.5)

                if use_mixup:
                    lam = np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA)
                    index = torch.randperm(imgs.size(0)).to(DEVICE)
                    mixed_imgs = lam * imgs + (1 - lam) * imgs[index]

                    c_logits, y_logits, _ = model(mixed_imgs, epoch=epoch)

                    c_a, c_b = c, c[index]
                    y_a, y_b = y_idx, y_idx[index]

                    loss_c = lam * criterion_c(c_logits, c_a).mean() + (1 - lam) * criterion_c(c_logits, c_b).mean()
                    loss_y = lam * criterion_y(y_logits, y_a) + (1 - lam) * criterion_y(y_logits, y_b)
                else:
                    c_logits, y_logits, _ = model(imgs, epoch=epoch)
                    loss_c = criterion_c(c_logits, c).mean()
                    loss_y = criterion_y(y_logits, y_idx)

                if epoch <= PRETRAIN_C_EPOCHS:
                    loss = LAMBDA_C_PRETRAIN * loss_c
                    val_lambda_c, val_lambda_y = 1.0, 0.0
                else:
                    loss = LAMBDA_C_JOINT * loss_c + LAMBDA_Y_JOINT * loss_y
                    val_lambda_c, val_lambda_y = 1.0, 1.0

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                train_loss += loss.item()

            val_res = validate(model, val_loader, epoch_idx=epoch, lambda_c=val_lambda_c, lambda_y=val_lambda_y)
            auc_y = float(val_res["auc_y"])
            print(
                f"[Fold {fold}] Epoch {epoch:02d}/{EPOCHS} | VAL Disease AUC={auc_y:.4f} | Concept AUC={val_res['auc_c']:.4f}")
            if auc_y > best_auc:
                best_auc = auc_y
                torch.save(model.state_dict(), SAVE_PATH)

            scheduler.step()
        print(f"\n🏁 Fold {fold} Final Test (Loading Best Model)...")
        if os.path.exists(SAVE_PATH):
            model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))

        test_res = validate(model, val_loader, epoch_idx="TEST", lambda_c=1.0, lambda_y=1.0)

        print("\n---------------------------------------------")
        print(f"✅ BrEaST Fold {fold} RESULTS")
        print(f"Disease AUC: {test_res['auc_y'] * 100:.2f}% | Concept AUC: {test_res['auc_c'] * 100:.2f}%")
        print("---------------------------------------------")

        fold_metrics.append(test_res)

    if len(fold_metrics) == 5:
        def _avg(key): return float(np.mean([m[key] for m in fold_metrics]))


        def _std(key): return float(np.std([m[key] for m in fold_metrics]))


        print("\n" + "=" * 60)
        print("🏆 BrEaST 5-FOLD SUMMARY (Mean ± Std)")
        print("=" * 60)
        print("[Disease Diagnosis]")
        print(f"AUC      : {_avg('auc_y') * 100:.2f} ± {_std('auc_y') * 100:.2f}")
        print(f"Accuracy : {_avg('acc_y') * 100:.2f} ± {_std('acc_y') * 100:.2f}")
        print(f"F1-score : {_avg('f1_y') * 100:.2f} ± {_std('f1_y') * 100:.2f}")
        print("---------------------------------------------")
        print("[Concept Detection]")
        print(f"AUC      : {_avg('auc_c') * 100:.2f} ± {_std('auc_c') * 100:.2f}")
        print(f"Accuracy : {_avg('acc_c') * 100:.2f} ± {_std('acc_c') * 100:.2f}")