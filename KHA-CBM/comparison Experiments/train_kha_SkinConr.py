import os
import sys
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
import pandas as pd
from torchvision import transforms

from data.dataset_skincon import get_skincon_loaders
from models.kha_cbm_SkinCon import KHACBM

os.environ['TORCH_HOME'] = '/root/autodl-tmp/torch_cache'

BATCH_SIZE = 32
LR_HEAD = 1e-4
LR_BACKBONE = 2e-5
EPOCHS = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WEIGHT_DECAY = 1e-4

LAMBDA_Y = 2.0

DATA_ROOT = r"/root/autodl-tmp/skincon"
SAVE_PATH = "best_kha_inception_aligned.pth"
LOG_PATH = "training_log_inception_aligned.csv"

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def compute_metrics(y_true, y_pred, thresholds=0.5):
    aucs, accs, f1s = [], [], []
    if np.ndim(thresholds) == 0:
        thresholds = np.ones(y_true.shape[1]) * thresholds
    for i in range(y_true.shape[1]):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        valid = np.isfinite(yt) & np.isfinite(yp) & (yt != -1)
        if valid.sum() == 0: continue
        yt = yt[valid].astype(int)
        yp = yp[valid]
        th = thresholds[i]
        yp_bin = (yp > th).astype(int)
        if len(np.unique(yt)) > 1:
            try:
                aucs.append(roc_auc_score(yt, yp))
            except:
                pass
        accs.append(accuracy_score(yt, yp_bin))
        f1s.append(f1_score(yt, yp_bin, zero_division=0))
    return (
        float(np.mean(aucs)) if aucs else 0.5, float(np.mean(accs)) if accs else 0.0,
        float(np.mean(f1s)) if f1s else 0.0)


def find_optimal_thresholds(y_true, y_pred):
    n_classes = y_true.shape[1]
    best_thresholds = np.ones(n_classes) * 0.5
    for i in range(n_classes):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        valid = np.isfinite(yt) & np.isfinite(yp) & (yt != -1)
        if valid.sum() == 0: continue
        yt, yp = yt[valid], yp[valid]
        best_f1 = -1
        search_range = np.arange(0.1, 0.9, 0.05)
        for th in search_range:
            yp_bin = (yp > th).astype(int)
            f1 = f1_score(yt, yp_bin, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thresholds[i] = th
    return best_thresholds


def compute_pos_weight(loader, target_type='y'):
    target_idx = 1 if target_type == 'c' else 2
    pos, neg = None, None
    for i, batch in enumerate(loader):
        targets = batch[target_idx].detach().cpu().numpy()
        mask = (targets != -1)
        if pos is None:
            pos = np.zeros(targets.shape[1])
            neg = np.zeros(targets.shape[1])
        pos += ((targets == 1) & mask).sum(axis=0)
        neg += ((targets == 0) & mask).sum(axis=0)
    pos_weight = neg / (pos + 1e-6)
    pos_weight = np.clip(pos_weight, 1.0, 20.0)
    return torch.tensor(pos_weight, dtype=torch.float32)


criterion_c = None
criterion_y = None


def masked_bce_with_logits(logits, targets, criterion):
    mask = torch.isfinite(targets) & (targets != -1)
    safe_targets = torch.where(mask, targets, torch.zeros_like(targets))
    loss_elem = criterion(logits, safe_targets)
    mask_f = mask.float()
    return (loss_elem * mask_f).sum() / (mask_f.sum() + 1e-6)


@torch.no_grad()
def validate(model, loader, epoch_idx, use_dynamic=True):
    model.eval()
    c_true_list, c_pred_list = [], []
    y_true_idx_list, y_prob_list = [], []
    total_loss = 0.0
    steps = 0
    prefix = "Val" if epoch_idx != "TEST" else "Test"

    print(f"🔍 [{prefix} {epoch_idx}] Validating...")
    for imgs, c_true, y_idx in loader:
        imgs = imgs.to(DEVICE)
        c_true = c_true.to(DEVICE)
        y_idx = y_idx.to(DEVICE)

        c_logits, y_logits, _ = model(imgs)

        loss_c = masked_bce_with_logits(c_logits, c_true, criterion_c)
        loss_y = criterion_y(y_logits, y_idx)
        # Loss 对齐论文: Concept + lambda * Disease
        loss = loss_c + LAMBDA_Y * loss_y

        total_loss += loss.item()
        steps += 1

        c_true_list.append(c_true.detach().cpu().numpy())
        c_pred_list.append(torch.sigmoid(c_logits).detach().cpu().numpy())
        y_true_idx_list.append(y_idx.detach().cpu().numpy())
        y_prob_list.append(torch.softmax(y_logits, dim=1).detach().cpu().numpy())

    avg_loss = total_loss / max(steps, 1)
    c_true = np.concatenate(c_true_list, axis=0)
    c_pred = np.concatenate(c_pred_list, axis=0)
    y_true_idx = np.concatenate(y_true_idx_list, axis=0)
    y_prob = np.concatenate(y_prob_list, axis=0)
    y_pred_idx = y_prob.argmax(axis=1)

    # 动态阈值仅供参考，Test 必须用固定 0.5
    if use_dynamic:
        c_thresholds = find_optimal_thresholds(c_true, c_pred)
        # c_thresh_msg = "(Dynamic)"
    else:
        c_thresholds = 0.5
        # c_thresh_msg = "(Fixed 0.5)"

    c_auc, c_acc, _ = compute_metrics(c_true, c_pred, c_thresholds)

    y_true_oh = np.eye(3)[y_true_idx]
    aucs = []
    for k in range(3):
        yt = y_true_oh[:, k]
        yp = y_prob[:, k]
        if len(np.unique(yt)) > 1: aucs.append(roc_auc_score(yt, yp))
    y_auc = float(np.mean(aucs)) if aucs else 0.5
    y_acc = accuracy_score(y_true_idx, y_pred_idx)
    y_f1 = f1_score(y_true_idx, y_pred_idx, average="macro", zero_division=0)

    print(f"🌟 [{prefix} {epoch_idx}] Loss: {avg_loss:.4f} | Disease AUC: {y_auc:.4f} | Concept AUC: {c_auc:.4f}")
    return {"loss": avg_loss, "auc_y": y_auc, "acc_y": y_acc, "f1_y": y_f1, "auc_c": c_auc, "acc_c": c_acc}


def main():
    set_seed(42)
    print(f"SkinCon Inception | Device: {DEVICE}")
    print("Per-Concept Bottleneck + Local Concept Branch")

    train_loader, val_loader, test_loader, meta = get_skincon_loaders(DATA_ROOT, BATCH_SIZE)
    pw_c = compute_pos_weight(train_loader, 'c').to(DEVICE)

    global criterion_c, criterion_y
    criterion_c = nn.BCEWithLogitsLoss(reduction='none', pos_weight=pw_c)
    criterion_y = nn.CrossEntropyLoss(label_smoothing=0.1)

    model = KHACBM(
        n_concepts=meta['n_concepts'],
        n_tasks=meta['n_targets'],
        freeze_backbone=False
    ).to(DEVICE)


    param_groups = [
        {'params': model.backbone.parameters(), 'lr': LR_BACKBONE},
        {'params': [p for n, p in model.named_parameters() if "backbone" not in n], 'lr': LR_HEAD}
    ]
    optimizer = optim.Adam(param_groups, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True)

    best_score = -1e9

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
            imgs = imgs.to(DEVICE)
            c = c.to(DEVICE)
            y_idx = y_idx.to(DEVICE)

            optimizer.zero_grad()
            c_out, y_out, _ = model(imgs)

            loss_c = masked_bce_with_logits(c_out, c, criterion_c)
            loss_y = criterion_y(y_out, y_idx)

            # Loss: Concept + 2.0 * Disease
            loss = loss_c + LAMBDA_Y * loss_y
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_loss += loss.item()

            if i % 20 == 0:
                print(f"Ep {epoch} [{i}/{len(train_loader)}] Loss: {loss.item():.4f}")

        val_res = validate(model, val_loader, epoch, use_dynamic=True)

        current_score = val_res["auc_y"]
        scheduler.step(current_score)

        if current_score > best_score:
            best_score = current_score
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"🏆 Best Model Saved: Disease AUC={best_score:.4f}")

        # Logging
        pd.DataFrame([{
            "epoch": epoch,
            "loss": train_loss / max(len(train_loader), 1),
            "val_loss": val_res["loss"],
            "val_auc_y": val_res["auc_y"],
            "val_acc_y": val_res["acc_y"],
            "val_f1_y": val_res["f1_y"],
            "val_auc_c": val_res["auc_c"],
            "val_acc_c": val_res["acc_c"],
            "score": current_score
        }]).to_csv(LOG_PATH, mode='a', header=not os.path.exists(LOG_PATH), index=False)

    print("\n🏁 Final Test (Fixed Threshold 0.5)...")
    model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))
    test_res = validate(model, test_loader, "TEST", use_dynamic=False)

    print("\n=============================================")
    print("FINAL RESULTS (Structure Aligned)")
    print("=============================================")
    print(f"[Disease Diagnosis]")
    print(f"AUC      : {test_res['auc_y'] * 100:.2f}%")
    print(f"Accuracy : {test_res['acc_y'] * 100:.2f}%")
    print(f"F1-score : {test_res['f1_y'] * 100:.2f}%")
    print("---------------------------------------------")
    print(f"[Concept Detection]")
    print(f"AUC      : {test_res['auc_c'] * 100:.2f}%")
    print(f"Accuracy : {test_res['acc_c'] * 100:.2f}%")
    print("=============================================")


if __name__ == "__main__":
    main()
