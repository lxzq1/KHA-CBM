import os
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
import pandas as pd

from data.dataset_skincon import get_skincon_loaders
from models.kha_cbm_SkinCon import KHACBM

os.environ['TORCH_HOME'] = '/root/autodl-tmp/torch_cache'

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
LAMBDA_Y = 2.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    for imgs, c_true, y_idx in loader:
        imgs, c_true, y_idx = imgs.to(DEVICE), c_true.to(DEVICE), y_idx.to(DEVICE)
        c_logits, y_logits, _ = model(imgs)

        loss_c = masked_bce_with_logits(c_logits, c_true, criterion_c)
        loss_y = criterion_y(y_logits, y_idx)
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

    c_thresholds = find_optimal_thresholds(c_true, c_pred) if use_dynamic else 0.5
    c_auc, c_acc, _ = compute_metrics(c_true, c_pred, c_thresholds)

    y_true_oh = np.eye(3)[y_true_idx]
    aucs = [roc_auc_score(y_true_oh[:, k], y_prob[:, k]) for k in range(3) if len(np.unique(y_true_oh[:, k])) > 1]
    y_auc = float(np.mean(aucs)) if aucs else 0.5
    y_acc = accuracy_score(y_true_idx, y_pred_idx)
    y_f1 = f1_score(y_true_idx, y_pred_idx, average="macro", zero_division=0)

    print(f"🌟 [{prefix} {epoch_idx}] Loss: {avg_loss:.4f} | Disease AUC: {y_auc:.4f} | Concept AUC: {c_auc:.4f}")
    return {"loss": avg_loss, "auc_y": y_auc, "acc_y": y_acc, "f1_y": y_f1, "auc_c": c_auc, "acc_c": c_acc}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="full", choices=["full", "wo_kg", "wo_hg", "wo_concept"])
    parser.add_argument("--data_root", type=str, default=r"/root/autodl-tmp/skincon")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    SAVE_PATH = f"best_skincon_{args.mode}_seed{args.seed}.pth"
    LOG_PATH = f"log_skincon_{args.mode}.csv"

    print("="*60)
    print(f"🚀 [SkinCon] 启动实验 | 模式: {args.mode.upper()} | Device: {DEVICE}")
    print("="*60)

    train_loader, val_loader, test_loader, meta = get_skincon_loaders(args.data_root, args.batch_size)
    pw_c = compute_pos_weight(train_loader, 'c').to(DEVICE)

    global criterion_c, criterion_y
    criterion_c = nn.BCEWithLogitsLoss(reduction='none', pos_weight=pw_c)
    criterion_y = nn.CrossEntropyLoss(label_smoothing=0.1)

    model = KHACBM(n_concepts=meta['n_concepts'], n_tasks=meta['n_targets'], mode=args.mode).to(DEVICE)

    param_groups = [
        {'params': model.backbone.parameters(), 'lr': 2e-5},
        {'params': [p for n, p in model.named_parameters() if "backbone" not in n], 'lr': 1e-4}
    ]
    optimizer = optim.Adam(param_groups, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True)

    best_score = -1e9

    for epoch in range(1, args.epochs + 1):
        if epoch <= 3:
            for p in model.backbone.parameters(): p.requires_grad = False
            optimizer.param_groups[0]['lr'] = 0.0
        else:
            for p in model.backbone.parameters(): p.requires_grad = True
            optimizer.param_groups[0]['lr'] = 2e-5

        model.train()
        train_loss = 0.0

        for i, (imgs, c, y_idx) in enumerate(train_loader):
            imgs, c, y_idx = imgs.to(DEVICE), c.to(DEVICE), y_idx.to(DEVICE)

            optimizer.zero_grad()
            c_out, y_out, _ = model(imgs)

            loss = masked_bce_with_logits(c_out, c, criterion_c) + LAMBDA_Y * criterion_y(y_out, y_idx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_loss += loss.item()

        val_res = validate(model, val_loader, epoch, use_dynamic=True)
        current_score = val_res["auc_y"]
        scheduler.step(current_score)

        if current_score > best_score:
            best_score = current_score
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"🏆 Best [{args.mode}] Model Saved: Disease AUC={best_score:.4f}")

        pd.DataFrame([{
            "epoch": epoch, "loss": train_loss / max(len(train_loader), 1),
            "val_auc_y": val_res["auc_y"], "val_acc_y": val_res["acc_y"], "val_f1_y": val_res["f1_y"],
            "val_auc_c": val_res["auc_c"], "val_acc_c": val_res["acc_c"],
        }]).to_csv(LOG_PATH, mode='a', header=not os.path.exists(LOG_PATH), index=False)

    print(f"\n🏁 Final Test for [{args.mode.upper()}]...")
    model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))
    test_res = validate(model, test_loader, "TEST", use_dynamic=False)

    print("\n" + "="*50)
    print(f"🏆 SKINCON RESULTS | MODE: {args.mode.upper()}")
    print("="*50)
    print(f"[Disease] AUC: {test_res['auc_y']*100:.2f}% | ACC: {test_res['acc_y']*100:.2f}% | F1: {test_res['f1_y']*100:.2f}%")
    print(f"[Concept] AUC: {test_res['auc_c']*100:.2f}% | ACC: {test_res['acc_c']*100:.2f}%")
    print("="*50)

if __name__ == "__main__":
    main()