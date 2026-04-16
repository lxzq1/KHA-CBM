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
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from torch.utils.data import WeightedRandomSampler
from data.dataset_derm7pt import get_derm7pt_loaders
from models.kha_cbm_derm7pt import KHACBM
import torch.nn.functional as F

os.environ['TORCH_HOME'] = '/root/autodl-tmp/torch_cache'

BATCH_SIZE = 32
LR_HEAD = 1e-4
LR_BACKBONE = 2e-5
EPOCHS = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WEIGHT_DECAY = 1e-4
LAMBDA_C = 1.0
LAMBDA_Y = 5.0

DATA_ROOT = r"/root/autodl-tmp/Derm7pt"
SAVE_PATH = "model_seed42.pth"
LOG_PATH = "training_log_derm7pt.csv"


class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: logits [B, C], targets: class indices [B]
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)  # 预测正确的概率
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean': return focal_loss.mean()
        return focal_loss.sum()

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true, y_pred, thresholds=0.5):
    aucs = []
    n_classes = y_pred.shape[1]

    try:
        if n_classes == 2:
            auc = roc_auc_score(y_true, y_pred[:, 1])
            aucs.append(auc)
        else:
            y_true_oh = np.eye(n_classes)[y_true]
            for i in range(n_classes):
                if len(np.unique(y_true_oh[:, i])) > 1:
                    aucs.append(roc_auc_score(y_true_oh[:, i], y_pred[:, i]))
    except:
        aucs.append(0.5)

    best_f1 = 0
    best_acc = 0
    best_thresh = 0.5

    if n_classes == 2:
        probs = y_pred[:, 1]
        # 在 0.1 到 0.8 之间搜索，步长 0.05
        for th in np.arange(0.1, 0.85, 0.05):
            y_bin = (probs > th).astype(int)
            f1 = f1_score(y_true, y_bin, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_acc = accuracy_score(y_true, y_bin)
                best_thresh = th

    else:
        # 多分类维持原样
        y_pred_idx = y_pred.argmax(axis=1)
        best_acc = accuracy_score(y_true, y_pred_idx)
        best_f1 = f1_score(y_true, y_pred_idx, average='macro', zero_division=0)

    return (float(np.mean(aucs)) if aucs else 0.5, best_acc, best_f1)


def compute_pos_weight(loader):
    print("⚖️ 计算概念权重...")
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
    c_true_list, c_pred_list = [], []
    y_true_list, y_prob1_list = [], []

    total_loss = 0.0
    steps = 0
    prefix = "Val" if epoch_idx != "TEST" else "Test"

    print(f"🔍 [{prefix} {epoch_idx}] Validating...")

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

        # losses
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

    # ===== disease metrics =====
    y_true = np.concatenate(y_true_list, axis=0)
    y_prob1 = np.concatenate(y_prob1_list, axis=0)


    if len(np.unique(y_true)) < 2:
        y_auc = 0.5
    else:
        y_auc = float(roc_auc_score(y_true, y_prob1))

    y_hat = (y_prob1 >= 0.5).astype(np.int32)
    y_acc = float(accuracy_score(y_true, y_hat))
    y_f1 = float(f1_score(y_true, y_hat, zero_division=0))


    c_true_all = np.concatenate(c_true_list, axis=0)  # [N, K]
    c_pred_all = np.concatenate(c_pred_list, axis=0)  # [N, K]

    aucs = []
    accs = []
    c_hat_all = (c_pred_all >= 0.5).astype(np.int32)

    valid_k = 0
    for j in range(c_true_all.shape[1]):
        yt = c_true_all[:, j]
        yp = c_pred_all[:, j]

        if len(np.unique(yt)) < 2:
            continue

        valid_k += 1
        aucs.append(roc_auc_score(yt, yp))
        accs.append(float((c_hat_all[:, j] == yt).mean()))

    c_auc = float(np.mean(aucs)) if valid_k > 0 else 0.5
    c_acc = float(np.mean(accs)) if valid_k > 0 else 0.0

    print(f"🌟 [{prefix} {epoch_idx}] Loss:{avg_loss:.4f}")
    print(f"   >>> Disease: AUC={y_auc:.4f} | ACC={y_acc:.4f} | F1={y_f1:.4f}")
    print(f"   >>> Concept: AUC={c_auc:.4f} | ACC={c_acc:.4f} (skip-degenerate, used {valid_k}/{c_true_all.shape[1]})")

    return {
        "loss": avg_loss,
        "auc_y": y_auc,
        "acc_y": y_acc,
        "f1_y": y_f1,
        "auc_c": c_auc,
        "acc_c": c_acc,
        "valid_concepts": valid_k,
    }

MIXUP_ALPHA = 0.4

def main():
    set_seed(42)
    print(f"🚀 Derm7pt KHA-CBM 训练启动 (5指标版) | Device: {DEVICE}")
    train_loader, val_loader, test_loader, meta = get_derm7pt_loaders(DATA_ROOT, BATCH_SIZE)

    train_ds = train_loader.dataset

    print("⚖️ 正在计算采样权重 (WeightedSampler)...")

    y_train_indices = [train_ds[i][2].item() for i in range(len(train_ds))]
    y_train_indices = np.array(y_train_indices)

    class_counts = np.bincount(y_train_indices)
    print(f"   >>> 训练集分布: Nevus={class_counts[0]}, Melanoma={class_counts[1]}")

    class_weights = 1. / class_counts
    sample_weights = class_weights[y_train_indices]
    sample_weights = torch.from_numpy(sample_weights).double()

    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    print(" 正在应用 WeightedRandomSampler 重建 Train Loader...")
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,  # <--- 注入核心药剂
        shuffle=False,  # <--- 必须为 False
        num_workers=4,
        pin_memory=True
    )
    # 2. Loss
    pw_c = compute_pos_weight(train_loader).to(DEVICE)
    global criterion_c, criterion_y
    criterion_c = nn.BCEWithLogitsLoss(reduction='none', pos_weight=pw_c)
    criterion_y = nn.CrossEntropyLoss(label_smoothing=0.02)
    # 3. 模型
    print(f"构建模型: n_concepts={meta['n_concepts']}, n_targets={meta['n_targets']}")
    model = KHACBM(
        n_concepts=meta['n_concepts'],
        n_tasks=meta['n_targets'],
        freeze_backbone=False
    ).to(DEVICE)

    # 4. 优化器
    param_groups = [
        {'params': model.backbone.parameters(), 'lr': LR_BACKBONE},
        {'params': [p for n, p in model.named_parameters() if "backbone" not in n], 'lr': LR_HEAD}
    ]
    optimizer = optim.AdamW(param_groups, weight_decay=1e-2)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)

    PRETRAIN_C_EPOCHS = 2
    ALPHA_C_IN_SCORE = 0.1
    LAMBDA_C_PRETRAIN = 1.5
    LAMBDA_C_JOINT = 0.5
    LAMBDA_Y_JOINT = 5.0
    best_score = -1e9

    for epoch in range(1, EPOCHS + 1):
        if epoch <= 3:
            for p in model.backbone.parameters():
                p.requires_grad = False
            optimizer.param_groups[0]['lr'] = 0.0
        else:
            for p in model.backbone.parameters():
                p.requires_grad = True
            optimizer.param_groups[0]['lr'] = LR_BACKBONE

        model.train()
        train_loss = 0.0

        for i, (imgs, c, y_idx) in enumerate(train_loader):
            imgs, c, y_idx = imgs.to(DEVICE), c.to(DEVICE), y_idx.to(DEVICE)
            optimizer.zero_grad()

            use_mixup = (epoch > PRETRAIN_C_EPOCHS) and (np.random.rand() < 0.5)  # 50% 概率触发

            if use_mixup:
                lam = np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA)

                index = torch.randperm(imgs.size(0)).to(DEVICE)

                mixed_imgs = lam * imgs + (1 - lam) * imgs[index]

                c_a, c_b = c, c[index]
                y_a, y_b = y_idx, y_idx[index]

                c_logits, y_logits, _ = model(mixed_imgs, epoch=epoch)

                loss_c = lam * criterion_c(c_logits, c_a).mean() + \
                         (1 - lam) * criterion_c(c_logits, c_b).mean()

                loss_y = lam * criterion_y(y_logits, y_a) + \
                         (1 - lam) * criterion_y(y_logits, y_b)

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

            if i % 10 == 0:
                print(f"Ep {epoch} [{i}/{len(train_loader)}] L:{loss.item():.3f}")

        val_res = validate(model, val_loader, epoch, lambda_c=val_lambda_c, lambda_y=val_lambda_y)
        current_score = float(val_res["auc_y"] + ALPHA_C_IN_SCORE * val_res["auc_c"])

        if current_score > best_score:
            best_score = current_score
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"🏆 Best Saved: mix={best_score:.4f} (auc_y={val_res['auc_y']:.4f}, auc_c={val_res['auc_c']:.4f})")

        scheduler.step(current_score)

        pd.DataFrame([{
            "epoch": epoch,
            "loss": train_loss / len(train_loader),
            "val_loss": val_res["loss"],
            "val_auc_y": val_res["auc_y"],
            "val_acc_y": val_res["acc_y"],
            "val_f1_y": val_res["f1_y"],
            "val_auc_c": val_res["auc_c"],
            "val_acc_c": val_res["acc_c"],
            "val_score_mix": current_score,
        }]).to_csv(LOG_PATH, mode='a', header=not os.path.exists(LOG_PATH), index=False)

    print("\n🏁 Final Test...")
    model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))
    test_res = validate(model, test_loader, "TEST", lambda_c=1.0, lambda_y=1.0)


    print("\n=============================================")
    print("✅ DERM7PT FINAL RESULTS (5 Metrics)")
    print("=============================================")
    print(f"[Disease Diagnosis]")
    print(f"AUC      : {test_res['auc_y']*100:.2f}%")
    print(f"Accuracy : {test_res['acc_y']*100:.2f}%")
    print(f"F1-score : {test_res['f1_y']*100:.2f}%")
    print("---------------------------------------------")
    print(f"[Concept Detection]")
    print(f"AUC      : {test_res['auc_c']*100:.2f}%")
    print(f"Accuracy : {test_res['acc_c']*100:.2f}%")




if __name__ == "__main__":
    main()