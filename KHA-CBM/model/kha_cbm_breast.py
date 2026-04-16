import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50
import math
from models.modules.hypergraph_breast import HypergraphReasoning


class ResNetFeatureExtractor(nn.Module):
    def __init__(self, freeze=False, weights_path=r"/root/autodl-tmp/KHA_project/resnet50-0676ba61.pth"):
        super().__init__()
        base = resnet50(weights=None)
        if os.path.exists(weights_path):
            base.load_state_dict(torch.load(weights_path, map_location='cpu'))
        self.layers = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool, base.layer1, base.layer2,
                                    base.layer3, base.layer4)
        if freeze:
            for p in self.layers.parameters(): p.requires_grad = False

    def forward(self, x):
        return self.layers(x)


class ConceptComplementModule(nn.Module):
    def __init__(self, in_dim=2048, bank_size=50, proj_dim=512):
        super().__init__()
        self.projector = nn.Sequential(nn.Linear(in_dim, proj_dim), nn.Tanh())
        self.bank = nn.Parameter(torch.randn(bank_size, proj_dim))
        self.out_proj = nn.Linear(proj_dim, 1)

    def forward(self, global_feat):
        T = self.projector(global_feat)
        sim = torch.mm(F.normalize(T, p=2, dim=1), F.normalize(self.bank, p=2, dim=1).t())
        return self.out_proj(torch.mm(F.softmax(sim, dim=1), self.bank))


class PerConceptAttention(nn.Module):
    def __init__(self, dim=512, n_concepts=22):
        super().__init__()
        self.dim = dim
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.ln = nn.LayerNorm(dim)

    def forward(self, queries, img_tokens):
        Q, K, V = self.q_proj(queries), self.k_proj(img_tokens), self.v_proj(img_tokens)
        attn = torch.softmax(torch.matmul(Q, K.transpose(-2, -1)) / (self.dim ** 0.5), dim=-1)
        return self.ln(self.out_proj(torch.matmul(attn, V)) + queries), attn


class CosineLinear(nn.Module):
    def __init__(self, in_features, out_features, sigma=True):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.sigma = nn.Parameter(torch.Tensor(1)) if sigma else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.sigma is not None: nn.init.constant_(self.sigma, 10)

    def forward(self, input):
        cosine = F.linear(F.normalize(input, p=2, dim=1), F.normalize(self.weight, p=2, dim=1))
        return cosine * self.sigma if self.sigma is not None else cosine


class KHACBM(nn.Module):
    def __init__(self, n_concepts, n_tasks, concept_names=None, proj_dim=512, freeze_backbone=False, mode="full"):
        super().__init__()
        self.mode = mode
        self.backbone = ResNetFeatureExtractor(freeze=freeze_backbone)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.img_proj = nn.Linear(2048, proj_dim)
        self.adapters = nn.ModuleList([nn.Linear(2048, proj_dim) for _ in range(n_concepts)])
        self.attention = PerConceptAttention(dim=proj_dim, n_concepts=n_concepts)

        use_hg = (self.mode != "wo_hg")
        use_kg = (self.mode != "wo_kg")
        self.hypergraph = HypergraphReasoning(
            n_concepts=n_concepts,
            concept_names=concept_names,
            in_channels=proj_dim,
            hidden_dim=512,
            use_hg=use_hg,
            use_kg=use_kg
        )
        self.bottlenecks = nn.ModuleList([nn.Linear(512, 1) for _ in range(n_concepts)])

        self.decision_layer = nn.Sequential(
            nn.Linear(n_concepts * 512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, n_tasks)
        )

    def forward(self, x, epoch=None):
        spatial_feats = self.backbone(x)
        global_feat = self.global_pool(spatial_feats).flatten(1)
        img_tokens = self.img_proj(spatial_feats.flatten(2).transpose(1, 2))
        queries = torch.cat([adapter(global_feat).unsqueeze(1) for adapter in self.adapters], dim=1)

        if self.mode == "wo_concept":
            concept_feats, attn = queries, None
        else:
            concept_feats, attn = self.attention(queries, img_tokens)

        concept_feats_refined = self.hypergraph(concept_feats)  # [B, M, 512]

        # Concept predictor
        c_logits = torch.cat(
            [bn(concept_feats_refined[:, i, :]) for i, bn in enumerate(self.bottlenecks)],
            dim=1
        )  # [B, M]

        c_probs = torch.sigmoid(c_logits)  # [B, M]

        # Explicit concept gating
        gated_feats = concept_feats_refined * c_probs.unsqueeze(-1)  # [B, M, 512]

        # Disease classifier
        decision_input = gated_feats.flatten(1)  # [B, M*512]
        y_logits = self.decision_layer(decision_input)

        return c_logits, y_logits, gated_feats