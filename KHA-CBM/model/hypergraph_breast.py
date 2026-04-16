import torch
import torch.nn as nn
import torch.nn.functional as F


def build_weak_kg_adjacency(concept_names, strength=0.2):
    n = len(concept_names)
    name_to_i = {name: i for i, name in enumerate(concept_names)}
    A = torch.eye(n)

    def link(a, b, w):
        if a in name_to_i and b in name_to_i:
            i, j = name_to_i[a], name_to_i[b]
            A[i, j] = max(A[i, j].item(), w)
            A[j, i] = max(A[j, i].item(), w)

    link("IRS", "NCM", strength)
    link("NCM", "PF", strength * 0.8)
    link("IRS", "CAL", strength * 0.6)
    link("NCM", "HH", strength * 0.6)
    link("ST", "PF", strength * 0.5)

    row_sum = A.sum(dim=1, keepdim=True).clamp_min(1.0)
    return A / row_sum


class HypergraphReasoning(nn.Module):
    def __init__(
        self,
        n_concepts,
        concept_names=None,
        in_channels=2048,
        hidden_dim=512,
        n_hyperedges=8,
        dropout=0.1,
        kg_strength=0.2,
        use_hg=True,
        use_kg=True,
    ):
        super().__init__()
        self.n_concepts = n_concepts
        self.use_hg = use_hg
        self.use_kg = use_kg
        self.concept_names = concept_names or [f"c{i}" for i in range(n_concepts)]

        self.dim_reduction = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        if self.use_hg:
            self.n_hyperedges = n_hyperedges
            self.H_logits = nn.Parameter(torch.randn(n_concepts, n_hyperedges) * 0.01)
            self.We = nn.Parameter(torch.ones(n_hyperedges))
            self.W_hg = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.dropout = nn.Dropout(dropout)

        if self.use_kg:
            A_kg = build_weak_kg_adjacency(self.concept_names, strength=kg_strength)
            self.register_buffer("A_kg", A_kg)
            self.W_kg = nn.Linear(hidden_dim, hidden_dim, bias=False)

        if self.use_hg and self.use_kg:
            self.beta = nn.Parameter(torch.tensor(0.5))

        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, z_raw):
        """
        z_raw: [B, M, Cin]
        return: [B, M, hidden_dim]
        """
        B, K, Cin = z_raw.shape
        z = self.dim_reduction(z_raw)  # [B, M, hidden_dim]

        z_hg = None
        z_kg = None

        if self.use_hg:
            H = torch.sigmoid(self.H_logits)  # [M, E]
            Dv = H.sum(dim=1).clamp_min(1e-6)
            De = H.sum(dim=0).clamp_min(1e-6)

            Dv_inv_sqrt = 1.0 / torch.sqrt(Dv)
            De_inv = 1.0 / De

            z_v = z * Dv_inv_sqrt.view(1, K, 1)
            z_he = torch.matmul(H.t(), z_v)  # [B, E, C]
            z_he = z_he * self.We.view(1, -1, 1) * De_inv.view(1, -1, 1)
            z_he = F.relu(z_he)
            z_he = self.dropout(z_he)

            z_hg = torch.matmul(H, z_he)  # [B, M, C]
            z_hg = self.W_hg(z_hg * Dv_inv_sqrt.view(1, K, 1))

        if self.use_kg:
            z_kg = torch.matmul(self.A_kg.unsqueeze(0).expand(B, -1, -1), z)
            z_kg = self.W_kg(z_kg)
            z_kg = F.relu(z_kg, inplace=True)

        if self.use_hg and self.use_kg:
            beta = torch.sigmoid(self.beta)
            z_ref = (1 - beta) * z_hg + beta * z_kg
        elif self.use_hg:
            z_ref = z_hg
        elif self.use_kg:
            z_ref = z_kg
        else:
            z_ref = z

        return self.norm(z_ref)