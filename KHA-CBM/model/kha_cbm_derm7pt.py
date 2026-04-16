import torch
import torch.nn as nn
import torch.nn.functional as F


def get_radlex_adjacency(n_concepts):
    adj = torch.eye(n_concepts)

    if n_concepts == 7:
        adj[5, 3] = 1.0
        adj[3, 5] = 1.0

        adj[0, 1] = 1.0
        adj[1, 0] = 1.0

        adj[4, 0] = 0.5
        adj[0, 4] = 0.5

        adj[6, :] = 0.1
        adj[:, 6] = 0.1

    row_sum = adj.sum(dim=1, keepdim=True).clamp_min(1.0)
    adj_norm = adj / row_sum
    return adj_norm


class HypergraphReasoning(nn.Module):
    def __init__(
        self,
        n_concepts,
        in_channels=2048,
        hidden_dim=512,
        n_hyperedges=8,
        dropout=0.1,
        use_hg=True,
        use_kg=True,
    ):
        super().__init__()
        self.n_concepts = n_concepts
        self.use_hg = use_hg
        self.use_kg = use_kg

        self.dim_reduction = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        if self.use_hg:
            self.n_hyperedges = n_hyperedges
            self.H_logits = nn.Parameter(torch.randn(n_concepts, n_hyperedges) * 0.01)
            self.W_v = nn.Linear(hidden_dim, hidden_dim, bias=False)

        if self.use_kg:
            kg_adj = get_radlex_adjacency(n_concepts)
            self.register_buffer("kg_adj", kg_adj)
            self.W_kg = nn.Linear(hidden_dim, hidden_dim, bias=False)

        if self.use_hg and self.use_kg:
            self.beta = nn.Parameter(torch.tensor(0.5))

        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, concept_features):
        """
        concept_features: [B, M, Cin]
        return: [B, M, hidden_dim]
        """
        B, K, Cin = concept_features.shape
        X = self.dim_reduction(concept_features)  # [B, M, hidden_dim]

        X_hg = None
        X_kg = None

        if self.use_hg:
            H = torch.sigmoid(self.H_logits)  # [M, E]
            Dv = H.sum(dim=1).clamp_min(1e-6)
            De = H.sum(dim=0).clamp_min(1e-6)

            Dv_inv_sqrt = 1.0 / torch.sqrt(Dv)
            De_inv = 1.0 / De

            X_v = self.W_v(X)
            X_v_scaled = X_v * Dv_inv_sqrt.view(1, K, 1)

            X_he = torch.matmul(H.t(), X_v_scaled)  # [B, E, C]
            X_he = X_he * De_inv.view(1, self.n_hyperedges, 1)
            X_he = F.relu(X_he)
            X_he = self.dropout(X_he)

            X_hg = torch.matmul(H, X_he)  # [B, M, C]
            X_hg = X_hg * Dv_inv_sqrt.view(1, K, 1)

        if self.use_kg:
            X_kg = torch.matmul(self.kg_adj.unsqueeze(0).expand(B, -1, -1), X)
            X_kg = self.W_kg(X_kg)
            X_kg = F.relu(X_kg)

        if self.use_hg and self.use_kg:
            beta = torch.sigmoid(self.beta)
            X_ref = (1 - beta) * X_hg + beta * X_kg
        elif self.use_hg:
            X_ref = X_hg
        elif self.use_kg:
            X_ref = X_kg
        else:
            X_ref = X

        return self.norm(X_ref)