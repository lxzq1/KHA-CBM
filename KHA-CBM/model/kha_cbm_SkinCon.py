import torch
import torch.nn as nn
import torch.nn.functional as F


def _add_symmetric_edge(adj, i, j, w=1.0):
    adj[i, j] = max(float(adj[i, j]), float(w))
    adj[j, i] = max(float(adj[j, i]), float(w))


def _build_skincon_adjacency():
    K = 22
    adj = torch.eye(K)

    _add_symmetric_edge(adj, 0, 1, 0.90)
    _add_symmetric_edge(adj, 0, 5, 0.75)
    _add_symmetric_edge(adj, 5, 15, 0.95)
    _add_symmetric_edge(adj, 0, 15, 0.70)
    _add_symmetric_edge(adj, 1, 4, 0.85)
    _add_symmetric_edge(adj, 4, 16, 0.75)
    _add_symmetric_edge(adj, 4, 17, 0.75)
    _add_symmetric_edge(adj, 2, 10, 0.95)
    _add_symmetric_edge(adj, 2, 19, 0.70)
    _add_symmetric_edge(adj, 3, 10, 0.80)
    _add_symmetric_edge(adj, 3, 8, 0.65)
    _add_symmetric_edge(adj, 10, 7, 0.85)
    _add_symmetric_edge(adj, 10, 8, 0.75)
    _add_symmetric_edge(adj, 6, 8, 0.95)
    _add_symmetric_edge(adj, 6, 7, 0.85)
    _add_symmetric_edge(adj, 8, 7, 0.90)
    _add_symmetric_edge(adj, 6, 14, 0.80)
    _add_symmetric_edge(adj, 14, 10, 0.70)
    _add_symmetric_edge(adj, 13, 17, 0.65)
    _add_symmetric_edge(adj, 13, 9, 0.60)
    _add_symmetric_edge(adj, 6, 13, 0.55)
    _add_symmetric_edge(adj, 12, 1, 0.75)
    _add_symmetric_edge(adj, 12, 4, 0.65)
    _add_symmetric_edge(adj, 12, 21, 0.60)
    _add_symmetric_edge(adj, 9, 17, 0.80)
    _add_symmetric_edge(adj, 9, 11, 0.60)
    _add_symmetric_edge(adj, 21, 11, 0.90)
    _add_symmetric_edge(adj, 21, 0, 0.55)
    _add_symmetric_edge(adj, 21, 1, 0.60)
    _add_symmetric_edge(adj, 21, 2, 0.70)
    _add_symmetric_edge(adj, 18, 11, 0.70)
    _add_symmetric_edge(adj, 18, 21, 0.55)
    _add_symmetric_edge(adj, 16, 20, 0.85)
    _add_symmetric_edge(adj, 16, 4, 0.70)
    _add_symmetric_edge(adj, 20, 5, 0.55)
    _add_symmetric_edge(adj, 19, 10, 0.75)
    _add_symmetric_edge(adj, 19, 7, 0.60)

    morphology_group = [0, 1, 4, 5, 15]
    wound_group = [6, 7, 8, 10, 14]
    color_group = [16, 17, 18, 19, 20, 21]

    for group, w in [
        (morphology_group, 0.20),
        (wound_group, 0.20),
        (color_group, 0.15),
    ]:
        for i in group:
            for j in group:
                if i != j:
                    adj[i, j] = max(float(adj[i, j]), w)

    return adj


def get_radlex_adjacency(n_concepts):
    adj = torch.eye(n_concepts)
    if n_concepts == 22:
        adj = _build_skincon_adjacency()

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
            Dv = H.sum(dim=1).clamp_min(1e-6)  # [M]
            De = H.sum(dim=0).clamp_min(1e-6)  # [E]

            Dv_inv_sqrt = 1.0 / torch.sqrt(Dv)
            De_inv = 1.0 / De

            X_v = self.W_v(X)  # [B, M, C]
            X_v_scaled = X_v * Dv_inv_sqrt.view(1, K, 1)

            X_he = torch.matmul(H.t(), X_v_scaled)  # [B, E, C]
            X_he = X_he * De_inv.view(1, self.n_hyperedges, 1)
            X_he = F.relu(X_he)
            X_he = self.dropout(X_he)

            X_hg = torch.matmul(H, X_he)  # [B, M, C]
            X_hg = X_hg * Dv_inv_sqrt.view(1, K, 1)

        if self.use_kg:
            X_kg = torch.matmul(self.kg_adj.unsqueeze(0).expand(B, -1, -1), X)  # [B, M, C]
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