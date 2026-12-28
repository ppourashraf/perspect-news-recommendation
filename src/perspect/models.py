"""Session encoders, baselines, specialists and fusion models."""

from __future__ import annotations

import copy
from collections import Counter
from typing import Dict, List, Optional

import torch
import torch.nn as nn


class STAMPEncoder(nn.Module):
    def __init__(self, num_items: int, emb_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(num_items + 2, emb_dim, padding_idx=0)
        self.W_s = nn.Linear(emb_dim, emb_dim)
        self.W_l = nn.Linear(emb_dim, emb_dim)

    @property
    def out_dim(self) -> int:
        return self.embedding.embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        if x.size(1) == 0:
            return torch.zeros(B, self.out_dim, device=x.device)
        emb = self.embedding(x)
        mask = (x != 0).float().unsqueeze(-1)
        denom = mask.sum(1).clamp_min(1.0)
        M_s = (emb * mask).sum(1) / denom
        lengths = (x != 0).sum(1)
        last_idx = (lengths - 1).clamp_min(0)
        last_emb = emb[torch.arange(B, device=x.device), last_idx]
        return torch.tanh(self.W_s(M_s)) + torch.tanh(self.W_l(last_emb))


class STAMPRec(nn.Module):
    def __init__(self, num_items: int, emb_dim: int):
        super().__init__()
        self.encoder = STAMPEncoder(num_items, emb_dim)
        self.classifier = nn.Linear(emb_dim, num_items + 1)

    def forward(self, batch: Dict[str, torch.Tensor], **kwargs):
        emb = self.encoder(batch["input"])
        return (self.classifier(emb),)

    def score_dict(self, session: List[int], candidates: List[int], device: torch.device, **kwargs) -> Dict[int, float]:
        self.eval()
        with torch.no_grad():
            x = torch.tensor(session, dtype=torch.long, device=device).unsqueeze(0)
            emb = self.encoder(x)
            logits = self.classifier(emb).flatten()
            return {item: logits[item].item() for item in candidates if item < logits.numel()}


class STAMPCL4SRec(nn.Module):
    def __init__(self, num_items: int, emb_dim: int, proj_dim: int):
        super().__init__()
        self.encoder = STAMPEncoder(num_items, emb_dim)
        self.classifier = nn.Linear(emb_dim, num_items + 1)
        self.proj = nn.Linear(emb_dim, proj_dim)

    def forward(self, batch: Dict[str, torch.Tensor], compute_contrastive: bool = True, **kwargs):
        emb = self.encoder(batch["input"])
        logits = self.classifier(emb)
        if not compute_contrastive:
            return (logits,)
        z1 = self.proj(self.encoder(batch["view1"]))
        z2 = self.proj(self.encoder(batch["view2"]))
        return logits, z1, z2

    def score_dict(self, session: List[int], candidates: List[int], device: torch.device, **kwargs) -> Dict[int, float]:
        self.eval()
        with torch.no_grad():
            x = torch.tensor(session, dtype=torch.long, device=device).unsqueeze(0)
            emb = self.encoder(x)
            logits = self.classifier(emb).flatten()
            return {item: logits[item].item() for item in candidates if item < logits.numel()}


class TransformerMaskedCL(nn.Module):
    def __init__(
        self,
        num_items: int,
        emb_dim: int,
        proj_dim: int,
        max_len: int,
        n_layers: int,
        n_heads: int,
        hidden_dim: int,
        dropout: float,
        mask_token_id: int,
    ):
        super().__init__()
        self.mask_token_id = mask_token_id
        self.item_embedding = nn.Embedding(num_items + 2, emb_dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(max_len + 1, emb_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.classifier = nn.Linear(emb_dim, num_items + 1)
        self.masked_predict = nn.Linear(emb_dim, num_items + 1)
        self.proj = nn.Linear(emb_dim, proj_dim)

    def session_emb(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        if L == 0:
            return torch.zeros(B, self.item_embedding.embedding_dim, device=x.device)
        pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        h = self.item_embedding(x) + self.pos_embedding(pos)
        h = self.encoder(h, src_key_padding_mask=(x == 0))
        lengths = (x != 0).sum(1)
        last_idx = (lengths - 1).clamp_min(0)
        return h[torch.arange(B, device=x.device), last_idx]

    def forward(self, batch: Dict[str, torch.Tensor], compute_contrastive: bool = True, **kwargs):
        emb = self.session_emb(batch["input"])
        logits = self.classifier(emb)
        if not compute_contrastive:
            return (logits,)
        z1 = self.proj(self.session_emb(batch["view1"]))
        z2 = self.proj(self.session_emb(batch["view2"]))
        masked_x = batch["input"].clone()
        mask_pos = (masked_x != 0) & (torch.rand_like(masked_x.float()) < 0.15)
        masked_x[mask_pos] = self.mask_token_id
        masked_logits = self.masked_predict(self.session_emb(masked_x))
        return logits, z1, z2, masked_logits

    def score_dict(self, session: List[int], candidates: List[int], device: torch.device, **kwargs) -> Dict[int, float]:
        self.eval()
        with torch.no_grad():
            x = torch.tensor(session, dtype=torch.long, device=device).unsqueeze(0)
            emb = self.session_emb(x)
            logits = self.classifier(emb).flatten()
            return {item: logits[item].item() for item in candidates if item < logits.numel()}


class GatedFusionLayer(nn.Module):
    def __init__(self, n_views: int, emb_dim: int):
        super().__init__()
        self.n_views = n_views
        self.emb_dim = emb_dim
        self.gate = nn.Linear(n_views * emb_dim, n_views)
        self.fusion = nn.Linear(n_views * emb_dim, emb_dim)

    def forward(self, sub_embs: torch.Tensor) -> torch.Tensor:
        # sub_embs: (B, M, D)
        B, M, D = sub_embs.shape
        concat = sub_embs.reshape(B, M * D)
        gates = torch.sigmoid(self.gate(concat)).unsqueeze(-1)
        gated = (sub_embs * gates).reshape(B, M * D)
        return self.fusion(gated)


class PerspectiveFusionModel(nn.Module):
    def __init__(
        self, num_items: int, emb_dim: int, specialist_keys: List[str], pretrained: Optional[Dict[str, STAMPRec]] = None
    ):
        super().__init__()
        self.specialist_keys = specialist_keys
        self.encoders = nn.ModuleDict()
        for key in specialist_keys:
            enc = STAMPEncoder(num_items, emb_dim)
            if pretrained is not None and key in pretrained:
                enc.load_state_dict(copy.deepcopy(pretrained[key].encoder.state_dict()))
            self.encoders[key] = enc
        self.fusion = GatedFusionLayer(len(specialist_keys), emb_dim)
        self.classifier = nn.Linear(emb_dim, num_items + 1)

    def all_sub_embs(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([self.encoders[k](x) for k in self.specialist_keys], dim=1)

    def fused_emb(self, x: torch.Tensor) -> torch.Tensor:
        return self.fusion(self.all_sub_embs(x))

    def forward(self, batch: Dict[str, torch.Tensor], return_sub_embs: bool = False, **kwargs):
        sub = self.all_sub_embs(batch["input"])
        fused = self.fusion(sub)
        logits = self.classifier(fused)
        if return_sub_embs:
            return logits, sub
        return (logits,)

    def score_dict(self, session: List[int], candidates: List[int], device: torch.device, **kwargs) -> Dict[int, float]:
        self.eval()
        with torch.no_grad():
            x = torch.tensor(session, dtype=torch.long, device=device).unsqueeze(0)
            logits = self.classifier(self.fused_emb(x)).flatten()
            return {item: logits[item].item() for item in candidates if item < logits.numel()}


class PersonaFeatureFusionModel(PerspectiveFusionModel):
    def __init__(self, num_items: int, emb_dim: int, specialist_keys: List[str], n_personas: int, pretrained=None):
        super().__init__(num_items, emb_dim, specialist_keys, pretrained=pretrained)
        self.persona_embedding = nn.Embedding(n_personas, emb_dim)
        self.classifier = nn.Linear(emb_dim * 2, num_items + 1)

    def forward(self, batch: Dict[str, torch.Tensor], return_sub_embs: bool = False, **kwargs):
        sub = self.all_sub_embs(batch["input"])
        fused = self.fusion(sub)
        p = self.persona_embedding(batch["persona"])
        logits = self.classifier(torch.cat([fused, p], dim=1))
        if return_sub_embs:
            return logits, sub
        return (logits,)

    def score_dict(
        self, session: List[int], candidates: List[int], device: torch.device, persona=None, **kwargs
    ) -> Dict[int, float]:
        self.eval()
        with torch.no_grad():
            x = torch.tensor(session, dtype=torch.long, device=device).unsqueeze(0)
            if persona is None:
                persona = 0
            p = torch.tensor([int(persona)], dtype=torch.long, device=device)
            fused = self.fused_emb(x)
            logits = self.classifier(torch.cat([fused, self.persona_embedding(p)], dim=1)).flatten()
            return {item: logits[item].item() for item in candidates if item < logits.numel()}


class FusionMLP(nn.Module):
    def __init__(self, n_experts: int, hidden: int = 24):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_experts, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MetaFusionWrapper:
    def __init__(self, experts: Dict[str, STAMPRec], fusion_mlp: FusionMLP, device: torch.device):
        self.experts = experts
        self.fusion_mlp = fusion_mlp
        self.device = device

    def score_dict(self, session: List[int], candidates: List[int], **kwargs) -> Dict[int, float]:
        self.fusion_mlp.eval()
        feats = []
        for item in candidates:
            row = [ex.score_dict(session, [item], self.device).get(item, 0.0) for ex in self.experts.values()]
            feats.append(row)
        X = torch.tensor(feats, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            scores = self.fusion_mlp(X).detach().cpu().numpy()
        return {item: float(score) for item, score in zip(candidates, scores)}


class EnsembleWrapper:
    def __init__(self, experts: Dict[str, STAMPRec], device: torch.device):
        self.experts = experts
        self.device = device

    def score_dict(self, session: List[int], candidates: List[int], **kwargs) -> Dict[int, float]:
        final = Counter()
        for ex in self.experts.values():
            sc = ex.score_dict(session, candidates, self.device)
            for item, score in sc.items():
                final[item] += score
        n = max(1, len(self.experts))
        return {item: final[item] / n for item in candidates}
