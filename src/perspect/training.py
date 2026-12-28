"""Training loops for every model, including specialists and Meta-Fusion."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from perspect.losses import info_nce_loss, pairwise_csc_loss, pairwise_cspc_loss
from perspect.models import FusionMLP, MetaFusionWrapper, STAMPRec
from perspect.sessions import SessionDataset, SessionSample, collate


def train_model(
    model: nn.Module,
    loader: DataLoader,
    name: str,
    device: torch.device,
    epochs: int,
    lr: float,
    mode: str = "ce",
    lambda_cl: float = 0.1,
    lambda_csc: float = 0.1,
    lambda_cspc: float = 0.05,
    temperature: float = 0.2,
    weight_decay: float = 0.0,
    grad_clip: Optional[float] = None,
) -> nn.Module:
    print(f"\n=== {name} ===")
    model.to(device)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    ce_loss = nn.CrossEntropyLoss()
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = tot_ce = tot_cl = tot_csc = tot_cspc = 0.0
        cnt = 0
        skipped = 0
        for batch in loader:
            if batch is None:
                continue
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad()
            cl = torch.tensor(0.0, device=device)
            csc = torch.tensor(0.0, device=device)
            cspc = torch.tensor(0.0, device=device)

            if mode == "cl4srec":
                logits, z1, z2 = model(batch, compute_contrastive=True)
                cl = info_nce_loss(z1, z2, temperature)
                loss_extra = lambda_cl * cl
            elif mode == "transformer":
                logits, z1, z2, masked_logits = model(batch, compute_contrastive=True)
                cl = info_nce_loss(z1, z2, temperature) + 0.2 * ce_loss(masked_logits, batch["target"])
                loss_extra = lambda_cl * cl
            elif mode in {"simple_fusion", "csc", "cspc", "persona_feature"}:
                logits, sub_embs = model(batch, return_sub_embs=True)
                loss_extra = torch.tensor(0.0, device=device)
                if mode == "csc":
                    csc = pairwise_csc_loss(sub_embs, temperature)
                    loss_extra = loss_extra + lambda_csc * csc
                elif mode == "cspc":
                    # CSPC extends CSC: keep same-session specialist alignment, add persona positives.
                    csc = pairwise_csc_loss(sub_embs, temperature)
                    raw_cspc = pairwise_cspc_loss(sub_embs, batch["persona"], batch["user_id"], temperature)
                    if raw_cspc is None:
                        skipped += 1
                        raw_cspc = torch.tensor(0.0, device=device)
                    cspc = raw_cspc
                    loss_extra = loss_extra + lambda_csc * csc + lambda_cspc * cspc
            else:
                logits = model(batch)[0]
                loss_extra = torch.tensor(0.0, device=device)

            ce = ce_loss(logits, batch["target"])
            loss = ce + loss_extra
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

            tot_loss += loss.item()
            tot_ce += ce.item()
            tot_cl += cl.item() if torch.is_tensor(cl) else 0.0
            tot_csc += csc.item() if torch.is_tensor(csc) else 0.0
            tot_cspc += cspc.item() if torch.is_tensor(cspc) else 0.0
            cnt += 1
        if cnt:
            print(
                f"Ep{ep}: totalL={tot_loss / cnt:.3f} CE={tot_ce / cnt:.3f} "
                f"CL={tot_cl / cnt:.3f} CSC={tot_csc / cnt:.3f} CSPC={tot_cspc / cnt:.3f} "
                f"({cnt} batches, skipped_cspc={skipped})"
            )
        else:
            print(f"Ep{ep}: no usable batches")
    return model


def make_specialist_key(cat: str, loc: str) -> str:
    return f"{cat}__{loc}"


def specialist_segments(train_sessions: List[SessionSample]) -> Dict[str, List[SessionSample]]:
    seg = defaultdict(list)
    for s in train_sessions:
        seg[make_specialist_key(s.target_cat, s.target_loc)].append(s)
    return dict(seg)


def train_specialists(
    train_sessions: List[SessionSample],
    num_items: int,
    emb_dim: int,
    mask_token: int,
    max_len: int,
    batch_size: int,
    epochs: int,
    lr: float,
    device: torch.device,
    seed: int,
    collate_fn: Callable = collate,
) -> Dict[str, STAMPRec]:
    print("\n" + "=" * 50)
    print("--- Pretraining category-locality specialists ---")
    print("=" * 50)
    experts = {}
    segs = specialist_segments(train_sessions)
    for key in sorted(segs.keys()):
        ss = segs[key]
        if len(ss) < batch_size:
            print(f"Skipping specialist {key}: only {len(ss)} sessions (< batch size)")
            continue
        print(f"Training specialist {key}: {len(ss)} target-segment sessions")
        ds = SessionDataset(ss, max_len=max_len, mask_token=mask_token, augment_views=False)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        model = STAMPRec(num_items, emb_dim)
        model = train_model(model, dl, f"Specialist {key}", device, epochs, lr, mode="ce")
        experts[key] = model
    if not experts:
        raise RuntimeError("No specialists were trained. Check segments / batch size.")
    return experts


def build_meta_fusion_training_data(
    train_sessions: List[SessionSample],
    train_items: set,
    experts: Dict[str, STAMPRec],
    n_neg: int,
    max_cases: Optional[int],
    seed: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    X, y = [], []
    sessions = train_sessions.copy()
    rng.shuffle(sessions)
    if max_cases:
        sessions = sessions[:max_cases]
    train_items_list = sorted(train_items)
    for s in sessions:
        if len(s.seq) < 2:
            continue
        tgt, inp = s.seq[-1], s.seq[:-1]
        if tgt not in train_items:
            continue
        neg_pool = [x for x in train_items_list if x != tgt]
        if len(neg_pool) < n_neg:
            continue
        cands = rng.sample(neg_pool, n_neg) + [tgt]
        for c in cands:
            X.append([ex.score_dict(inp, [c], device).get(c, 0.0) for ex in experts.values()])
            y.append(1.0 if c == tgt else 0.0)
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def train_meta_fusion(
    train_sessions: List[SessionSample],
    train_items: set,
    experts: Dict[str, STAMPRec],
    device: torch.device,
    batch_size: int,
    epochs: int,
    lr: float,
    seed: int,
    max_cases: Optional[int] = 20000,
) -> MetaFusionWrapper:
    print("\n=== Meta-Fusion training ===")
    X, y = build_meta_fusion_training_data(
        train_sessions=train_sessions,
        train_items=train_items,
        experts=experts,
        n_neg=19,
        max_cases=max_cases,
        seed=seed,
        device=device,
    )
    if len(X) == 0:
        raise RuntimeError("No meta-fusion training data generated.")
    fusion = FusionMLP(len(experts)).to(device)
    opt = optim.Adam(fusion.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    n_batches = math.ceil(len(X) / batch_size)
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        idx = rng.permutation(len(X))
        epoch_loss = 0.0
        fusion.train()
        for start in range(0, len(X), batch_size):
            ids = idx[start : start + batch_size]
            xb = torch.tensor(X[ids], dtype=torch.float32, device=device)
            yb = torch.tensor(y[ids], dtype=torch.float32, device=device)
            opt.zero_grad()
            out = fusion(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
        print(f"Fusion MLP Epoch {ep}, Loss: {epoch_loss / n_batches:.4f}")
    return MetaFusionWrapper(experts, fusion, device)
