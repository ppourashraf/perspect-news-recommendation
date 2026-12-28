"""Ranking metrics and paired tests on fixed candidate sets."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import ttest_rel

from perspect.sessions import EvalCase


def evaluate_model(
    model,
    cases: List[EvalCase],
    top_k_list: List[int],
    device: torch.device,
) -> Tuple[Dict[str, float], Dict[int, List[int]]]:
    hits = Counter()
    ndcg = Counter()
    mrr = 0.0
    session_hits = {k: [] for k in top_k_list}

    if hasattr(model, "eval"):
        model.eval()

    with torch.no_grad():
        for case in cases:
            sc = model.score_dict(
                case.inp,
                case.candidates,
                device=device,
                persona=case.persona,
                user_id=case.user_idx,
            )
            rank = sorted(sc, key=sc.get, reverse=True)
            if case.target in rank:
                pos = rank.index(case.target)
                mrr += 1.0 / (pos + 1)
                for k in top_k_list:
                    hit = int(pos < k)
                    session_hits[k].append(hit)
                    if hit:
                        hits[k] += 1
                        ndcg[k] += 1.0 / math.log2(pos + 2)
            else:
                for k in top_k_list:
                    session_hits[k].append(0)

    n = len(cases)
    res = {"MRR": mrr / n if n else 0.0}
    for k in top_k_list:
        res[f"HR@{k}"] = hits[k] / n if n else 0.0
        res[f"NDCG@{k}"] = ndcg[k] / n if n else 0.0
    print(res)
    return res, session_hits


def paired_ttests(all_hits: Dict[str, Dict[int, List[int]]], top_k_list: List[int], alpha: float = 0.05) -> List[Dict]:
    print("\n" + "=" * 50)
    print("--- All-pairs significance tests on fixed candidate sets ---")
    print("=" * 50)
    rows = []
    for a_name, b_name in itertools.combinations(all_hits.keys(), 2):
        print(f"\n--- Paired T-test: {a_name} vs {b_name} ---")
        for k in top_k_list:
            a = np.asarray(all_hits[a_name][k], dtype=np.float64)
            b = np.asarray(all_hits[b_name][k], dtype=np.float64)
            if a.shape != b.shape or len(a) == 0:
                print(f"[HR@{k}] incompatible/empty arrays; skipped")
                continue
            if np.array_equal(a, b):
                print(f"[HR@{k}] identical; skipped")
                continue
            t, p = ttest_rel(a, b)
            mean_a, mean_b = float(a.mean()), float(b.mean())
            sig = bool(p < alpha)
            direction = f"{a_name} > {b_name}" if mean_a > mean_b else f"{b_name} > {a_name}"
            verdict = "✓ significant" if sig else "✗ not significant"
            print(f"[HR@{k}] t={t:+.3f} p={p:.4f} {verdict} ({direction})")
            rows.append(
                {
                    "model_a": a_name,
                    "model_b": b_name,
                    "metric": f"HR@{k}",
                    "mean_a": mean_a,
                    "mean_b": mean_b,
                    "t": float(t),
                    "p": float(p),
                    "significant": sig,
                    "direction": direction,
                }
            )
    return rows
