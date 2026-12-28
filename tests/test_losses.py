import math

import numpy as np
import pytest
import torch
from scipy.special import logsumexp

from perspect.losses import info_nce_loss, pairwise_csc_loss, pairwise_cspc_loss

TEMPERATURE = 0.2


def test_csc_matches_the_formula():
    torch.manual_seed(0)
    embs, tau = torch.randn(4, 3, 5), 0.2
    z = embs / embs.norm(dim=-1, keepdim=True)
    terms = []
    for m in range(3):
        for other in range(3):
            if m == other:
                continue
            for i in range(4):
                sims = [math.exp(float(z[i, m] @ z[j, other]) / tau) for j in range(4)]
                terms.append(-math.log(sims[i] / sum(sims)))
    assert float(pairwise_csc_loss(embs, tau)) == pytest.approx(sum(terms) / len(terms), rel=1e-4)


def test_csc_is_lower_when_specialists_agree():
    torch.manual_seed(0)
    same = torch.randn(6, 1, 8).repeat(1, 3, 1)
    assert pairwise_csc_loss(same, 0.2) < pairwise_csc_loss(torch.randn(6, 3, 8), 0.2)


def test_cspc_needs_another_reader_with_the_same_persona():
    embs = torch.randn(3, 2, 4)
    one_reader = torch.tensor([5, 5, 5])
    assert pairwise_cspc_loss(embs, torch.tensor([0, 0, 0]), one_reader, 0.2) is None
    readers = torch.tensor([1, 2, 3])
    assert pairwise_cspc_loss(embs, torch.tensor([0, 1, 2]), readers, 0.2) is None
    assert pairwise_cspc_loss(embs, torch.tensor([0, 0, 1]), readers, 0.2) is not None


# ---------------------------------------------------------------------------
# Reference implementations in NumPy, written directly from the definitions.
# A change to the PyTorch code that alters an objective is caught even if the
# code still runs.
# ---------------------------------------------------------------------------


def unit_rows(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def ordered_pairs(n_specialists: int):
    return [(m, mp) for m in range(n_specialists) for mp in range(n_specialists) if m != mp]


def reference_csc(sub_embs: np.ndarray, temperature: float) -> float:
    """For every ordered pair of specialists (m, m'), session i as encoded by m has
    to pick out the same session as encoded by m' among all sessions in the batch."""
    z = unit_rows(sub_embs)
    pair_losses = []
    for m, mp in ordered_pairs(z.shape[1]):
        logits = z[:, m] @ z[:, mp].T / temperature
        log_prob_of_same_session = np.diag(logits) - logsumexp(logits, axis=1)
        pair_losses.append(-log_prob_of_same_session.mean())
    return float(np.mean(pair_losses))


def reference_cspc(sub_embs: np.ndarray, personas, users, temperature: float) -> float | None:
    """Positives for session i are the sessions of *other* readers with the same
    persona, encoded by a different specialist. Sessions without any positive in
    the batch are left out of the average."""
    z = unit_rows(sub_embs)
    n_sessions, n_specialists, _ = z.shape
    positives = [
        [j for j in range(n_sessions) if personas[j] == personas[i] and users[j] != users[i]] for i in range(n_sessions)
    ]
    anchors = [i for i in range(n_sessions) if positives[i]]
    if not anchors or n_sessions < 2 or n_specialists < 2:
        return None
    pair_losses = []
    for m, mp in ordered_pairs(n_specialists):
        logits = z[:, m] @ z[:, mp].T / temperature
        per_anchor = [logsumexp(logits[i]) - logsumexp(logits[i, positives[i]]) for i in anchors]
        pair_losses.append(np.mean(per_anchor))
    return float(np.mean(pair_losses))


def agreeing_specialists(n_sessions: int, n_specialists: int) -> torch.Tensor:
    """Every specialist encodes session i as the same unit vector e_i."""
    return torch.eye(n_sessions).unsqueeze(1).repeat(1, n_specialists, 1)


# ---------------------------------------------------------------------------
# InfoNCE between two augmented views (CL4SRec and Transformer baselines)
# ---------------------------------------------------------------------------


def test_info_nce_closed_form_for_identical_views():
    # Four orthogonal sessions, both views identical. Each anchor sees its
    # positive at similarity 1 and the six other vectors at similarity 0.
    views = torch.eye(4)
    temperature = 0.5
    expected = math.log(1 + 6 * math.exp(-1 / temperature))
    assert info_nce_loss(views, views, temperature).item() == pytest.approx(expected, abs=1e-5)


def test_info_nce_is_symmetric_and_ignores_vector_length():
    z1, z2 = torch.randn(6, 8), torch.randn(6, 8)
    loss = info_nce_loss(z1, z2, TEMPERATURE).item()
    assert info_nce_loss(z2, z1, TEMPERATURE).item() == pytest.approx(loss, abs=1e-5)
    assert info_nce_loss(3.0 * z1, 0.5 * z2, TEMPERATURE).item() == pytest.approx(loss, abs=1e-5)


def test_info_nce_is_lower_when_the_two_views_match():
    z = torch.randn(8, 16)
    matching = info_nce_loss(z, z + 0.01 * torch.randn(8, 16), TEMPERATURE)
    mismatched = info_nce_loss(z, z.roll(1, dims=0), TEMPERATURE)
    assert matching < mismatched


# ---------------------------------------------------------------------------
# CSC: cross-submodel contrastive loss
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("n_sessions", "n_specialists"), [(2, 2), (6, 3), (5, 6)])
def test_csc_matches_the_formula_for_other_batch_sizes_and_specialist_counts(n_sessions, n_specialists):
    sub_embs = torch.randn(n_sessions, n_specialists, 8)
    expected = reference_csc(sub_embs.double().numpy(), TEMPERATURE)
    assert pairwise_csc_loss(sub_embs, TEMPERATURE).item() == pytest.approx(expected, abs=1e-5)


def test_csc_closed_form_when_all_specialists_agree():
    n_sessions = 5
    sub_embs = agreeing_specialists(n_sessions, n_specialists=3)
    expected = math.log(1 + (n_sessions - 1) * math.exp(-1 / TEMPERATURE))
    assert pairwise_csc_loss(sub_embs, TEMPERATURE).item() == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("shape", [(1, 3, 8), (6, 1, 8)])
def test_csc_is_zero_without_a_second_session_or_specialist(shape):
    assert pairwise_csc_loss(torch.randn(*shape), TEMPERATURE).item() == 0.0


def test_csc_sends_gradients_to_every_specialist():
    sub_embs = torch.randn(6, 3, 8, requires_grad=True)
    pairwise_csc_loss(sub_embs, TEMPERATURE).backward()
    gradient_per_specialist = sub_embs.grad.abs().sum(dim=(0, 2))
    assert (gradient_per_specialist > 0).all()


# ---------------------------------------------------------------------------
# CSPC: cross-submodel persona contrastive loss
# ---------------------------------------------------------------------------


def test_cspc_matches_the_formula():
    personas = [0, 0, 0, 1, 1, 1, 2, 0]  # persona 2 appears once: that session has no positive
    users = [0, 1, 1, 2, 3, 3, 4, 0]
    sub_embs = torch.randn(len(personas), 3, 8)
    expected = reference_cspc(sub_embs.double().numpy(), personas, users, TEMPERATURE)
    actual = pairwise_cspc_loss(sub_embs, torch.tensor(personas), torch.tensor(users), TEMPERATURE)
    assert actual.item() == pytest.approx(expected, abs=1e-5)


def test_cspc_closed_form_for_two_identical_sessions_of_different_readers():
    # Both sessions map to the same vector under both specialists, so the single
    # positive and the anchor's own session tie: the loss is log 2 at any temperature.
    sub_embs = torch.ones(2, 2, 4)
    loss = pairwise_cspc_loss(sub_embs, torch.tensor([0, 0]), torch.tensor([0, 1]), TEMPERATURE)
    assert loss.item() == pytest.approx(math.log(2), abs=1e-5)


def test_cspc_ignores_other_sessions_of_the_same_reader():
    # Three sessions of persona 0. Sessions 0 and 1 belong to reader 0, session 2
    # to reader 1. Session 1 shares a persona with session 0 but must not count
    # as its positive, because it is the same reader.
    personas, users = [0, 0, 0], [0, 0, 1]
    sub_embs = torch.randn(3, 2, 8)
    expected = reference_cspc(sub_embs.double().numpy(), personas, users, TEMPERATURE)
    actual = pairwise_cspc_loss(sub_embs, torch.tensor(personas), torch.tensor(users), TEMPERATURE)
    assert actual.item() == pytest.approx(expected, abs=1e-5)

    # The value it would have if same-reader sessions were (wrongly) used as positives.
    if_reader_were_ignored = reference_cspc(sub_embs.double().numpy(), personas, [0, 1, 2], TEMPERATURE)
    assert actual.item() != pytest.approx(if_reader_were_ignored, abs=1e-3)


@pytest.mark.parametrize("shape", [(1, 3, 8), (4, 1, 8)])
def test_cspc_returns_none_without_a_second_session_or_specialist(shape):
    n_sessions = shape[0]
    personas = torch.zeros(n_sessions, dtype=torch.long)
    users = torch.arange(n_sessions)
    assert pairwise_cspc_loss(torch.randn(*shape), personas, users, TEMPERATURE) is None
