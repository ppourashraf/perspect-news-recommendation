"""Model building blocks: the STAMP encoder, the baselines, and specialist fusion."""

from __future__ import annotations

import pytest
import torch

from perspect.models import (
    EnsembleWrapper,
    FusionMLP,
    GatedFusionLayer,
    MetaFusionWrapper,
    PersonaFeatureFusionModel,
    PerspectiveFusionModel,
    STAMPCL4SRec,
    STAMPEncoder,
    STAMPRec,
    TransformerMaskedCL,
)

NUM_ITEMS = 20  # item ids 1..20; 0 is padding and 21 is the mask token
EMB_DIM = 8
VOCAB = NUM_ITEMS + 1  # the classifiers score ids 0..NUM_ITEMS
KEYS = ["News__local", "News__non-local", "Sports__local"]


def batch_of(*sequences: list[int]) -> dict[str, torch.Tensor]:
    return {"input": torch.tensor(sequences, dtype=torch.long)}


@pytest.fixture
def specialists() -> dict[str, STAMPRec]:
    return {key: STAMPRec(NUM_ITEMS, EMB_DIM) for key in KEYS}


# ---------------------------------------------------------------------------
# STAMP encoder
# ---------------------------------------------------------------------------


def test_stamp_encoder_ignores_trailing_padding():
    encoder = STAMPEncoder(NUM_ITEMS, EMB_DIM)
    unpadded = encoder(torch.tensor([[3, 5, 7]]))
    padded = encoder(torch.tensor([[3, 5, 7, 0, 0]]))
    assert unpadded.shape == (1, EMB_DIM)
    assert torch.allclose(unpadded, padded, atol=1e-6)


def test_stamp_encoder_is_sensitive_to_the_last_click():
    # Same set of articles, different final click: the "last click" term must differ.
    encoder = STAMPEncoder(NUM_ITEMS, EMB_DIM)
    assert not torch.allclose(encoder(torch.tensor([[3, 5, 7]])), encoder(torch.tensor([[3, 7, 5]])))


def test_stamp_encoder_returns_zeros_for_an_empty_history():
    encoder = STAMPEncoder(NUM_ITEMS, EMB_DIM)
    out = encoder(torch.zeros((2, 0), dtype=torch.long))
    assert out.shape == (2, EMB_DIM)
    assert torch.count_nonzero(out) == 0


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def test_stamp_scores_every_item_id():
    model = STAMPRec(NUM_ITEMS, EMB_DIM)
    (logits,) = model(batch_of([1, 2, 3], [4, 5, 0]))
    assert logits.shape == (2, VOCAB)


def test_score_dict_returns_the_models_logits_for_the_candidates():
    model = STAMPRec(NUM_ITEMS, EMB_DIM)
    session, candidates = [4, 9, 2], [7, 1, 15]
    scores = model.score_dict(session, candidates, torch.device("cpu"))
    assert list(scores) == candidates
    with torch.no_grad():
        (logits,) = model(batch_of(session))
    for item in candidates:
        assert scores[item] == pytest.approx(logits[0, item].item(), abs=1e-6)


def test_cl4srec_returns_projections_of_both_augmented_views():
    model = STAMPCL4SRec(NUM_ITEMS, EMB_DIM, proj_dim=6)
    batch = batch_of([1, 2, 3], [4, 5, 6])
    batch["view1"] = torch.tensor([[1, 21, 3], [4, 5, 0]])
    batch["view2"] = torch.tensor([[2, 1, 3], [21, 5, 6]])
    logits, z1, z2 = model(batch)
    assert logits.shape == (2, VOCAB)
    assert z1.shape == z2.shape == (2, 6)
    assert len(model(batch, compute_contrastive=False)) == 1


def test_transformer_baseline_returns_logits_views_and_masked_logits():
    model = TransformerMaskedCL(
        num_items=NUM_ITEMS,
        emb_dim=EMB_DIM,
        proj_dim=6,
        max_len=10,
        n_layers=1,
        n_heads=2,
        hidden_dim=16,
        dropout=0.0,
        mask_token_id=NUM_ITEMS + 1,
    )
    batch = batch_of([1, 2, 3], [4, 5, 0])
    batch["view1"] = batch["input"].clone()
    batch["view2"] = batch["input"].clone()
    logits, z1, z2, masked_logits = model(batch)
    assert logits.shape == masked_logits.shape == (2, VOCAB)
    assert z1.shape == z2.shape == (2, 6)
    scores = model.score_dict([1, 2, 3], [5, 6], torch.device("cpu"))
    assert set(scores) == {5, 6}


# ---------------------------------------------------------------------------
# Specialist fusion (Simple Neural Fusion, CSC and CSPC share this model)
# ---------------------------------------------------------------------------


def test_gated_fusion_maps_all_specialist_views_to_one_embedding():
    fusion = GatedFusionLayer(n_views=3, emb_dim=EMB_DIM)
    assert fusion(torch.randn(5, 3, EMB_DIM)).shape == (5, EMB_DIM)


def test_fusion_model_starts_from_the_pretrained_specialist_encoders(specialists):
    model = PerspectiveFusionModel(NUM_ITEMS, EMB_DIM, KEYS, pretrained=specialists)
    for key in KEYS:
        fused_weights = model.encoders[key].state_dict()
        for name, weight in specialists[key].encoder.state_dict().items():
            assert torch.equal(fused_weights[name], weight), f"{key}.{name} was not copied"


def test_fusion_model_copies_specialist_weights_instead_of_sharing_them(specialists):
    # Fine-tuning the fusion model must leave the standalone specialists untouched,
    # because the Ensemble and Meta-Fusion baselines keep using them.
    before = specialists["News__local"].encoder.embedding.weight.clone()
    model = PerspectiveFusionModel(NUM_ITEMS, EMB_DIM, KEYS, pretrained=specialists)
    with torch.no_grad():
        model.encoders["News__local"].embedding.weight.add_(1.0)
    assert torch.equal(specialists["News__local"].encoder.embedding.weight, before)


def test_fusion_model_exposes_one_embedding_per_specialist(specialists):
    model = PerspectiveFusionModel(NUM_ITEMS, EMB_DIM, KEYS, pretrained=specialists)
    logits, sub_embs = model(batch_of([1, 2, 3], [4, 5, 0]), return_sub_embs=True)
    assert logits.shape == (2, VOCAB)
    assert sub_embs.shape == (2, len(KEYS), EMB_DIM)
    for position, key in enumerate(KEYS):
        expected = specialists[key].encoder(torch.tensor([[1, 2, 3], [4, 5, 0]]))
        assert torch.allclose(sub_embs[:, position], expected, atol=1e-6)


def test_persona_feature_model_conditions_its_scores_on_the_persona(specialists):
    model = PersonaFeatureFusionModel(NUM_ITEMS, EMB_DIM, KEYS, n_personas=3, pretrained=specialists)
    batch = batch_of([1, 2, 3], [1, 2, 3])
    batch["persona"] = torch.tensor([0, 2])
    (logits,) = model(batch)
    assert logits.shape == (2, VOCAB)
    assert not torch.allclose(logits[0], logits[1])  # same clicks, different persona

    device, candidates = torch.device("cpu"), [3, 8, 12]
    default = model.score_dict([1, 2, 3], candidates, device)
    assert default == model.score_dict([1, 2, 3], candidates, device, persona=0)
    assert default != model.score_dict([1, 2, 3], candidates, device, persona=2)


# ---------------------------------------------------------------------------
# Score-level combinations of the specialists
# ---------------------------------------------------------------------------


def test_ensemble_averages_the_specialist_scores(specialists):
    device, session, candidates = torch.device("cpu"), [2, 9], [1, 5, 17]
    ensemble = EnsembleWrapper(specialists, device).score_dict(session, candidates)
    for item in candidates:
        individual = [m.score_dict(session, [item], device)[item] for m in specialists.values()]
        assert ensemble[item] == pytest.approx(sum(individual) / len(individual), abs=1e-6)


def test_meta_fusion_scores_every_candidate_from_the_specialist_scores(specialists):
    device, session, candidates = torch.device("cpu"), [2, 9], [1, 5, 17]
    mlp = FusionMLP(n_experts=len(specialists))
    scores = MetaFusionWrapper(specialists, mlp, device).score_dict(session, candidates)
    assert list(scores) == candidates
    features = torch.tensor(
        [[m.score_dict(session, [item], device)[item] for m in specialists.values()] for item in candidates]
    )
    with torch.no_grad():
        expected = mlp(features)
    assert [scores[item] for item in candidates] == pytest.approx(expected.tolist(), abs=1e-6)
