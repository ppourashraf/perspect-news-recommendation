# How PerSpect works

1. **Split the clicks by date.** Earlier days are for training and later days for testing.
2. **Group readers into personas.** K-means groups readers by their share of local reading and their topics, using training days only.
3. **Train specialists.** Each topic and locality pair gets its own STAMP model, trained on sessions whose next article belongs to that pair. A pair with fewer examples than one batch is skipped.
4. **Combine the specialists.** A learned fusion layer combines all the specialists' descriptions of a session to predict the next article.
5. **Add contrastive learning.**
   - **CSC:** two specialists' descriptions of the *same* session should match, and descriptions of different sessions should not. Loss: `CE + lambda_csc * CSC`.
   - **CSPC:** adds other readers with the *same persona* as further matches. Loss: `CE + lambda_csc * CSC + lambda_cspc * CSPC`.
6. **Evaluate.** Each model ranks the article a reader actually clicked next among 99 randomly drawn articles. Every model sees the same candidates.

The formulas and the exact settings of each step are in [implementation details](implementation.md).

## Models compared

| Name in the results | Description |
|---|---|
| STAMP | One session model for all articles |
| STAMP + CL4SRec | STAMP with random masking, cropping, and reordering as contrastive views |
| Transformer masked CL | Transformer with masked-item prediction and contrastive views |
| Ensemble | Average of the specialists' scores |
| Meta-Fusion | Small neural network over the specialists' scores |
| Simple Neural Fusion (ablation) | Specialist fusion without contrastive learning. The paper calls it "Specialist Fusion, no CL". |
| CSC, CSPC | The proposed methods |
| Fusion + persona feature (diagnostic) | Extra diagnostic that is not in the paper's tables |

## Where to find each part

| Module in `src/perspect` | Contents |
|---|---|
| `data.py` | Loading, synthetic data, cleaning, date split |
| `personas.py` | Reader personas |
| `sessions.py` | Sessions, evaluation cases, batching |
| `models.py` | Baselines, specialists, fusion |
| `losses.py` | CSC, CSPC, and InfoNCE losses |
| `training.py` | Training loops |
| `evaluation.py` | HR, NDCG, MRR, and paired tests |
| `experiment.py`, `cli.py` | Full experiment and its command line |
| `diagnostics.py` | Jensen-Shannon divergence between local and non-local reading |
