# Implementation details

[How PerSpect works](method.md) gives the overview. This page has the formulas and the exact settings, with
the name of the function that implements each part. The paper is the reference for the motivation and the
results.

- [Examples and sessions](#examples-and-sessions)
- [Session encoder](#session-encoder)
- [Specialists](#specialists)
- [Fusion model](#fusion-model)
- [CSC](#csc-cross-submodel-contrastive-loss)
- [CSPC](#cspc-cross-submodel-persona-contrastive-loss)
- [Baselines and diagnostics](#baselines-and-diagnostics)
- [Evaluation](#evaluation)
- [The earlier script](#the-earlier-script)

## Examples and sessions

A session is the `session_id` of the data if it has one, otherwise one reader's clicks on one day
(`--session-key`). Clicks are ordered by time within a session. `build_sessions_from_df` turns sessions into
training examples: a click history and the article clicked next.

| `--train-case-mode` | Examples from a session with clicks a, b, c, d |
|---|---|
| `last` | (a, b, c) → d |
| `prefix` | (a) → b, (a, b) → c, (a, b, c) → d |

Histories keep at most the `--max-len` most recent clicks. `--eval-case-mode` makes the same choice for
evaluation cases.

Every example carries the topic and locality **of its target article**. That pair decides which specialist
the example belongs to (`specialist_segments`).

`collate` pads the examples of a batch to the same length and splits each into input clicks and target.
`--target-mode` decides where the target is read from. The default, `last-column`, takes the last column of
the padded batch, as the original scripts do. `last-item` takes each example's own last article.

## Session encoder

All models except the Transformer baseline encode a click history with `STAMPEncoder`, a compact STAMP-style
encoder. With $`x_1, \dots, x_n`$ the embeddings of the clicked articles:

```math
h = \tanh\!\big(W_s \cdot \tfrac{1}{n}\textstyle\sum_{t=1}^{n} x_t\big) + \tanh\!\big(W_l \, x_n\big)
```

The first term summarizes the whole history, the second the most recent click. A linear layer turns $h$ into
one score per article, and the models are trained with cross-entropy against the target article.

## Specialists

For each combination of topic and locality, for example `Sports__local`, `train_specialists` trains a
separate `STAMPRec` model on the examples whose target article has that topic and locality. A combination with
fewer than `--batch-size` examples gets no specialist.

## Fusion model

`PerspectiveFusionModel` is shared by Simple Neural Fusion, CSC and CSPC. It holds one encoder per specialist,
initialized with a copy of that specialist's weights, and feeds the same history to all $M$ of them, giving
$`z^1, \dots, z^M`$. `GatedFusionLayer` then weighs and merges them:

```math
g = \sigma\!\big(W_g\,[z^1; \dots; z^M]\big) \in \mathbb{R}^M,
\qquad
h = W_f\,[g_1 z^1; \dots; g_M z^M]
```

and a linear classifier scores every article from $h$. The specialist encoders keep training together with the
fusion layer unless `--freeze-specialists` is set.

The three models differ only in their training objective:

| Model | Objective |
|---|---|
| Simple Neural Fusion (ablation) | $`\mathcal{L}_{CE}`$ |
| CSC | $`\mathcal{L}_{CE} + \lambda_{csc}\,\mathcal{L}_{CSC}`$ |
| CSPC | $`\mathcal{L}_{CE} + \lambda_{csc}\,\mathcal{L}_{CSC} + \lambda_{cspc}\,\mathcal{L}_{CSPC}`$ |

## CSC: cross-submodel contrastive loss

`pairwise_csc_loss` asks the specialists to agree on which session they are looking at. For every ordered pair
of specialists $`(m, m')`$, session $i$ as encoded by $m$ has to pick out the same session as encoded by
$`m'`$ among all $B$ sessions of the batch:

```math
\mathcal{L}_{CSC} = \frac{1}{M(M-1)} \sum_{m \neq m'} \frac{1}{B} \sum_{i=1}^{B}
-\log \frac{\exp\!\big(\mathrm{sim}(z_i^{m}, z_i^{m'})/\tau\big)}
           {\sum_{j=1}^{B} \exp\!\big(\mathrm{sim}(z_i^{m}, z_j^{m'})/\tau\big)}
```

$`\mathrm{sim}`$ is cosine similarity and $`\tau`$ is `--temperature`.

## CSPC: cross-submodel persona contrastive loss

`pairwise_cspc_loss` adds positives from other readers. For session $i$, the positives $P(i)$ are the sessions
in the batch that belong to a **different reader with the same persona**, encoded by another specialist:

```math
\mathcal{L}_{CSPC} = \frac{1}{M(M-1)} \sum_{m \neq m'} \frac{1}{|A|} \sum_{i \in A}
-\log \frac{\sum_{j \in P(i)} \exp\!\big(\mathrm{sim}(z_i^{m}, z_j^{m'})/\tau\big)}
           {\sum_{k=1}^{B} \exp\!\big(\mathrm{sim}(z_i^{m}, z_k^{m'})/\tau\big)}
```

$A$ is the set of sessions that have at least one positive in the batch. A batch without any positive
contributes no CSPC term (the training log counts these as `skipped_cspc`).

**Personas.** `fit_train_only_personas` describes each reader by the shares of their training-day clicks per
locality, per topic and per topic-locality pair, and groups readers with k-means (`--n-personas`, 3 by
default). Readers who appear only on test days get the most common persona. Test-day clicks never influence
the grouping.

**Persona batches.** So that positives exist, CSPC is trained on batches assembled by `GroupAwareSampler` from
groups of `--n-samples-per-group` examples with the same persona. Personas whose examples all fall on a
single day are left out, and an incomplete last batch is dropped.

## Baselines and diagnostics

| Name in the results | Details |
|---|---|
| STAMP | One `STAMPRec` model trained on all examples. |
| STAMP + CL4SRec | STAMP plus an InfoNCE loss (`info_nce_loss`, weight `--lambda-cl`) between two augmented views of each history. `augment_sequence` crops a history to a contiguous 60-100% with probability 0.2, shuffles a span of 40% with probability 0.2, and masks each click with probability 0.3. |
| Transformer masked CL | A pre-norm Transformer encoder that reads the history with position embeddings and uses the last position as the session embedding. Trained with cross-entropy plus `--lambda-cl` times (the same InfoNCE loss + 0.2 × a next-click cross-entropy computed on a copy of the history with 15% of the clicks masked). |
| Ensemble | The average of the specialists' scores. Nothing is trained. |
| Meta-Fusion | A small network (one hidden layer of 24 units) that maps the specialists' scores for a candidate to one score. Trained with binary cross-entropy on training examples, each with its true next article and 19 randomly drawn other articles. |
| Fusion + persona feature (diagnostic) | The fusion model with a persona embedding joined to the session embedding before the classifier, trained with cross-entropy only. |

## Evaluation

`build_eval_cases` turns every test-day click after the first of its session (or only the last click, with
`--eval-case-mode last`) into a case: the history, the true next article, and `--n-negatives` (99) other
articles drawn at random from the articles clicked on training days. A click is not evaluated if its article
never appeared on a training day, or if nothing in its history did. The cases are built once per seed and
reused for every model.

`evaluate_model` ranks the candidates of each case by the model's scores and reports HR@k and NDCG@k for
k = 1, 5, 10, 20, 50, and MRR over the full candidate list. `paired_ttests` compares every pair of models with
a paired t-test on their per-case hits at each k (significance level 0.05).

## The earlier script

`paper_scripts/perspect_exact_csc_cspc.py` predates the options for prefix examples and session keys:

- A session is always one reader's clicks on one day, and each session gives one example (its last click), in
  training and in evaluation.
- Evaluation candidates are drawn with Python's `random` module instead of NumPy, and sessions are visited in
  a different order.

Because of the second point, it gives different numbers from the main script and from the package even with
`--train-case-mode last --eval-case-mode last`. The package reproduces the main script,
`paper_scripts/perspect_exact_case_modes.py`.
