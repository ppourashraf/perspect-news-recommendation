"""One full experiment: data, baselines, specialists, fusion, CSC and CSPC."""

from __future__ import annotations

import json
import os
from functools import partial
from typing import List, Tuple

import pandas as pd
from torch.utils.data import DataLoader

from perspect.data import basic_preprocess_ids, load_csv_df, make_synthetic_df, split_by_date
from perspect.evaluation import evaluate_model, paired_ttests
from perspect.models import (
    EnsembleWrapper,
    PersonaFeatureFusionModel,
    PerspectiveFusionModel,
    STAMPCL4SRec,
    STAMPRec,
    TransformerMaskedCL,
)
from perspect.personas import fit_train_only_personas, print_label_stats
from perspect.sessions import (
    GroupAwareSampler,
    SessionDataset,
    build_eval_cases,
    build_sessions_from_df,
    collate,
    filter_singleton_labels_sessions,
)
from perspect.training import train_meta_fusion, train_model, train_specialists
from perspect.utils import get_device, safe_float, seed_all


def run_one_seed(args, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    seed_all(seed)
    device = get_device(args.device)
    print(f"Device = {device}; seed={seed}")

    if args.dataset == "synthetic":
        df = make_synthetic_df(
            n_users=args.n_synth_users,
            n_items=args.n_synth_items,
            n_sessions=args.n_synth_sessions,
            n_train_days=args.n_train_days,
            n_test_days=args.n_test_days,
            max_len=args.max_len,
            min_session_length=args.min_session_length,
            seed=seed,
        )
    else:
        df = load_csv_df(args.csv_path, top_categories=args.top_categories)

    df, item2idx, user2idx = basic_preprocess_ids(df, args.min_session_length)
    train_df, test_df = split_by_date(df, args.n_train_days, args.n_test_days)
    train_df, test_df, persona_meta = fit_train_only_personas(train_df, test_df, args.n_personas, seed)

    num_items = len(item2idx)
    mask_token = num_items + 1
    train_sessions = build_sessions_from_df(
        train_df,
        args.min_session_length,
        args.max_len,
        case_mode=args.train_case_mode,
        max_prefixes_per_session=args.max_train_prefixes_per_session,
        session_key=args.session_key,
    )
    test_sessions = build_sessions_from_df(
        test_df,
        args.min_session_length,
        args.max_len,
        case_mode=args.eval_case_mode,
        session_key=args.session_key,
    )
    train_items = set(train_df["aid"].astype(int).unique())

    print(
        f"Sessions/examples: train={len(train_sessions):,}, test={len(test_sessions):,}, "
        f"train_items={len(train_items):,}, train_case_mode={args.train_case_mode}, "
        f"eval_case_mode={args.eval_case_mode}, session_key={args.session_key}"
    )
    print_label_stats(train_sessions)

    eval_cases = build_eval_cases(
        test_df,
        train_items,
        args.n_negatives,
        args.max_len,
        seed + 999,
        eval_case_mode=args.eval_case_mode,
        max_eval_cases=args.max_eval_cases,
        session_key=args.session_key,
    )
    if len(eval_cases) == 0:
        raise RuntimeError("No evaluation cases were built. Check split or data.")

    # Datasets/loaders
    collate_fn = partial(collate, target_mode=args.target_mode)
    train_no_single_persona = filter_singleton_labels_sessions(train_sessions, "persona")
    ds_base = SessionDataset(train_sessions, args.max_len, mask_token, augment_views=False)
    dl_base = DataLoader(ds_base, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    ds_aug = SessionDataset(train_sessions, args.max_len, mask_token, augment_views=True)
    dl_aug = DataLoader(ds_aug, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    ds_persona = SessionDataset(train_no_single_persona, args.max_len, mask_token, augment_views=False)
    dl_persona = DataLoader(
        ds_persona,
        batch_sampler=GroupAwareSampler(
            ds_persona,
            label_key="persona",
            batch_size=args.batch_size,
            n_samples_per_group=args.n_samples_per_group,
            seed=seed,
        ),
        collate_fn=collate_fn,
    )

    results = {}
    hits = {}
    models = {}

    # Baselines
    if not args.only_perspective:
        stamp = STAMPRec(num_items, args.emb_dim)
        stamp = train_model(stamp, dl_base, "STAMP", device, args.epochs, args.lr, mode="ce")
        results["STAMP"], hits["STAMP"] = evaluate_model(stamp, eval_cases, args.top_k_list, device)
        models["STAMP"] = stamp

        cl4 = STAMPCL4SRec(num_items, args.emb_dim, args.proj_dim)
        cl4 = train_model(
            cl4,
            dl_aug,
            "STAMP + CL4SRec",
            device,
            args.epochs,
            args.lr,
            mode="cl4srec",
            lambda_cl=args.lambda_cl,
            temperature=args.temperature,
        )
        results["STAMP + CL4SRec"], hits["STAMP + CL4SRec"] = evaluate_model(cl4, eval_cases, args.top_k_list, device)
        models["STAMP + CL4SRec"] = cl4

        if not args.skip_transformer:
            tr = TransformerMaskedCL(
                num_items=num_items,
                emb_dim=args.emb_dim,
                proj_dim=args.proj_dim,
                max_len=args.max_len,
                n_layers=args.transformer_layers,
                n_heads=args.transformer_heads,
                hidden_dim=args.hidden_dim,
                dropout=args.transformer_dropout,
                mask_token_id=mask_token,
            )
            tr = train_model(
                tr,
                dl_aug,
                "Transformer masked CL",
                device,
                args.epochs,
                args.lr,
                mode="transformer",
                lambda_cl=args.lambda_cl,
                temperature=args.temperature,
            )
            results["Transformer masked CL"], hits["Transformer masked CL"] = evaluate_model(
                tr, eval_cases, args.top_k_list, device
            )
            models["Transformer masked CL"] = tr

    # Specialists and fusion-family models
    experts = train_specialists(
        train_sessions,
        num_items=num_items,
        emb_dim=args.emb_dim,
        mask_token=mask_token,
        max_len=args.max_len,
        batch_size=args.batch_size,
        epochs=args.specialist_epochs,
        lr=args.lr,
        device=device,
        seed=seed,
        collate_fn=collate_fn,
    )
    specialist_keys = sorted(experts.keys())

    if not args.skip_ensemble:
        ens = EnsembleWrapper(experts, device)
        print("\n=== Ensemble ===")
        results["Ensemble"], hits["Ensemble"] = evaluate_model(ens, eval_cases, args.top_k_list, device)

    if not args.skip_meta:
        meta = train_meta_fusion(
            train_sessions,
            train_items,
            experts,
            device,
            batch_size=args.batch_size,
            epochs=args.fusion_epochs,
            lr=args.lr,
            seed=seed,
            max_cases=args.meta_max_cases,
        )
        print("\n=== Meta-Fusion ===")
        results["Meta-Fusion"], hits["Meta-Fusion"] = evaluate_model(meta, eval_cases, args.top_k_list, device)

    # Simple fusion ablation
    simple = PerspectiveFusionModel(num_items, args.emb_dim, specialist_keys, pretrained=experts)
    if args.freeze_specialists:
        for enc in simple.encoders.values():
            for p in enc.parameters():
                p.requires_grad = False
    simple = train_model(
        simple, dl_base, "Simple Neural Fusion (ablation)", device, args.epochs, args.lr, mode="simple_fusion"
    )
    results["Simple Neural Fusion (ablation)"], hits["Simple Neural Fusion (ablation)"] = evaluate_model(
        simple, eval_cases, args.top_k_list, device
    )

    # CSC exact ordered-pair loss
    csc_model = PerspectiveFusionModel(num_items, args.emb_dim, specialist_keys, pretrained=experts)
    if args.freeze_specialists:
        for enc in csc_model.encoders.values():
            for p in enc.parameters():
                p.requires_grad = False
    csc_model = train_model(
        csc_model,
        dl_base,
        "CSC exact ordered-pair",
        device,
        args.epochs,
        args.lr,
        mode="csc",
        lambda_csc=args.lambda_csc,
        temperature=args.temperature,
    )
    results["CSC"], hits["CSC"] = evaluate_model(csc_model, eval_cases, args.top_k_list, device)

    # CSPC exact persona-positive loss. Use persona-balanced batches.
    cspc_model = PerspectiveFusionModel(num_items, args.emb_dim, specialist_keys, pretrained=experts)
    if args.freeze_specialists:
        for enc in cspc_model.encoders.values():
            for p in enc.parameters():
                p.requires_grad = False
    cspc_model = train_model(
        cspc_model,
        dl_persona,
        "CSPC exact persona-positive",
        device,
        args.epochs,
        args.lr,
        mode="cspc",
        lambda_csc=args.lambda_csc,
        lambda_cspc=args.lambda_cspc,
        temperature=args.temperature,
    )
    results["CSPC"], hits["CSPC"] = evaluate_model(cspc_model, eval_cases, args.top_k_list, device)

    # Persona feature diagnostic: no contrastive loss.
    if not args.skip_persona_feature:
        n_personas_actual = int(max(train_df["persona"].max(), test_df["persona"].max()) + 1)
        pf = PersonaFeatureFusionModel(num_items, args.emb_dim, specialist_keys, n_personas_actual, pretrained=experts)
        pf = train_model(
            pf, dl_base, "Fusion + persona feature (diagnostic)", device, args.epochs, args.lr, mode="persona_feature"
        )
        results["Fusion + persona feature (diagnostic)"], hits["Fusion + persona feature (diagnostic)"] = (
            evaluate_model(pf, eval_cases, args.top_k_list, device)
        )

    # Summary
    rows = []
    for name, res in results.items():
        row = {"Seed": seed, "Model": name}
        row.update({k: safe_float(v) for k, v in res.items()})
        rows.append(row)
    summary = pd.DataFrame(rows)
    preferred_cols = ["Seed", "Model", "HR@10", "HR@20", "NDCG@10", "NDCG@20", "MRR", "HR@1", "HR@5", "HR@50"]
    cols = [c for c in preferred_cols if c in summary.columns] + [c for c in summary.columns if c not in preferred_cols]
    summary = summary[cols]
    print("\n" + "=" * 50)
    print("--- Summary results ---")
    print("=" * 50)
    print(summary.to_string(index=False))

    tests = pd.DataFrame(paired_ttests(hits, args.top_k_list))
    return summary, tests


def aggregate_and_save(all_summaries: List[pd.DataFrame], all_tests: List[pd.DataFrame], args) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    summary = pd.concat(all_summaries, ignore_index=True)
    tests = pd.concat(all_tests, ignore_index=True) if all_tests else pd.DataFrame()

    raw_path = os.path.join(args.output_dir, f"{args.out_prefix}_raw_results.csv")
    summary.to_csv(raw_path, index=False)
    print(f"Saved raw results to {raw_path}")

    # Aggregate mean/std over seeds.
    metric_cols = [c for c in summary.columns if c not in {"Seed", "Model"}]
    agg = summary.groupby("Model")[metric_cols].agg(["mean", "std"]).reset_index()
    # Flatten columns.
    agg.columns = ["_".join([str(x) for x in col if x]) for col in agg.columns]
    agg_path = os.path.join(args.output_dir, f"{args.out_prefix}_mean_std_results.csv")
    agg.to_csv(agg_path, index=False)
    print(f"Saved mean/std results to {agg_path}")

    if not tests.empty:
        test_path = os.path.join(args.output_dir, f"{args.out_prefix}_paired_ttests.csv")
        tests.to_csv(test_path, index=False)
        print(f"Saved paired t-tests to {test_path}")

    config_path = os.path.join(args.output_dir, f"{args.out_prefix}_config.json")
    with open(config_path, "w") as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f"Saved config to {config_path}")
