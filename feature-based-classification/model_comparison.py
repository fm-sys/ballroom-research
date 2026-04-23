"""Unified model comparison runner for all classifier_model_* implementations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from classifier_model_centroid import CentroidClassifierModel
from classifier_model_decision_tree import DecisionTreeClassifierModel
from classifier_model_knn import KNNClassifierModel
from classifier_model_mlp import MLPClassifierModel
from data_splitter import DataSplitter
from feature_preprocessing import prepare_features


def _default_split_paths(input_csv: str) -> tuple[str, str]:
    path = Path(input_csv)
    stem = path.stem
    train_val = path.with_name(f"{stem}_train_val.csv")
    test = path.with_name(f"{stem}_holdout_test.csv")
    return str(train_val), str(test)


def _save_json(file_path: str, payload: Dict[str, object]) -> None:
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)


def compare_models(
    input_csv: str,
    train_val_csv: str | None = None,
    test_csv: str | None = None,
    force_resplit: bool = False,
    cv_splits: int = 10,
    max_configs_per_model: int | None = None,
    run_param_grid: bool = True,
    run_feature_importance: bool = False,
    models_to_run: list[str] | None = None,
    custom_test_csv: str | None = None,
) -> Dict[str, Dict[str, object]]:
    if train_val_csv is None or test_csv is None:
        default_train_val, default_test = _default_split_paths(input_csv)
        train_val_csv = train_val_csv or default_train_val
        test_csv = test_csv or default_test

    splitter = DataSplitter(test_size=0.1, random_state=42, label_column="genre")
    if force_resplit or not Path(train_val_csv).exists() or not Path(test_csv).exists():
        splitter.split_and_save(input_csv, train_val_csv, test_csv)

    train_val_df = splitter.load_train_val(train_val_csv)

    # Use custom test CSV if provided, otherwise use the split test CSV
    if custom_test_csv is not None:
        test_df = splitter.load_test(custom_test_csv)
    else:
        test_df = splitter.load_test(test_csv)

    X_train, y_train, feature_names, genres, _ = prepare_features(train_val_df)
    X_test, y_test, _, _, _ = prepare_features(test_df, feature_names=feature_names)

    # Define all available models
    available_models = {
        "mlp": MLPClassifierModel(),
        "decision_tree": DecisionTreeClassifierModel(),
        "knn": KNNClassifierModel(),
        "centroid": CentroidClassifierModel(),
    }

    # Select models to run
    if models_to_run is None:
        models = available_models
    else:
        models = {name: available_models[name] for name in models_to_run if name in available_models}
        if not models:
            print(f"Warning: No valid models specified. Available models: {list(available_models.keys())}")
            return {}

    results: Dict[str, Dict[str, object]] = {}
    output_dir = Path("comparison_outputs")
    output_dir.mkdir(exist_ok=True)

    with tqdm(total=len(models), desc="Models", unit="model") as pbar_models:
        for model_name, model in models.items():
            pbar_models.set_description("Running " + model_name)
            model.set_feature_names(feature_names)

            # Step 1: Parameter grid search (optional)
            if run_param_grid:
                cv_result = model.run_configurations(
                    X_train,
                    y_train,
                    cv_splits=cv_splits,
                    max_configs=max_configs_per_model,
                )
                best_config = cv_result["best_config"]
                best_cv_score = cv_result["best_cv_score"]
                all_cv_results = cv_result["all_results"]
                pbar_models.write(f"  Parameter grid search completed for {model_name}")
            else:
                # Load best config from existing summary
                summary_path = output_dir / f"{model_name}_summary.json"
                if summary_path.exists():
                    with open(summary_path, "r", encoding="utf-8") as f:
                        existing_summary = json.load(f)
                        best_config = existing_summary.get("best_config", {})
                        best_cv_score = existing_summary.get("best_macro_f1", 0.0)
                        all_cv_results = existing_summary.get("all_cv_results", [])
                    pbar_models.write(f"  Loaded best_config for {model_name} from existing summary")
                else:
                    best_config = {}
                    best_cv_score = 0.0
                    all_cv_results = []
                    pbar_models.write(f"  Warning: No previous summary found for {model_name}, using defaults")

            # Step 2: Always evaluate on test set with best config
            model._set_model_params(best_config)
            model.fit(X_train, y_train)
            eval_result = model.evaluate(X_test, y_test, labels=genres)

            cm_array = np.asarray(eval_result["confusion_matrix"], dtype=int)
            cm_df = pd.DataFrame(cm_array, index=genres, columns=genres)
            cm_df.to_csv(output_dir / f"{model_name}_confusion_matrix.csv")

            results[model_name] = {
                "best_config": best_config,
                "best_macro_f1": best_cv_score,
                "accuracy": eval_result["accuracy"],
                "balanced_accuracy": eval_result["balanced_accuracy"],
                "macro_f1": eval_result["macro_f1"],
                "classification_report": eval_result["classification_report"],
                "confusion_matrix": cm_df,
                "feature_importance": {},
                "all_cv_results": all_cv_results,
            }

            pbar_models.write(f"  Test set evaluation completed for {model_name}")

            # Step 3: Feature importance (optional)
            if run_feature_importance:
                feature_importance = model.get_feature_importance()

                # Output the parameters used for feature importance
                pbar_models.write(f"\n  Feature Importance for {model_name}:")
                pbar_models.write(f"    Parameters used: {best_config}")
                pbar_models.write(f"    Top 10 features:")
                sorted_features = sorted(feature_importance.items(), key=lambda x: abs(float(x[1])), reverse=True)
                for i, (feature, importance) in enumerate(sorted_features[:10], 1):
                    pbar_models.write(f"      {i}. {feature}: {importance:.6f}")

                results[model_name]["feature_importance"] = feature_importance

            # Save summary JSON
            model_payload = {
                "model": model_name,
                "best_config": best_config,
                "best_macro_f1": best_cv_score,
                "test_accuracy": eval_result["accuracy"],
                "test_balanced_accuracy": eval_result["balanced_accuracy"],
                "test_macro_f1": eval_result["macro_f1"],
                "feature_importance": results[model_name]["feature_importance"],
                "all_cv_results": all_cv_results,
            }
            _save_json(str(output_dir / f"{model_name}_summary.json"), model_payload)

            pbar_models.update(1)
        pbar_models.set_description_str("done.")

    if run_param_grid:
        _save_result_tables(results, output_dir)
        _create_visualizations(results, output_dir)
    return results


def _save_result_tables(results: Dict[str, Dict[str, object]], output_dir: Path) -> None:
    rows = []
    for model_name, result in results.items():
        rows.append(
            {
                "model": model_name,
                "best_macro_f1": result["best_macro_f1"],
                "test_accuracy": result["accuracy"],
                "test_balanced_accuracy": result["balanced_accuracy"],
                "test_macro_f1": result["macro_f1"],
            }
        )
    summary_df = pd.DataFrame(rows).sort_values(by="test_macro_f1", ascending=False)
    summary_df.to_csv(output_dir / "model_summary.csv", index=False)


def _create_visualizations(results: Dict[str, Dict[str, object]], output_dir: Path) -> None:
    model_names = list(results.keys())
    test_macro_f1 = [float(results[name]["macro_f1"]) for name in model_names]
    cv_macro_f1 = [float(results[name]["best_macro_f1"]) for name in model_names]

    x = np.arange(len(model_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, cv_macro_f1, width, label="Best CV Macro F1", color="#1f77b4")
    ax.bar(x + width / 2, test_macro_f1, width, label="Hold-out Test Macro F1", color="#ff7f0e")

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=20)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Macro F1 Score")
    ax.set_title("Model Comparison: CV vs Hold-out Test (Macro F1)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for idx, score in enumerate(cv_macro_f1):
        ax.text(idx - width / 2, float(score) + 0.01, f"{score:.2%}", ha="center", va="bottom", fontsize=9)
    for idx, score in enumerate(test_macro_f1):
        ax.text(idx + width / 2, float(score) + 0.01, f"{score:.2%}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison_macro_f1.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare different classifier models with parameter grid search and optional feature importance computation."
    )
    parser.add_argument(
        "--input-csv",
        default="2025_dataset_features.csv",
        help="Input CSV file path (default: 2025_dataset_features.csv)",
    )
    parser.add_argument(
        "--test-csv",
        default=None,
        help="Custom test CSV file path for evaluation. If not provided, uses default split (holdout_test)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=["mlp", "decision_tree", "knn", "centroid"],
        help="Models to run. Options: mlp, decision_tree, knn, centroid (default: all)",
    )
    parser.add_argument(
        "--param-grid",
        action="store_true",
        dest="run_param_grid",
        default=True,
        help="Run parameter grid search and test set evaluation (default: enabled)",
    )
    parser.add_argument(
        "--skip-param-grid",
        action="store_false",
        dest="run_param_grid",
        help="Skip parameter grid search and test set evaluation",
    )
    parser.add_argument(
        "--feature-importance",
        action="store_true",
        dest="run_feature_importance",
        default=False,
        help="Run feature importance computation (default: disabled)",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=10,
        help="Number of cross-validation splits for parameter grid (default: 10)",
    )
    parser.add_argument(
        "--max-configs",
        type=int,
        default=None,
        help="Maximum number of configurations to test (default: all)",
    )

    args = parser.parse_args()

    csv_file = args.input_csv
    if Path(csv_file).exists():
        print(f"\nConfiguration:")
        print(f"  Input CSV: {csv_file}")
        print(f"  Test CSV: {args.test_csv if args.test_csv else 'default split (holdout_test)'}")
        print(f"  Models to run: {args.models if args.models else 'all (mlp, decision_tree, knn, centroid)'}")
        print(f"  Run Parameter Grid + Test Evaluation: {args.run_param_grid}")
        print(f"  Run Feature Importance: {args.run_feature_importance}")
        print(f"  CV Splits: {args.cv_splits}")
        print(f"  Max Configs: {args.max_configs if args.max_configs else 'All'}")
        print()

        compare_models(
            csv_file,
            cv_splits=args.cv_splits,
            max_configs_per_model=args.max_configs,
            run_param_grid=args.run_param_grid,
            run_feature_importance=args.run_feature_importance,
            models_to_run=args.models,
            custom_test_csv=args.test_csv,
        )
    else:
        print(f"Error: {csv_file} not found")
