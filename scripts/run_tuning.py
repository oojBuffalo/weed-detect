#!/usr/bin/env python3
"""
run_tuning.py - Systematic Hyperparameter and Augmentation Tuning

Orchestrates a multi-stage tuning workflow for cotton weed detection:

Stage 1: Augmentation preset comparison (minimal/moderate/aggressive)
Stage 2: Hyperparameter search (LR, optimizer, loss weights)
Stage 3: Augmentation fine-tuning with best hyperparams
Stage 4: Train 3 diverse models for pseudo-ensemble
Stage 5: Confidence threshold optimization
Stage 6: Generate final ensemble submission

Usage:
    # Run complete pipeline
    python scripts/run_tuning.py --all
    
    # Run specific stage
    python scripts/run_tuning.py --stage 1
    
    # Resume from stage
    python scripts/run_tuning.py --from-stage 3
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, List

# Add src to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from weed_detect.config import Config, default_config, AugmentationConfig, get_config, PROJECT_ROOT
from weed_detect.data import load_tables
from weed_detect.tuning import (
    compare_augmentation_presets,
    random_search,
    grid_search,
    search_augmentation,
    SearchResult,
    SEARCH_SPACES,
)
from weed_detect.training import train, TrainingResult
from weed_detect.inference import optimize_confidence_threshold, find_per_class_thresholds
from weed_detect.ensemble import PseudoEnsemble


# =============================================================================
# CONFIGURATION
# =============================================================================

# Output directories
RESULTS_DIR = PROJECT_ROOT / "outputs" / "search_results"
ENSEMBLE_CONFIGS_DIR = PROJECT_ROOT / "configs" / "ensemble_configs"

# Default epochs for each stage
EPOCHS_PRESET_COMPARE = 50  # Stage 1: Preset comparison
EPOCHS_HYPERPARAM_SEARCH = 50 # Stage 2: Hyperparameter search
EPOCHS_AUG_FINETUNE = 25 # Stage 3: Augmentation fine-tuning
EPOCHS_FINAL_TRAINING = 50  # Stage 4: Final ensemble models
TRIALS_HYPERPARAM_SEARCH = 4 # Stage 2: Hyperparameter search
TRIALS_AUG_FINETUNE = 4 # Stage 3: Augmentation fine-tuning

def save_stage_result(stage: int, data: Dict[str, Any]) -> Path:
    """Save stage results to JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = RESULTS_DIR / f"stage{stage}_{timestamp}.json"
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"  Results saved to: {filepath}")
    return filepath


def load_latest_stage_result(stage: int) -> Optional[Dict[str, Any]]:
    """Load the most recent result for a stage."""
    pattern = f"stage{stage}_*.json"
    files = sorted(RESULTS_DIR.glob(pattern), reverse=True)
    if files:
        with open(files[0], "r") as f:
            return json.load(f)
    return None


def print_stage_header(stage: int, title: str):
    """Print formatted stage header."""
    print("\n" + "=" * 70)
    print(f"STAGE {stage}: {title}")
    print("=" * 70)


# =============================================================================
# STAGE 1: Augmentation Preset Comparison
# =============================================================================

def run_stage1(tables: Dict, cfg: Config) -> Dict[str, Any]:
    """Compare augmentation presets to find best baseline."""
    print_stage_header(1, "AUGMENTATION PRESET COMPARISON")
    
    print(f"\n  Testing 3 augmentation presets:")
    print(f"    - minimal: Basic flips only")
    print(f"    - moderate: Balanced mosaic/mixup/color")
    print(f"    - aggressive: Heavy augmentation")
    print(f"  Epochs per preset: {EPOCHS_PRESET_COMPARE}")
    
    results = compare_augmentation_presets(
        tables=tables,
        epochs_per_preset=EPOCHS_PRESET_COMPARE,
        cfg=cfg,
        verbose=True,
    )
    
    # Extract best preset
    best_trial = results.best_trial
    best_preset = best_trial.config.get("preset", "moderate")
    
    stage_data = {
        "stage": 1,
        "description": "Augmentation preset comparison",
        "best_preset": best_preset,
        "best_map50": results.best_map50,
        "all_trials": [
            {
                "preset": t.config.get("preset"),
                "map50": t.map50,
                "map50_95": t.map50_95,
                "precision": t.precision,
                "recall": t.recall,
            }
            for t in results.trials
        ],
    }
    
    save_stage_result(1, stage_data)
    results.to_json(RESULTS_DIR / "search_stage1_augmentation_presets.json")
    
    print(f"\n  ✓ Best preset: {best_preset} (mAP@0.5: {results.best_map50:.4f})")
    
    return stage_data


# =============================================================================
# STAGE 2: Hyperparameter Search
# =============================================================================

def run_stage2(tables: Dict, cfg: Config, stage1_result: Dict, skip_lr_sweep: bool = False) -> Dict[str, Any]:
    """Search core hyperparameters using best augmentation preset.
    
    Args:
        tables: 3LC tables
        cfg: Config object
        stage1_result: Results from Stage 1
        skip_lr_sweep: If True, skip Phase 2a (LR sweep) and load from saved results
    """
    print_stage_header(2, "HYPERPARAMETER SEARCH")
    
    best_preset = stage1_result.get("best_preset", "moderate")
    aug_config = getattr(AugmentationConfig, best_preset, AugmentationConfig.moderate)()
    
    print(f"\n  Using augmentation preset: {best_preset}")
    print(f"  Searching: lr0, optimizer, weight_decay, box, cls")
    print(f"  Epochs per trial: {EPOCHS_HYPERPARAM_SEARCH}")
    
    # Set augmentation as base config
    base_config = aug_config.to_train_args()
    
    if skip_lr_sweep:
        # Load LR sweep results from previous run
        lr_sweep_path = RESULTS_DIR / "search_stage2_lr_sweep.json"
        if lr_sweep_path.exists():
            print("\n  [Skipping Phase 2a - loading previous LR sweep results]")
            lr_results = SearchResult.from_json(lr_sweep_path)
            best_lr = lr_results.best_trial.config.get("lr0", 0.01)
            print(f"  Best learning rate (from saved): {best_lr}")
        else:
            raise FileNotFoundError(
                f"Cannot skip LR sweep - no saved results at {lr_sweep_path}\n"
                "Run full Stage 2 first, or use --from-stage 2"
            )
    else:
        # Strategy: Grid search on LR first, then random on others
        print("\n  Phase 2a: Learning rate sweep (4 trials)")
        lr_results = grid_search(
            tables=tables,
            param_grid={"lr0": [0.001, 0.005, 0.01, 0.02]},
            epochs_per_trial=EPOCHS_HYPERPARAM_SEARCH,
            base_config=base_config,
            cfg=cfg,
            verbose=True,
        )
        
        best_lr = lr_results.best_trial.config.get("lr0", 0.01)
        print(f"  Best learning rate: {best_lr}")
        
        # Save LR sweep results immediately
        lr_results.to_json(RESULTS_DIR / "search_stage2_lr_sweep.json")
    
    # Random search for other hyperparameters
    print("\n  Phase 2b: Optimizer and regularization search (4 trials)")
    base_config["lr0"] = best_lr
    
    other_results = random_search(
        tables=tables,
        params=["optimizer", "weight_decay", "box", "cls", "dropout"],
        n_trials=TRIALS_HYPERPARAM_SEARCH,
        epochs_per_trial=EPOCHS_HYPERPARAM_SEARCH,
        base_config=base_config,
        cfg=cfg,
        verbose=True,
    )
    
    # Combine best settings
    best_config = {
        "lr0": best_lr,
        **{k: other_results.best_trial.config[k] 
           for k in ["optimizer", "weight_decay", "box", "cls", "dropout"]
           if k in other_results.best_trial.config}
    }
    
    stage_data = {
        "stage": 2,
        "description": "Hyperparameter search",
        "base_augmentation": best_preset,
        "best_lr0": best_lr,
        "best_config": best_config,
        "best_map50": other_results.best_map50,
        "lr_sweep_results": [
            {"lr0": t.config.get("lr0"), "map50": t.map50}
            for t in lr_results.trials
        ],
        "random_search_results": [
            {"config": t.config, "map50": t.map50}
            for t in sorted(other_results.trials, key=lambda t: t.map50, reverse=True)[:5]
        ],
    }
    
    save_stage_result(2, stage_data)
    other_results.to_json(RESULTS_DIR / "search_stage2_hyperparam.json")
    
    print(f"\n  ✓ Best hyperparameters found:")
    for k, v in best_config.items():
        print(f"    {k}: {v}")
    
    return stage_data


# =============================================================================
# STAGE 3: Augmentation Fine-tuning
# =============================================================================

def run_stage3(tables: Dict, cfg: Config, stage2_result: Dict) -> Dict[str, Any]:
    """Fine-tune augmentation parameters with optimal hyperparameters."""
    print_stage_header(3, "AUGMENTATION FINE-TUNING")
    
    best_config = stage2_result.get("best_config", {})
    
    print(f"\n  Using hyperparameters from Stage 2:")
    for k, v in best_config.items():
        print(f"    {k}: {v}")
    print(f"  Searching: mosaic, mixup, copy_paste, scale, degrees, hsv_s, hsv_v")
    print(f"  Trials: {TRIALS_AUG_FINETUNE}, Epochs per trial: {EPOCHS_AUG_FINETUNE}")
    
    results = search_augmentation(
        tables=tables,
        n_trials=TRIALS_AUG_FINETUNE,
        epochs_per_trial=EPOCHS_AUG_FINETUNE,
        base_config=best_config,  # Pass Stage 2 hyperparameters!
        cfg=cfg,
        verbose=True,
    )
    
    # Extract best augmentation config
    best_aug = {
        k: results.best_trial.config.get(k)
        for k in ["mosaic", "mixup", "copy_paste", "scale", "degrees", "hsv_s", "hsv_v"]
        if k in results.best_trial.config
    }
    
    stage_data = {
        "stage": 3,
        "description": "Augmentation fine-tuning",
        "hyperparameters": best_config,
        "best_augmentation": best_aug,
        "best_map50": results.best_map50,
        "top_configs": [
            {"config": t.config, "map50": t.map50}
            for t in sorted(results.trials, key=lambda t: t.map50, reverse=True)[:3]
        ],
    }
    
    save_stage_result(3, stage_data)
    results.to_json(RESULTS_DIR / "search_stage3_augmentation.json")
    
    print(f"\n  ✓ Best augmentation config (mAP@0.5: {results.best_map50:.4f}):")
    for k, v in best_aug.items():
        print(f"    {k}: {v}")
    
    return stage_data


# =============================================================================
# STAGE 4: Train Diverse Ensemble Models
# =============================================================================

def run_stage4(tables: Dict, cfg: Config, stage3_result: Dict) -> Dict[str, Any]:
    """Train 3 diverse models for pseudo-ensemble."""
    print_stage_header(4, "TRAINING DIVERSE ENSEMBLE MODELS")
    
    # Get best hyperparameters and augmentation from previous stages
    stage2_result = load_latest_stage_result(2)
    best_hyperparam = stage2_result.get("best_config", {}) if stage2_result else {}
    best_aug = stage3_result.get("best_augmentation", {})
    
    best_lr = best_hyperparam.get("lr0", 0.01)
    
    print(f"\n  Training 3 models with intentional diversity:")
    print(f"    Model A: Best config (seed 42)")
    print(f"    Model B: Higher LR + aggressive augmentation (seed 123)")
    print(f"    Model C: Lower LR + moderate augmentation (seed 456)")
    print(f"  Epochs per model: {EPOCHS_FINAL_TRAINING}")
    
    model_paths = []
    model_results = []
    
    # Model A: Best config from tuning
    print(f"\n{'='*70}")
    print("Training Model A: Best configuration")
    print("="*70)
    
    cfg_a = Config()
    cfg_a.training.run_name = "ensemble_model_a"
    cfg_a.training.run_description = "Ensemble model A - Best tuned config"
    cfg_a.training.epochs = EPOCHS_FINAL_TRAINING
    cfg_a.training.batch_size = 64
    cfg_a.training.lr0 = best_lr
    if "optimizer" in best_hyperparam:
        cfg_a.training.optimizer = best_hyperparam["optimizer"]
    if "weight_decay" in best_hyperparam:
        cfg_a.training.weight_decay = best_hyperparam["weight_decay"]
    if "box" in best_hyperparam:
        cfg_a.training.box = best_hyperparam["box"]
    if "cls" in best_hyperparam:
        cfg_a.training.cls = best_hyperparam["cls"]
    
    # Apply best augmentation
    if best_aug:
        for key, value in best_aug.items():
            if hasattr(cfg_a.augmentation, key):
                setattr(cfg_a.augmentation, key, value)
    
    result_a = train(cfg_a, tables=tables)
    model_paths.append(result_a.weights_path)
    model_results.append({
        "name": "model_a",
        "config": "best_tuned",
        "map50": result_a.map50,
        "weights_path": result_a.weights_path,
    })
    
    # Model B: Higher LR + aggressive augmentation
    print(f"\n{'='*70}")
    print("Training Model B: Higher LR + aggressive augmentation")
    print("="*70)
    
    cfg_b = Config()
    cfg_b.training.run_name = "ensemble_model_b"
    cfg_b.training.run_description = "Ensemble model B - Higher LR + aggressive aug"
    cfg_b.training.epochs = EPOCHS_FINAL_TRAINING
    cfg_b.training.batch_size = 64
    cfg_b.training.lr0 = best_lr * 1.1
    if "optimizer" in best_hyperparam:
        cfg_b.training.optimizer = best_hyperparam["optimizer"]
    cfg_b.augmentation = AugmentationConfig.aggressive()
    
    result_b = train(cfg_b, tables=tables)
    model_paths.append(result_b.weights_path)
    model_results.append({
        "name": "model_b",
        "config": "higher_lr_aggressive",
        "map50": result_b.map50,
        "weights_path": result_b.weights_path,
    })
    
    # Model C: Lower LR + moderate augmentation
    print(f"\n{'='*70}")
    print("Training Model C: Lower LR + moderate augmentation")
    print("="*70)
    
    cfg_c = Config()
    cfg_c.training.run_name = "ensemble_model_c"
    cfg_c.training.run_description = "Ensemble model C - Lower LR + moderate aug"
    cfg_c.training.epochs = EPOCHS_FINAL_TRAINING
    cfg_c.training.batch_size = 64
    cfg_c.training.lr0 = best_lr * 0.9
    if "optimizer" in best_hyperparam:
        cfg_c.training.optimizer = best_hyperparam["optimizer"]
    cfg_c.augmentation = AugmentationConfig.moderate()
    
    result_c = train(cfg_c, tables=tables)
    model_paths.append(result_c.weights_path)
    model_results.append({
        "name": "model_c",
        "config": "lower_lr_moderate",
        "map50": result_c.map50,
        "weights_path": result_c.weights_path,
    })
    
    stage_data = {
        "stage": 4,
        "description": "Ensemble model training",
        "model_paths": model_paths,
        "model_results": model_results,
        "best_individual_map50": max(r["map50"] for r in model_results),
    }
    
    save_stage_result(4, stage_data)
    
    # Save model paths to ensemble config
    ensemble_config = {
        "model_paths": model_paths,
        "model_weights": [1.0, 1.0, 1.0],
        "wbf_iou_threshold": 0.55,
    }
    config_path = ENSEMBLE_CONFIGS_DIR / "ensemble_config.json"
    with open(config_path, "w") as f:
        json.dump(ensemble_config, f, indent=2)
    print(f"\n  Ensemble config saved to: {config_path}")
    
    print(f"\n  ✓ Trained 3 ensemble models:")
    for r in model_results:
        print(f"    {r['name']}: mAP@0.5 = {r['map50']:.4f}")
    
    return stage_data


# =============================================================================
# STAGE 5: Confidence Threshold Optimization
# =============================================================================

def run_stage5(cfg: Config, stage4_result: Dict) -> Dict[str, Any]:
    """Optimize confidence thresholds for each model and ensemble."""
    print_stage_header(5, "CONFIDENCE THRESHOLD OPTIMIZATION")
    
    from ultralytics import YOLO
    
    model_paths = stage4_result.get("model_paths", [])
    if not model_paths:
        print("  ERROR: No model paths found from Stage 4!")
        return {}
    
    print(f"\n  Optimizing thresholds for {len(model_paths)} models...")
    
    val_images = cfg.paths.abs_val_images
    val_labels = cfg.paths.abs_val_labels
    
    model_thresholds = {}
    per_class_thresholds = {}
    
    for i, path in enumerate(model_paths):
        print(f"\n{'='*60}")
        print(f"Model {i+1}: {Path(path).parent.parent.name}")
        print("="*60)
        
        model = YOLO(path)
        
        # Global threshold
        best_thresh, metrics = optimize_confidence_threshold(
            model=model,
            val_images_path=val_images,
            val_labels_path=val_labels,
            optimize_for="f1",
            device=cfg.inference.device,
        )
        model_thresholds[path] = best_thresh
        
        # Per-class thresholds
        class_thresh, class_metrics = find_per_class_thresholds(
            model=model,
            val_images_path=val_images,
            val_labels_path=val_labels,
            optimize_for="f1",
            device=cfg.inference.device,
        )
        per_class_thresholds[path] = class_thresh
    
    # Use average threshold for ensemble
    avg_threshold = sum(model_thresholds.values()) / len(model_thresholds)
    
    stage_data = {
        "stage": 5,
        "description": "Confidence threshold optimization",
        "model_thresholds": model_thresholds,
        "per_class_thresholds": {k: dict(v) for k, v in per_class_thresholds.items()},
        "recommended_ensemble_threshold": avg_threshold,
    }
    
    save_stage_result(5, stage_data)
    
    print(f"\n  ✓ Threshold optimization complete:")
    for path, thresh in model_thresholds.items():
        print(f"    {Path(path).parent.parent.name}: {thresh:.2f}")
    print(f"\n  Recommended ensemble threshold: {avg_threshold:.2f}")
    
    return stage_data


# =============================================================================
# STAGE 6: Generate Ensemble Submission
# =============================================================================

def run_stage6(cfg: Config, stage4_result: Dict, stage5_result: Dict) -> Dict[str, Any]:
    """Create pseudo-ensemble and generate final submission."""
    print_stage_header(6, "GENERATE ENSEMBLE SUBMISSION")
    
    model_paths = stage4_result.get("model_paths", [])
    if not model_paths:
        print("  ERROR: No model paths found!")
        return {}
    
    # Get threshold from Stage 5
    conf_threshold = stage5_result.get("recommended_ensemble_threshold", 0.25)
    
    print(f"\n  Creating pseudo-ensemble with {len(model_paths)} models...")
    print(f"  Confidence threshold: {conf_threshold:.2f}")
    
    ensemble = PseudoEnsemble(
        model_paths=model_paths,
        device=cfg.inference.device,
    )
    
    # Generate submission
    test_images = cfg.paths.abs_test_images
    output_dir = cfg.paths.abs_submissions_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_csv = output_dir / f"submission_ensemble_{timestamp}.csv"
    
    submission_path = ensemble.predict_and_save(
        image_dir=str(test_images),
        output_csv=str(output_csv),
        conf_threshold=0.1,  # Low for WBF
        final_conf_threshold=conf_threshold,
    )
    
    stage_data = {
        "stage": 6,
        "description": "Ensemble submission generation",
        "model_paths": model_paths,
        "confidence_threshold": conf_threshold,
        "submission_path": str(submission_path),
        "timestamp": timestamp,
    }
    
    save_stage_result(6, stage_data)
    
    print(f"\n  ✓ Submission generated: {submission_path}")
    
    return stage_data


# =============================================================================
# MAIN ORCHESTRATION
# =============================================================================

def load_config() -> Config:
    """Load config from YAML file if it exists, otherwise use defaults."""
    yaml_path = PROJECT_ROOT / "configs" / "config.yaml"
    if yaml_path.exists():
        return Config.from_yaml(yaml_path)
    return default_config


def run_all_stages(start_stage: str = "1"):
    """Run all stages sequentially from the specified starting point.
    
    Args:
        start_stage: Stage to start from. Can be "1", "2", "2b", "3", "4", "5", or "6".
                     "2b" skips the LR sweep (Phase 2a) and starts from the random search.
    """
    print("\n" + "=" * 70)
    print("SYSTEMATIC TUNING AND PSEUDO-ENSEMBLE CREATION")
    print("=" * 70)
    print(f"\nStarting from Stage {start_stage}")
    print(f"Results will be saved to: {RESULTS_DIR}")
    
    cfg = load_config()
    tables = load_tables(cfg)
    
    # Parse start_stage
    skip_lr_sweep = start_stage == "2b"
    numeric_stage = 2 if start_stage == "2b" else int(start_stage)
    
    # Stage results
    results = {}
    
    # Stage 1: Augmentation presets
    if numeric_stage <= 1:
        results[1] = run_stage1(tables, cfg)
    else:
        results[1] = load_latest_stage_result(1) or {}
        print(f"\n  [Skipping Stage 1 - loading previous result]")
    
    # Stage 2: Hyperparameter search
    if numeric_stage <= 2:
        results[2] = run_stage2(tables, cfg, results[1], skip_lr_sweep=skip_lr_sweep)
    else:
        results[2] = load_latest_stage_result(2) or {}
        print(f"\n  [Skipping Stage 2 - loading previous result]")
    
    # Stage 3: Augmentation fine-tuning
    if numeric_stage <= 3:
        results[3] = run_stage3(tables, cfg, results[2])
    else:
        results[3] = load_latest_stage_result(3) or {}
        print(f"\n  [Skipping Stage 3 - loading previous result]")
    
    # Stage 4: Train ensemble models
    if numeric_stage <= 4:
        results[4] = run_stage4(tables, cfg, results[3])
    else:
        results[4] = load_latest_stage_result(4) or {}
        print(f"\n  [Skipping Stage 4 - loading previous result]")
    
    # Stage 5: Confidence optimization
    if numeric_stage <= 5:
        results[5] = run_stage5(cfg, results[4])
    else:
        results[5] = load_latest_stage_result(5) or {}
        print(f"\n  [Skipping Stage 5 - loading previous result]")
    
    # Stage 6: Generate submission
    if numeric_stage <= 6:
        results[6] = run_stage6(cfg, results[4], results[5])
    
    # Final summary
    print("\n" + "=" * 70)
    print("TUNING COMPLETE!")
    print("=" * 70)
    
    if 1 in results and results[1]:
        print(f"\n  Stage 1 - Best augmentation preset: {results[1].get('best_preset', 'N/A')}")
    if 2 in results and results[2]:
        print(f"  Stage 2 - Best LR: {results[2].get('best_lr0', 'N/A')}")
    if 3 in results and results[3]:
        print(f"  Stage 3 - Best augmentation mAP: {results[3].get('best_map50', 'N/A'):.4f}")
    if 4 in results and results[4]:
        print(f"  Stage 4 - Best model mAP: {results[4].get('best_individual_map50', 'N/A'):.4f}")
    if 5 in results and results[5]:
        print(f"  Stage 5 - Recommended threshold: {results[5].get('recommended_ensemble_threshold', 'N/A'):.2f}")
    if 6 in results and results[6]:
        print(f"  Stage 6 - Submission: {results[6].get('submission_path', 'N/A')}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Systematic hyperparameter and augmentation tuning"
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Run complete pipeline (all 6 stages)"
    )
    parser.add_argument(
        "--stage", type=int, choices=[1, 2, 3, 4, 5, 6],
        help="Run a specific stage only"
    )
    parser.add_argument(
        "--from-stage", type=str, choices=["1", "2", "2b", "3", "4", "5", "6"],
        default="1",
        help="Start from this stage (loads previous results). Use '2b' to skip LR sweep and start from random search."
    )
    parser.add_argument(
        "--list-results", action="store_true",
        help="List all saved stage results"
    )
    
    args = parser.parse_args()
    
    if args.list_results:
        print("\nSaved stage results:")
        for f in sorted(RESULTS_DIR.glob("stage*.json")):
            print(f"  {f.name}")
        return 0
    
    if args.stage:
        # Run single stage
        cfg = load_config()
        tables = load_tables(cfg)
        
        if args.stage == 1:
            run_stage1(tables, cfg)
        elif args.stage == 2:
            prev = load_latest_stage_result(1) or {}
            run_stage2(tables, cfg, prev)
        elif args.stage == 3:
            prev = load_latest_stage_result(2) or {}
            run_stage3(tables, cfg, prev)
        elif args.stage == 4:
            prev = load_latest_stage_result(3) or {}
            run_stage4(tables, cfg, prev)
        elif args.stage == 5:
            prev = load_latest_stage_result(4) or {}
            run_stage5(cfg, prev)
        elif args.stage == 6:
            s4 = load_latest_stage_result(4) or {}
            s5 = load_latest_stage_result(5) or {}
            run_stage6(cfg, s4, s5)
    else:
        # Run all stages from starting point
        run_all_stages(start_stage=args.from_stage)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

