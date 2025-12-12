"""
utils.py - Utility Functions

Focused utilities for:
- Environment checking
- Run metrics extraction and comparison
- Directory management

Design Note:
    Visualization functions are intentionally omitted. 3LC Dashboard provides
    superior visualization, and YOLO's built-in `model.predict(save=True)`
    handles basic prediction visualization. Adding wrapper functions would
    create maintenance burden with little value.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Any
import csv

import torch

from .config import Config, default_config, PROJECT_ROOT


def check_environment(verbose: bool = True) -> Dict[str, Any]:
    """
    Check and report on the execution environment.
    
    Returns:
        Dict with environment information
    """
    import tlc
    
    env_info = {
        "pytorch_version": torch.__version__,
        "tlc_version": tlc.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "project_root": str(PROJECT_ROOT),
    }
    
    if torch.cuda.is_available():
        env_info["cuda_device_name"] = torch.cuda.get_device_name(0)
        env_info["cuda_memory_gb"] = torch.cuda.get_device_properties(0).total_memory / 1024**3
    
    if verbose:
        print("=" * 60)
        print("ENVIRONMENT CHECK")
        print("=" * 60)
        print(f"  PyTorch:      {env_info['pytorch_version']}")
        print(f"  3LC:          {env_info['tlc_version']}")
        print(f"  CUDA:         {'Available' if env_info['cuda_available'] else 'Not available'}")
        if env_info["cuda_available"]:
            print(f"  GPU:          {env_info['cuda_device_name']}")
            print(f"  GPU Memory:   {env_info['cuda_memory_gb']:.1f} GB")
        print(f"  Project Root: {env_info['project_root']}")
        print("=" * 60)
    
    return env_info


def ensure_directories(cfg: Config = default_config) -> None:
    """Create necessary directories if they don't exist."""
    dirs_to_create = [
        cfg.paths.abs_outputs_dir,
        cfg.paths.abs_predictions_dir,
        cfg.paths.abs_submissions_dir,
        cfg.paths.abs_runs_dir,
    ]
    
    for directory in dirs_to_create:
        directory.mkdir(parents=True, exist_ok=True)


# =============================================================================
# RUN METRICS AND COMPARISON
# =============================================================================

def get_run_metrics(run_name: str, cfg: Config = default_config) -> Optional[Dict[str, float]]:
    """
    Extract final metrics from a training run's results.csv.
    
    Args:
        run_name: Name of the training run
        cfg: Config for path resolution
        
    Returns:
        Dict with map50, map50_95, precision, recall or None if not found
    """
    # Check multiple possible locations
    possible_paths = [
        cfg.paths.abs_runs_dir / run_name / "results.csv",
        cfg.paths.abs_runs_dir / "detect" / run_name / "results.csv",
    ]
    
    results_csv = None
    for path in possible_paths:
        if path.exists():
            results_csv = path
            break
    
    if results_csv is None:
        return None
    
    # Parse results.csv (YOLO format)
    try:
        with open(results_csv, "r") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        
        if not rows:
            return None
        
        # Get last row (final epoch)
        last_row = rows[-1]
        
        # Clean column names (YOLO adds spaces)
        metrics = {}
        for key, value in last_row.items():
            clean_key = key.strip()
            try:
                metrics[clean_key] = float(value)
            except (ValueError, TypeError):
                pass
        
        # Map to standard names
        return {
            "map50": metrics.get("metrics/mAP50(B)", 0.0),
            "map50_95": metrics.get("metrics/mAP50-95(B)", 0.0),
            "precision": metrics.get("metrics/precision(B)", 0.0),
            "recall": metrics.get("metrics/recall(B)", 0.0),
            "train_box_loss": metrics.get("train/box_loss", 0.0),
            "train_cls_loss": metrics.get("train/cls_loss", 0.0),
            "val_box_loss": metrics.get("val/box_loss", 0.0),
            "val_cls_loss": metrics.get("val/cls_loss", 0.0),
        }
        
    except Exception as e:
        print(f"  Warning: Could not parse {results_csv}: {e}")
        return None


def list_training_runs(cfg: Config = default_config) -> List[Dict[str, Any]]:
    """
    List all training runs with their metrics.
    
    Returns:
        List of dicts with run_name, weights_path, metrics, and timestamp
    """
    runs_dir = cfg.paths.abs_runs_dir
    
    # Check both direct and detect subdirectory
    search_dirs = [runs_dir]
    if (runs_dir / "detect").exists():
        search_dirs.append(runs_dir / "detect")
    
    runs = []
    for search_dir in search_dirs:
        for run_dir in search_dir.iterdir():
            if not run_dir.is_dir():
                continue
            
            weights_path = run_dir / "weights" / "best.pt"
            if not weights_path.exists():
                continue
            
            run_info = {
                "run_name": run_dir.name,
                "weights_path": str(weights_path),
                "timestamp": run_dir.stat().st_mtime,
                "metrics": get_run_metrics(run_dir.name, cfg),
            }
            runs.append(run_info)
    
    # Sort by timestamp (most recent first)
    runs.sort(key=lambda x: x["timestamp"], reverse=True)
    
    return runs


def print_training_runs(cfg: Config = default_config) -> None:
    """Print summary table of all training runs."""
    runs = list_training_runs(cfg)
    
    print("=" * 80)
    print("TRAINING RUNS")
    print("=" * 80)
    
    if not runs:
        print("  No training runs found.")
        print(f"  Runs directory: {cfg.paths.abs_runs_dir}")
        return
    
    print(f"\n{'Run Name':<35} {'mAP@0.5':>10} {'Precision':>10} {'Recall':>10}")
    print("-" * 80)
    
    for run in runs:
        metrics = run["metrics"] or {}
        print(f"{run['run_name']:<35} "
              f"{metrics.get('map50', 0):>10.4f} "
              f"{metrics.get('precision', 0):>10.4f} "
              f"{metrics.get('recall', 0):>10.4f}")
    
    print("-" * 80)
    print(f"Total runs: {len(runs)}")
    print("=" * 80)


def find_latest_weights(cfg: Config = default_config) -> Optional[Path]:
    """Find the most recently trained model's best weights."""
    runs = list_training_runs(cfg)
    if not runs:
        return None
    return Path(runs[0]["weights_path"])


def compare_runs(
    run_names: List[str],
    cfg: Config = default_config,
    sort_by: str = "map50",
) -> List[Dict[str, Any]]:
    """
    Compare multiple runs and return sorted results.
    
    Args:
        run_names: List of run names to compare
        cfg: Config for path resolution
        sort_by: Metric to sort by (map50, map50_95, precision, recall)
        
    Returns:
        List of dicts with run metrics, sorted by specified metric
    """
    results = []
    
    for name in run_names:
        metrics = get_run_metrics(name, cfg)
        if metrics:
            results.append({"run_name": name, **metrics})
        else:
            print(f"  Warning: Could not load metrics for '{name}'")
    
    # Sort by specified metric
    results.sort(key=lambda x: x.get(sort_by, 0), reverse=True)
    
    return results


def print_run_comparison(
    run_names: List[str],
    cfg: Config = default_config,
    sort_by: str = "map50",
) -> None:
    """Print formatted comparison of multiple runs."""
    results = compare_runs(run_names, cfg, sort_by)
    
    print("\n" + "=" * 80)
    print("RUN COMPARISON")
    print("=" * 80)
    
    if not results:
        print("  No valid runs to compare.")
        return
    
    print(f"\n{'Rank':<5} {'Run Name':<30} {'mAP@0.5':>10} {'mAP@0.5:95':>12} {'P':>8} {'R':>8}")
    print("-" * 80)
    
    for i, r in enumerate(results, 1):
        print(f"{i:<5} {r['run_name']:<30} "
              f"{r['map50']:>10.4f} "
              f"{r['map50_95']:>12.4f} "
              f"{r['precision']:>8.4f} "
              f"{r['recall']:>8.4f}")
    
    print("-" * 80)
    best = results[0]
    print(f"Best: {best['run_name']} (mAP@0.5 = {best['map50']:.4f})")
    print("=" * 80)


# =============================================================================
# SUBMISSION UTILITIES
# =============================================================================

def compare_submissions(
    csv_paths: List[Path],
    cfg: Config = default_config,
) -> Dict[str, Any]:
    """
    Compare multiple submission files.
    
    Returns:
        Dict with comparison statistics
    """
    import pandas as pd
    
    submissions = {}
    for path in csv_paths:
        if path.exists():
            df = pd.read_csv(path)
            submissions[path.stem] = df
    
    if len(submissions) < 2:
        return {"error": "Need at least 2 submissions to compare"}
    
    comparison = {
        "submissions": list(submissions.keys()),
        "per_submission": {},
    }
    
    for name, df in submissions.items():
        n_boxes = 0
        n_no_box = 0
        
        for _, row in df.iterrows():
            pred = str(row.get("prediction_string", ""))
            if pred == "no box":
                n_no_box += 1
            else:
                n_boxes += len(pred.split()) // 6
        
        comparison["per_submission"][name] = {
            "total_images": len(df),
            "total_boxes": n_boxes,
            "images_no_box": n_no_box,
            "avg_boxes": n_boxes / len(df) if len(df) > 0 else 0,
        }
    
    return comparison