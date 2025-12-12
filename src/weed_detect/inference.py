"""
inference.py - Inference Pipeline for Cotton Weed Detection

Handles:
- Model prediction on test set
- Kaggle submission CSV generation
- Confidence threshold optimization (allowed by competition rules)
- Submission validation

Confidence Optimization:
    Finding the optimal confidence threshold is often overlooked but can
    significantly impact mAP@0.5. This module provides tools to sweep
    thresholds on validation data before applying to test predictions.
"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from collections import defaultdict
import csv
import shutil

import pandas as pd
from tlc_ultralytics import YOLO

from .config import Config, default_config, PROJECT_ROOT


# =============================================================================
# CORE INFERENCE
# =============================================================================

def find_best_weights(cfg: Config = default_config, run_name: Optional[str] = None) -> Optional[Path]:
    """
    Find best.pt weights file, checking multiple locations.
    
    Search order:
        1. Specific run if run_name provided
        2. Most recent run in runs directory
        3. Models directory
    """
    runs_dir = cfg.paths.abs_runs_dir
    
    # Specific run
    if run_name:
        weights = runs_dir / run_name / "weights" / "best.pt"
        if weights.exists():
            return weights
    
    # Most recent run
    if runs_dir.exists():
        detect_dir = runs_dir / "detect" if (runs_dir / "detect").exists() else runs_dir
        run_dirs = [d for d in detect_dir.iterdir() if d.is_dir() and (d / "weights" / "best.pt").exists()]
        if run_dirs:
            latest = max(run_dirs, key=lambda d: d.stat().st_mtime)
            return latest / "weights" / "best.pt"
    
    return None


def predict(
    cfg: Config = default_config,
    weights_path: Optional[Union[str, Path]] = None,
    source: Optional[Union[str, Path]] = None,
    confidence: Optional[float] = None,
    save_predictions: bool = True,
) -> List[Any]:
    """
    Run inference on images.
    
    Args:
        cfg: Configuration object
        weights_path: Path to model weights (auto-detected if None)
        source: Path to images (defaults to test images)
        confidence: Confidence threshold (uses config if None)
        save_predictions: Whether to save prediction text files
        
    Returns:
        List of YOLO Results objects
    """
    # Find weights
    if weights_path is None:
        weights_path = find_best_weights(cfg)
        if weights_path is None:
            raise FileNotFoundError(
                "No model weights found. Train a model first or specify weights_path."
            )
    weights_path = Path(weights_path)
    
    # Source defaults to test images
    if source is None:
        source = cfg.paths.abs_test_images
    
    # Confidence threshold
    conf = confidence if confidence is not None else cfg.inference.confidence_threshold
    
    print("=" * 60)
    print("RUNNING INFERENCE")
    print("=" * 60)
    print(f"\n  Weights: {weights_path}")
    print(f"  Source:  {source}")
    print(f"  Confidence: {conf}")
    
    # Load model
    model = YOLO(str(weights_path))
    
    # Setup output directory
    pred_dir = cfg.paths.abs_predictions_dir
    if pred_dir.exists():
        shutil.rmtree(pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)
    
    # Run inference
    results = model.predict(
        source=str(source),
        conf=conf,
        iou=cfg.inference.iou_threshold,
        max_det=cfg.inference.max_det,
        device=cfg.inference.device,
        imgsz=cfg.training.image_size,
        save=False,
        save_txt=save_predictions,
        save_conf=save_predictions,
        project=str(pred_dir.parent),
        name=pred_dir.name,
        exist_ok=True,
    )
    
    print(f"\n  âœ“ Processed {len(results)} images")
    
    return results


# =============================================================================
# SUBMISSION GENERATION
# =============================================================================

def create_submission_csv(
    cfg: Config = default_config,
    weights_path: Optional[Union[str, Path]] = None,
    confidence: Optional[float] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Generate Kaggle submission CSV from test predictions.
    
    Submission format:
        image_id,prediction_string
        img_001,"0 0.95 0.5 0.5 0.2 0.3 1 0.87 0.7 0.4 0.15 0.2"
        img_002,"no box"
    
    Args:
        cfg: Configuration object
        weights_path: Path to model weights
        confidence: Confidence threshold
        output_path: Output CSV path (defaults to submissions dir)
        
    Returns:
        Path to generated submission file
    """
    from .data import get_test_images
    
    # Run predictions
    results = predict(cfg, weights_path=weights_path, confidence=confidence)
    
    # Get test images for ordering
    test_images = get_test_images(cfg)
    
    # Output path
    if output_path is None:
        submissions_dir = cfg.paths.abs_submissions_dir
        submissions_dir.mkdir(parents=True, exist_ok=True)
        output_path = submissions_dir / cfg.paths.submission_file
    output_path = Path(output_path)
    
    print("\n" + "=" * 60)
    print("GENERATING SUBMISSION")
    print("=" * 60)
    
    # Build submission data
    submission_data = []
    total_boxes = 0
    images_with_preds = 0
    
    # Create mapping from result path to result
    results_map = {Path(r.path).stem: r for r in results}
    
    for img_path in test_images:
        image_id = img_path.stem
        result = results_map.get(image_id)
        
        if result is not None and result.boxes is not None and len(result.boxes) > 0:
            pred_parts = []
            for box in result.boxes:
                cls = int(box.cls.item())
                conf = float(box.conf.item())
                xywhn = box.xywhn[0].tolist()
                
                # Kaggle format: class conf x_center y_center width height
                pred_parts.extend([
                    str(cls),
                    f"{conf:.6f}",
                    f"{xywhn[0]:.6f}",
                    f"{xywhn[1]:.6f}",
                    f"{xywhn[2]:.6f}",
                    f"{xywhn[3]:.6f}",
                ])
            
            prediction_string = " ".join(pred_parts)
            total_boxes += len(result.boxes)
            images_with_preds += 1
        else:
            prediction_string = "no box"
        
        submission_data.append({
            "image_id": image_id,
            "prediction_string": prediction_string,
        })
    
    # Write CSV
    df = pd.DataFrame(submission_data)
    df.to_csv(output_path, index=False)
    
    # Statistics
    print(f"\n  Statistics:")
    print(f"    Total images:      {len(submission_data)}")
    print(f"    With predictions:  {images_with_preds}")
    print(f"    Without (no box):  {len(submission_data) - images_with_preds}")
    print(f"    Total boxes:       {total_boxes}")
    if len(submission_data) > 0:
        print(f"    Avg boxes/image:   {total_boxes / len(submission_data):.2f}")
    
    print(f"\n  âœ“ Submission saved: {output_path}")
    
    return output_path


def validate_submission(csv_path: Union[str, Path], cfg: Config = default_config) -> Dict[str, Any]:
    """
    Validate a submission CSV file.
    
    Returns:
        Dict with validation results and any errors found
    """
    csv_path = Path(csv_path)
    errors = []
    warnings = []
    
    if not csv_path.exists():
        return {"valid": False, "errors": [f"File not found: {csv_path}"]}
    
    df = pd.read_csv(csv_path)
    
    # Check columns
    expected_cols = ["image_id", "prediction_string"]
    if list(df.columns) != expected_cols:
        errors.append(f"Wrong columns: {list(df.columns)}, expected {expected_cols}")
    
    # Check row count
    from .data import get_test_images
    test_images = get_test_images(cfg)
    if len(df) != len(test_images):
        warnings.append(f"Row count ({len(df)}) doesn't match test images ({len(test_images)})")
    
    # Validate prediction format
    invalid_rows = []
    for idx, row in df.iterrows():
        pred = str(row.get("prediction_string", ""))
        if pred == "no box":
            continue
        
        values = pred.split()
        if len(values) % 6 != 0:
            invalid_rows.append(idx)
            continue
        
        # Check value ranges
        for i in range(0, len(values), 6):
            try:
                cls = int(values[i])
                conf = float(values[i + 1])
                coords = [float(values[i + j]) for j in range(2, 6)]
                
                if cls not in [0, 1, 2]:
                    invalid_rows.append(idx)
                if not (0 <= conf <= 1):
                    invalid_rows.append(idx)
                if not all(0 <= c <= 1 for c in coords):
                    invalid_rows.append(idx)
            except (ValueError, IndexError):
                invalid_rows.append(idx)
    
    if invalid_rows:
        errors.append(f"Invalid prediction format in {len(invalid_rows)} rows")
    
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "rows": len(df),
    }


# =============================================================================
# CONFIDENCE THRESHOLD OPTIMIZATION
# =============================================================================

def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """
    Calculate IoU between two YOLO-format boxes [x_center, y_center, width, height].
    """
    def to_corners(box):
        x, y, w, h = box
        return [x - w/2, y - h/2, x + w/2, y + h/2]
    
    b1 = to_corners(box1)
    b2 = to_corners(box2)
    
    # Intersection
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    intersection = (x2 - x1) * (y2 - y1)
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def compute_metrics_at_threshold(
    predictions: List[Dict],
    ground_truth: List[Dict],
    conf_threshold: float,
    iou_threshold: float = 0.5,
    num_classes: int = 3,
) -> Dict[str, Any]:
    """
    Compute precision, recall, F1 at a confidence threshold.
    
    Args:
        predictions: List of dicts with image_id, class_id, confidence, box
        ground_truth: List of dicts with image_id, class_id, box
        conf_threshold: Confidence threshold to apply
        iou_threshold: IoU threshold for matching
        num_classes: Number of classes
        
    Returns:
        Dict with per-class and overall metrics
    """
    filtered_preds = [p for p in predictions if p["confidence"] >= conf_threshold]
    
    # Group by image
    preds_by_image = defaultdict(list)
    gt_by_image = defaultdict(list)
    
    for p in filtered_preds:
        preds_by_image[p["image_id"]].append(p)
    for g in ground_truth:
        gt_by_image[g["image_id"]].append(g)
    
    # Per-class counts
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    
    all_images = set(preds_by_image.keys()) | set(gt_by_image.keys())
    
    for img_id in all_images:
        img_preds = sorted(preds_by_image[img_id], key=lambda x: x["confidence"], reverse=True)
        img_gt = gt_by_image[img_id]
        matched_gt = set()
        
        for pred in img_preds:
            pred_class = pred["class_id"]
            pred_box = pred["box"]
            
            best_iou = 0
            best_gt_idx = -1
            
            for gt_idx, gt in enumerate(img_gt):
                if gt_idx in matched_gt or gt["class_id"] != pred_class:
                    continue
                
                iou = calculate_iou(pred_box, gt["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            if best_iou >= iou_threshold:
                tp[pred_class] += 1
                matched_gt.add(best_gt_idx)
            else:
                fp[pred_class] += 1
        
        for gt_idx, gt in enumerate(img_gt):
            if gt_idx not in matched_gt:
                fn[gt["class_id"]] += 1
    
    # Compute metrics
    metrics = {"per_class": {}, "threshold": conf_threshold}
    total_tp, total_fp, total_fn = 0, 0, 0
    
    for cls in range(num_classes):
        cls_tp, cls_fp, cls_fn = tp[cls], fp[cls], fn[cls]
        total_tp += cls_tp
        total_fp += cls_fp
        total_fn += cls_fn
        
        precision = cls_tp / (cls_tp + cls_fp) if (cls_tp + cls_fp) > 0 else 0
        recall = cls_tp / (cls_tp + cls_fn) if (cls_tp + cls_fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics["per_class"][cls] = {
            "precision": precision, "recall": recall, "f1": f1,
            "tp": cls_tp, "fp": cls_fp, "fn": cls_fn,
        }
    
    overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    overall_f1 = 2 * overall_precision * overall_recall / (overall_precision + overall_recall) \
                 if (overall_precision + overall_recall) > 0 else 0
    
    metrics["overall"] = {
        "precision": overall_precision, "recall": overall_recall, "f1": overall_f1,
        "tp": total_tp, "fp": total_fp, "fn": total_fn,
    }
    
    return metrics


def optimize_confidence_threshold(
    model: YOLO,
    val_images_path: Union[str, Path],
    val_labels_path: Union[str, Path],
    thresholds: Optional[List[float]] = None,
    optimize_for: str = "f1",
    device: int = 0,
) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Find optimal confidence threshold by evaluating on validation set.
    
    Args:
        model: Loaded YOLO model
        val_images_path: Path to validation images
        val_labels_path: Path to validation labels
        thresholds: List of thresholds to evaluate
        optimize_for: Metric to optimize ('f1', 'precision', 'recall')
        device: GPU device
        
    Returns:
        Tuple of (optimal_threshold, all_metrics)
    """
    if thresholds is None:
        thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
    
    val_images_path = Path(val_images_path)
    val_labels_path = Path(val_labels_path)
    
    print("=" * 60)
    print("CONFIDENCE THRESHOLD OPTIMIZATION")
    print("=" * 60)
    print(f"\n  Evaluating {len(thresholds)} thresholds on validation set...")
    
    # Run inference at very low threshold
    results = model.predict(
        source=str(val_images_path),
        conf=0.001,
        device=device,
        verbose=False,
    )
    
    # Collect predictions
    predictions = []
    for result in results:
        image_id = Path(result.path).stem
        if result.boxes is not None:
            for box in result.boxes:
                predictions.append({
                    "image_id": image_id,
                    "class_id": int(box.cls.item()),
                    "confidence": float(box.conf.item()),
                    "box": box.xywhn[0].tolist(),
                })
    
    # Collect ground truth
    ground_truth = []
    for label_file in val_labels_path.glob("*.txt"):
        image_id = label_file.stem
        if label_file.stat().st_size > 0:
            with open(label_file, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        ground_truth.append({
                            "image_id": image_id,
                            "class_id": int(parts[0]),
                            "box": [float(parts[i]) for i in range(1, 5)],
                        })
    
    # Evaluate at each threshold
    all_metrics = []
    best_value = 0
    best_thresh = 0.25
    
    for thresh in thresholds:
        metrics = compute_metrics_at_threshold(predictions, ground_truth, thresh)
        all_metrics.append(metrics)
        
        value = metrics["overall"][optimize_for]
        if value > best_value:
            best_value = value
            best_thresh = thresh
    
    # Print results
    print(f"\n  {'Threshold':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("  " + "-" * 45)
    for m in all_metrics:
        marker = " *" if m["threshold"] == best_thresh else ""
        print(f"  {m['threshold']:>10.2f} "
              f"{m['overall']['precision']:>10.4f} "
              f"{m['overall']['recall']:>10.4f} "
              f"{m['overall']['f1']:>10.4f}{marker}")
    
    print(f"\n  âœ“ Optimal threshold: {best_thresh:.2f} ({optimize_for} = {best_value:.4f})")
    
    return best_thresh, all_metrics


def predict_with_optimized_threshold(
    cfg: Config = default_config,
    weights_path: Optional[Union[str, Path]] = None,
    optimize_for: str = "f1",
    output_path: Optional[Union[str, Path]] = None,
) -> Tuple[Path, float]:
    """
    Full pipeline: optimize threshold on validation, generate test submission.
    
    Args:
        cfg: Configuration
        weights_path: Model weights path
        optimize_for: Metric to optimize
        output_path: Submission output path
        
    Returns:
        Tuple of (submission_path, optimal_threshold)
    """
    # Find weights
    if weights_path is None:
        weights_path = find_best_weights(cfg)
        if weights_path is None:
            raise FileNotFoundError("No model weights found.")
    
    model = YOLO(str(weights_path))
    
    # Optimize threshold
    best_thresh, _ = optimize_confidence_threshold(
        model=model,
        val_images_path=cfg.paths.abs_val_images,
        val_labels_path=cfg.paths.abs_val_labels,
        optimize_for=optimize_for,
        device=cfg.inference.device,
    )
    
    # Generate submission with optimized threshold
    submission_path = create_submission_csv(
        cfg=cfg,
        weights_path=weights_path,
        confidence=best_thresh,
        output_path=output_path,
    )
    
    return submission_path, best_thresh


def analyze_predictions(
    results: List[Any],
    cfg: Config = default_config,
) -> Dict[str, Any]:
    """
    Analyze prediction statistics.
    
    Returns:
        Dict with class distribution, confidence stats, etc.
    """
    class_counts = defaultdict(int)
    confidences = []
    boxes_per_image = []
    images_with_preds = 0
    
    for result in results:
        n_boxes = 0
        if result.boxes is not None:
            for box in result.boxes:
                cls = int(box.cls.item())
                conf = float(box.conf.item())
                class_counts[cls] += 1
                confidences.append(conf)
                n_boxes += 1
        
        boxes_per_image.append(n_boxes)
        if n_boxes > 0:
            images_with_preds += 1
    
    stats = {
        "total_images": len(results),
        "images_with_detections": images_with_preds,
        "total_boxes": sum(class_counts.values()),
        "class_distribution": dict(class_counts),
        "avg_boxes_per_image": sum(boxes_per_image) / len(boxes_per_image) if boxes_per_image else 0,
    }
    
    if confidences:
        stats["confidence_mean"] = sum(confidences) / len(confidences)
        stats["confidence_min"] = min(confidences)
        stats["confidence_max"] = max(confidences)
    
    return stats


# =============================================================================
# PER-CLASS CONFIDENCE THRESHOLD OPTIMIZATION
# =============================================================================

def find_per_class_thresholds(
    model: YOLO,
    val_images_path: Union[str, Path],
    val_labels_path: Union[str, Path],
    thresholds: Optional[List[float]] = None,
    optimize_for: str = "f1",
    num_classes: int = 3,
    device: int = 0,
) -> Tuple[Dict[int, float], Dict[int, List[Dict[str, Any]]]]:
    """
    Find optimal confidence threshold for each class independently.
    
    Different weed classes may have different optimal thresholds based on
    visual distinctiveness and model confidence calibration. For instance,
    Carpetweed (small, ground-hugging) often benefits from a lower threshold
    than Palmer Amaranth (tall, distinctive).
    
    Args:
        model: Loaded YOLO model
        val_images_path: Path to validation images
        val_labels_path: Path to validation labels
        thresholds: List of thresholds to evaluate
        optimize_for: Metric to optimize ('f1', 'precision', 'recall')
        num_classes: Number of classes
        device: GPU device
        
    Returns:
        Tuple of (per_class_thresholds dict, per_class_metrics dict)
    """
    if thresholds is None:
        thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
    
    val_images_path = Path(val_images_path)
    val_labels_path = Path(val_labels_path)
    
    print("=" * 70)
    print("PER-CLASS CONFIDENCE THRESHOLD OPTIMIZATION")
    print("=" * 70)
    
    # Run inference at very low threshold to capture all potential detections
    results = model.predict(
        source=str(val_images_path),
        conf=0.001,
        device=device,
        verbose=False,
    )
    
    # Collect all predictions
    predictions = []
    for result in results:
        image_id = Path(result.path).stem
        if result.boxes is not None:
            for box in result.boxes:
                predictions.append({
                    "image_id": image_id,
                    "class_id": int(box.cls.item()),
                    "confidence": float(box.conf.item()),
                    "box": box.xywhn[0].tolist(),
                })
    
    # Collect ground truth
    ground_truth = []
    for label_file in val_labels_path.glob("*.txt"):
        image_id = label_file.stem
        if label_file.stat().st_size > 0:
            with open(label_file, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        ground_truth.append({
                            "image_id": image_id,
                            "class_id": int(parts[0]),
                            "box": [float(parts[i]) for i in range(1, 5)],
                        })
    
    class_names = ["Carpetweed", "Morning Glory", "Palmer Amaranth"]
    best_thresholds = {}
    all_class_metrics = {}
    
    for cls in range(num_classes):
        cls_preds = [p for p in predictions if p["class_id"] == cls]
        cls_gt = [g for g in ground_truth if g["class_id"] == cls]
        
        cls_name = class_names[cls] if cls < len(class_names) else f"Class {cls}"
        print(f"\n  {cls_name}:")
        print(f"    Predictions: {len(cls_preds)}, Ground truth: {len(cls_gt)}")
        
        if len(cls_gt) == 0:
            print(f"    ⚠ No ground truth for this class, using default threshold 0.25")
            best_thresholds[cls] = 0.25
            all_class_metrics[cls] = []
            continue
        
        # Evaluate thresholds for this class
        class_metrics = []
        best_value = 0
        best_thresh = 0.25
        
        for thresh in thresholds:
            metrics = _compute_single_class_metrics(cls_preds, cls_gt, thresh)
            class_metrics.append({"threshold": thresh, **metrics})
            
            value = metrics[optimize_for]
            if value > best_value:
                best_value = value
                best_thresh = thresh
        
        best_thresholds[cls] = best_thresh
        all_class_metrics[cls] = class_metrics
        
        print(f"    Best threshold: {best_thresh:.2f} ({optimize_for}={best_value:.4f})")
    
    # Summary
    print("\n" + "=" * 70)
    print("PER-CLASS THRESHOLD SUMMARY")
    print("=" * 70)
    print(f"\n  {'Class':<20} {'Threshold':>12} {'Best ' + optimize_for.upper():>15}")
    print("  " + "-" * 50)
    
    for cls in range(num_classes):
        cls_name = class_names[cls] if cls < len(class_names) else f"Class {cls}"
        thresh = best_thresholds[cls]
        
        if all_class_metrics[cls]:
            best_m = next((m for m in all_class_metrics[cls] if m["threshold"] == thresh), None)
            best_val = best_m[optimize_for] if best_m else 0
        else:
            best_val = 0
        
        print(f"  {cls_name:<20} {thresh:>12.2f} {best_val:>15.4f}")
    
    print("=" * 70)
    
    return best_thresholds, all_class_metrics


def _compute_single_class_metrics(
    predictions: List[Dict],
    ground_truth: List[Dict],
    conf_threshold: float,
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute metrics for a single class at a confidence threshold.
    
    This is used internally by find_per_class_thresholds to evaluate
    each class independently. The matching logic follows standard COCO
    evaluation: predictions are sorted by confidence and greedily matched
    to ground truth boxes with IoU >= threshold.
    """
    filtered_preds = [p for p in predictions if p["confidence"] >= conf_threshold]
    
    # Group by image for proper matching
    preds_by_image = defaultdict(list)
    gt_by_image = defaultdict(list)
    
    for p in filtered_preds:
        preds_by_image[p["image_id"]].append(p)
    for g in ground_truth:
        gt_by_image[g["image_id"]].append(g)
    
    tp, fp, fn = 0, 0, 0
    all_images = set(preds_by_image.keys()) | set(gt_by_image.keys())
    
    for img_id in all_images:
        img_preds = sorted(preds_by_image[img_id], key=lambda x: x["confidence"], reverse=True)
        img_gt = gt_by_image[img_id]
        matched_gt = set()
        
        for pred in img_preds:
            best_iou = 0
            best_gt_idx = -1
            
            for gt_idx, gt in enumerate(img_gt):
                if gt_idx in matched_gt:
                    continue
                
                iou = calculate_iou(pred["box"], gt["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            if best_iou >= iou_threshold:
                tp += 1
                matched_gt.add(best_gt_idx)
            else:
                fp += 1
        
        fn += len(img_gt) - len(matched_gt)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def create_submission_with_per_class_thresholds(
    cfg: Config = default_config,
    weights_path: Optional[Union[str, Path]] = None,
    class_thresholds: Optional[Dict[int, float]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Generate submission CSV using per-class confidence thresholds.
    
    This approach allows different confidence cutoffs for each weed type,
    which can improve overall mAP when classes have different confidence
    distributions. For example, if Carpetweed predictions are typically
    lower confidence but still accurate, you can use a lower threshold
    for that class specifically.
    
    Args:
        cfg: Configuration object
        weights_path: Path to model weights
        class_thresholds: Dict mapping class_id to threshold (default: 0.25 for all)
        output_path: Output CSV path
        
    Returns:
        Path to generated submission file
    """
    from .data import get_test_images
    
    if class_thresholds is None:
        class_thresholds = {0: 0.25, 1: 0.25, 2: 0.25}
    
    # Find weights
    if weights_path is None:
        weights_path = find_best_weights(cfg)
        if weights_path is None:
            raise FileNotFoundError("No model weights found.")
    weights_path = Path(weights_path)
    
    # Load model
    model = YOLO(str(weights_path))
    
    # Get test images
    test_images = get_test_images(cfg)
    
    # Output path
    if output_path is None:
        submissions_dir = cfg.paths.abs_submissions_dir
        submissions_dir.mkdir(parents=True, exist_ok=True)
        output_path = submissions_dir / "submission_per_class_thresh.csv"
    output_path = Path(output_path)
    
    print("=" * 70)
    print("GENERATING SUBMISSION WITH PER-CLASS THRESHOLDS")
    print("=" * 70)
    print("\n  Thresholds:")
    class_names = ["Carpetweed", "Morning Glory", "Palmer Amaranth"]
    for cls, thresh in sorted(class_thresholds.items()):
        cls_name = class_names[cls] if cls < len(class_names) else f"Class {cls}"
        print(f"    {cls_name}: {thresh:.2f}")
    
    # Run inference at minimum threshold (with some margin)
    min_thresh = min(class_thresholds.values()) * 0.5
    results = model.predict(
        source=str(cfg.paths.abs_test_images),
        conf=max(0.001, min_thresh),
        iou=cfg.inference.iou_threshold,
        max_det=cfg.inference.max_det,
        device=cfg.inference.device,
        imgsz=cfg.training.image_size,
        verbose=False,
    )
    
    # Build submission with per-class filtering
    results_map = {Path(r.path).stem: r for r in results}
    submission_data = []
    total_boxes = 0
    images_with_preds = 0
    
    for img_path in test_images:
        image_id = img_path.stem
        result = results_map.get(image_id)
        
        if result is not None and result.boxes is not None and len(result.boxes) > 0:
            pred_parts = []
            
            for box in result.boxes:
                cls = int(box.cls.item())
                conf = float(box.conf.item())
                
                # Apply per-class threshold
                thresh = class_thresholds.get(cls, 0.25)
                if conf < thresh:
                    continue
                
                xywhn = box.xywhn[0].tolist()
                pred_parts.extend([
                    str(cls),
                    f"{conf:.6f}",
                    f"{xywhn[0]:.6f}",
                    f"{xywhn[1]:.6f}",
                    f"{xywhn[2]:.6f}",
                    f"{xywhn[3]:.6f}",
                ])
            
            if pred_parts:
                prediction_string = " ".join(pred_parts)
                total_boxes += len(pred_parts) // 6
                images_with_preds += 1
            else:
                prediction_string = "no box"
        else:
            prediction_string = "no box"
        
        submission_data.append({
            "image_id": image_id,
            "prediction_string": prediction_string,
        })
    
    # Write CSV
    df = pd.DataFrame(submission_data)
    df.to_csv(output_path, index=False)
    
    print(f"\n  Statistics:")
    print(f"    Total images:      {len(submission_data)}")
    print(f"    With predictions:  {images_with_preds}")
    print(f"    Total boxes:       {total_boxes}")
    print(f"\n  ✓ Submission saved: {output_path}")
    
    return output_path


def full_inference_pipeline(
    cfg: Config = default_config,
    weights_path: Optional[Union[str, Path]] = None,
    optimize_thresholds: bool = True,
    per_class: bool = False,
    optimize_for: str = "f1",
    output_path: Optional[Union[str, Path]] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """
    Complete inference pipeline with optional threshold optimization.
    
    This is the recommended way to generate final submissions for the
    competition, as it provides a systematic approach to threshold
    selection based on validation performance. The pipeline:
    
    1. Optionally optimizes thresholds on validation set
    2. Applies optimized thresholds to test predictions
    3. Generates properly formatted submission CSV
    4. Returns metadata about the optimization process
    
    Args:
        cfg: Configuration object
        weights_path: Path to model weights (auto-detected if None)
        optimize_thresholds: Whether to optimize on validation first
        per_class: Use per-class thresholds (more fine-grained control)
        optimize_for: Metric to optimize ('f1', 'precision', 'recall')
        output_path: Output CSV path
        
    Returns:
        Tuple of (submission_path, metadata_dict with thresholds and metrics)
    """
    # Find weights
    if weights_path is None:
        weights_path = find_best_weights(cfg)
        if weights_path is None:
            raise FileNotFoundError("No model weights found.")
    
    metadata = {
        "weights_path": str(weights_path),
        "optimize_thresholds": optimize_thresholds,
        "per_class": per_class,
        "optimize_for": optimize_for,
    }
    
    model = YOLO(str(weights_path))
    
    if optimize_thresholds:
        if per_class:
            # Per-class optimization provides finer control
            class_thresholds, class_metrics = find_per_class_thresholds(
                model=model,
                val_images_path=cfg.paths.abs_val_images,
                val_labels_path=cfg.paths.abs_val_labels,
                optimize_for=optimize_for,
                device=cfg.inference.device,
            )
            metadata["class_thresholds"] = class_thresholds
            metadata["class_metrics"] = {k: list(v) for k, v in class_metrics.items()}
            
            submission_path = create_submission_with_per_class_thresholds(
                cfg=cfg,
                weights_path=weights_path,
                class_thresholds=class_thresholds,
                output_path=output_path,
            )
        else:
            # Global optimization (simpler, often sufficient)
            best_thresh, all_metrics = optimize_confidence_threshold(
                model=model,
                val_images_path=cfg.paths.abs_val_images,
                val_labels_path=cfg.paths.abs_val_labels,
                optimize_for=optimize_for,
                device=cfg.inference.device,
            )
            metadata["global_threshold"] = best_thresh
            metadata["threshold_metrics"] = all_metrics
            
            submission_path = create_submission_csv(
                cfg=cfg,
                weights_path=weights_path,
                confidence=best_thresh,
                output_path=output_path,
            )
    else:
        # No optimization, use default threshold from config
        submission_path = create_submission_csv(
            cfg=cfg,
            weights_path=weights_path,
            confidence=cfg.inference.confidence_threshold,
            output_path=output_path,
        )
        metadata["global_threshold"] = cfg.inference.confidence_threshold
    
    return submission_path, metadata