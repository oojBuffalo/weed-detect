"""
Confidence Threshold Optimization
=================================

Finding the optimal confidence threshold for inference is an often-overlooked
but highly impactful optimization. A threshold that's too high misses valid
detections (lower recall), while one that's too low creates false positives
(lower precision).

This module provides tools to:
1. Evaluate model at multiple thresholds
2. Find optimal threshold for mAP@0.5
3. Find threshold that maximizes F1 score
4. Per-class threshold optimization

Note: This optimization is allowed by competition rules since it's not
ensemble or TTA - it's simply tuning a scalar parameter for inference.

Usage:
    from confidence_tuning import optimize_threshold, evaluate_thresholds
    
    # Find optimal threshold
    best_thresh = optimize_threshold(model, val_tables)
    
    # Generate predictions with optimized threshold
    results = model.predict(source='test/images', conf=best_thresh)
"""

import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from collections import defaultdict


def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """
    Calculate IoU between two YOLO-format boxes.
    
    Args:
        box1, box2: [x_center, y_center, width, height] normalized
        
    Returns:
        IoU value between 0 and 1
    """
    # Convert to x1, y1, x2, y2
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
    
    # Union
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
    Compute precision, recall, and F1 at a given confidence threshold.
    
    Args:
        predictions: List of dicts with 'image_id', 'class_id', 'confidence', 'box'
        ground_truth: List of dicts with 'image_id', 'class_id', 'box'
        conf_threshold: Confidence threshold to apply
        iou_threshold: IoU threshold for matching (default 0.5)
        num_classes: Number of classes
        
    Returns:
        Dict with per-class and overall metrics
    """
    # Filter predictions by confidence
    filtered_preds = [p for p in predictions if p['confidence'] >= conf_threshold]
    
    # Group by image
    preds_by_image = defaultdict(list)
    gt_by_image = defaultdict(list)
    
    for p in filtered_preds:
        preds_by_image[p['image_id']].append(p)
    
    for g in ground_truth:
        gt_by_image[g['image_id']].append(g)
    
    # Per-class counts
    tp = defaultdict(int)  # True positives
    fp = defaultdict(int)  # False positives
    fn = defaultdict(int)  # False negatives
    
    # Match predictions to ground truth
    all_images = set(preds_by_image.keys()) | set(gt_by_image.keys())
    
    for img_id in all_images:
        img_preds = preds_by_image[img_id]
        img_gt = gt_by_image[img_id]
        
        # Sort predictions by confidence (highest first)
        img_preds = sorted(img_preds, key=lambda x: x['confidence'], reverse=True)
        
        # Track matched ground truths
        matched_gt = set()
        
        for pred in img_preds:
            pred_class = pred['class_id']
            pred_box = pred['box']
            
            best_iou = 0
            best_gt_idx = -1
            
            # Find best matching ground truth
            for gt_idx, gt in enumerate(img_gt):
                if gt_idx in matched_gt:
                    continue
                if gt['class_id'] != pred_class:
                    continue
                
                iou = calculate_iou(pred_box, gt['box'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            if best_iou >= iou_threshold:
                tp[pred_class] += 1
                matched_gt.add(best_gt_idx)
            else:
                fp[pred_class] += 1
        
        # Unmatched ground truths are false negatives
        for gt_idx, gt in enumerate(img_gt):
            if gt_idx not in matched_gt:
                fn[gt['class_id']] += 1
    
    # Compute metrics
    metrics = {'per_class': {}, 'threshold': conf_threshold}
    
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    for cls in range(num_classes):
        cls_tp = tp[cls]
        cls_fp = fp[cls]
        cls_fn = fn[cls]
        
        total_tp += cls_tp
        total_fp += cls_fp
        total_fn += cls_fn
        
        precision = cls_tp / (cls_tp + cls_fp) if (cls_tp + cls_fp) > 0 else 0
        recall = cls_tp / (cls_tp + cls_fn) if (cls_tp + cls_fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics['per_class'][cls] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': cls_tp,
            'fp': cls_fp,
            'fn': cls_fn,
        }
    
    # Overall metrics
    overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    overall_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    overall_f1 = 2 * overall_precision * overall_recall / (overall_precision + overall_recall) \
                 if (overall_precision + overall_recall) > 0 else 0
    
    metrics['overall'] = {
        'precision': overall_precision,
        'recall': overall_recall,
        'f1': overall_f1,
        'tp': total_tp,
        'fp': total_fp,
        'fn': total_fn,
    }
    
    return metrics


def evaluate_thresholds(
    model,
    val_data_path: str,
    thresholds: Optional[List[float]] = None,
    device: int = 0,
) -> List[Dict[str, Any]]:
    """
    Evaluate model at multiple confidence thresholds.
    
    This function runs inference once at low threshold, then evaluates
    metrics at each threshold level.
    
    Args:
        model: Loaded YOLO model
        val_data_path: Path to validation images
        thresholds: List of thresholds to evaluate (default: 0.1 to 0.9)
        device: GPU device
        
    Returns:
        List of metric dicts for each threshold
    """
    if thresholds is None:
        thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 
                      0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
    
    val_path = Path(val_data_path)
    images_dir = val_path / 'images' if (val_path / 'images').exists() else val_path
    labels_dir = val_path.parent / 'val' / 'labels' if 'images' in str(val_path) else val_path.parent / 'labels'
    
    print(f"Running inference on {images_dir}...")
    
    # Run inference at very low threshold to get all predictions
    results = model.predict(
        source=str(images_dir),
        conf=0.001,  # Very low to get all predictions
        device=device,
        verbose=False,
    )
    
    # Collect all predictions
    predictions = []
    ground_truth = []
    
    for result in results:
        image_id = Path(result.path).stem
        
        # Get predictions
        if result.boxes is not None:
            for box in result.boxes:
                predictions.append({
                    'image_id': image_id,
                    'class_id': int(box.cls.item()),
                    'confidence': float(box.conf.item()),
                    'box': box.xywhn[0].tolist(),  # Normalized xywh
                })
        
        # Get ground truth
        label_path = labels_dir / f"{image_id}.txt"
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        ground_truth.append({
                            'image_id': image_id,
                            'class_id': int(parts[0]),
                            'box': [float(p) for p in parts[1:5]],
                        })
    
    print(f"Collected {len(predictions)} predictions, {len(ground_truth)} ground truth boxes")
    
    # Evaluate at each threshold
    all_metrics = []
    
    for thresh in thresholds:
        metrics = compute_metrics_at_threshold(predictions, ground_truth, thresh)
        all_metrics.append(metrics)
    
    return all_metrics


def find_optimal_threshold(
    metrics_list: List[Dict[str, Any]],
    optimize_for: str = 'f1',
) -> Tuple[float, Dict[str, Any]]:
    """
    Find the optimal threshold from evaluated metrics.
    
    Args:
        metrics_list: Output from evaluate_thresholds()
        optimize_for: Metric to optimize ('f1', 'precision', 'recall')
        
    Returns:
        Tuple of (optimal_threshold, best_metrics)
    """
    best_value = 0
    best_metrics = None
    best_thresh = 0.25
    
    for metrics in metrics_list:
        value = metrics['overall'][optimize_for]
        if value > best_value:
            best_value = value
            best_metrics = metrics
            best_thresh = metrics['threshold']
    
    return best_thresh, best_metrics


def find_per_class_thresholds(
    metrics_list: List[Dict[str, Any]],
    optimize_for: str = 'f1',
    num_classes: int = 3,
) -> Dict[int, float]:
    """
    Find optimal threshold for each class separately.
    
    Different classes may benefit from different thresholds based on
    their characteristics (e.g., small objects may need lower threshold).
    
    Args:
        metrics_list: Output from evaluate_thresholds()
        optimize_for: Metric to optimize
        num_classes: Number of classes
        
    Returns:
        Dict mapping class_id to optimal threshold
    """
    best_thresholds = {}
    
    for cls in range(num_classes):
        best_value = 0
        best_thresh = 0.25
        
        for metrics in metrics_list:
            if cls in metrics['per_class']:
                value = metrics['per_class'][cls][optimize_for]
                if value > best_value:
                    best_value = value
                    best_thresh = metrics['threshold']
        
        best_thresholds[cls] = best_thresh
    
    return best_thresholds


def print_threshold_analysis(
    metrics_list: List[Dict[str, Any]],
    class_names: Dict[int, str] = None,
):
    """
    Print comprehensive threshold analysis report.
    
    Args:
        metrics_list: Output from evaluate_thresholds()
        class_names: Optional dict mapping class_id to name
    """
    if class_names is None:
        class_names = {0: 'Carpetweed', 1: 'Morning Glory', 2: 'Palmer Amaranth'}
    
    print("=" * 80)
    print("CONFIDENCE THRESHOLD ANALYSIS")
    print("=" * 80)
    
    # Print table header
    print(f"\n{'Threshold':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'TP':>8} {'FP':>8} {'FN':>8}")
    print("-" * 80)
    
    for metrics in metrics_list:
        m = metrics['overall']
        print(f"{metrics['threshold']:>10.2f} "
              f"{m['precision']:>10.4f} "
              f"{m['recall']:>10.4f} "
              f"{m['f1']:>10.4f} "
              f"{m['tp']:>8} "
              f"{m['fp']:>8} "
              f"{m['fn']:>8}")
    
    # Find optimal thresholds
    opt_f1_thresh, opt_f1_metrics = find_optimal_threshold(metrics_list, 'f1')
    opt_prec_thresh, _ = find_optimal_threshold(metrics_list, 'precision')
    opt_rec_thresh, _ = find_optimal_threshold(metrics_list, 'recall')
    
    print("\n" + "-" * 80)
    print("OPTIMAL THRESHOLDS")
    print("-" * 80)
    print(f"  Best F1 score:      {opt_f1_thresh:.2f} (F1 = {opt_f1_metrics['overall']['f1']:.4f})")
    print(f"  Best Precision:     {opt_prec_thresh:.2f}")
    print(f"  Best Recall:        {opt_rec_thresh:.2f}")
    
    # Per-class analysis
    per_class_thresholds = find_per_class_thresholds(metrics_list, 'f1')
    
    print("\n" + "-" * 80)
    print("PER-CLASS OPTIMAL THRESHOLDS (for F1)")
    print("-" * 80)
    
    for cls_id, thresh in per_class_thresholds.items():
        cls_name = class_names.get(cls_id, f'Class {cls_id}')
        print(f"  {cls_name:20s}: {thresh:.2f}")
    
    # Recommendations
    print("\n" + "=" * 80)
    print("RECOMMENDATIONS")
    print("=" * 80)
    
    print(f"\n1. For balanced precision/recall, use confidence threshold: {opt_f1_thresh:.2f}")
    
    if opt_prec_thresh != opt_f1_thresh:
        print(f"2. For higher precision (fewer false positives), try: {opt_prec_thresh:.2f}")
    
    if opt_rec_thresh != opt_f1_thresh:
        print(f"3. For higher recall (fewer missed detections), try: {opt_rec_thresh:.2f}")
    
    # Check if per-class thresholds differ significantly
    thresh_variance = max(per_class_thresholds.values()) - min(per_class_thresholds.values())
    if thresh_variance > 0.1:
        print("\n4. Classes have different optimal thresholds. Consider:")
        print("   - Post-processing with class-specific thresholds")
        print("   - This may indicate class-specific detection quality issues")
        print("   - Check 3LC Dashboard for per-class error analysis")
    
    print("\n" + "=" * 80)


def optimize_and_predict(
    model,
    val_data_path: str,
    test_data_path: str,
    output_csv: str = 'submission.csv',
    device: int = 0,
):
    """
    Full pipeline: optimize threshold on validation, apply to test predictions.
    
    Args:
        model: Loaded YOLO model
        val_data_path: Path to validation data
        test_data_path: Path to test images
        output_csv: Output submission file
        device: GPU device
        
    Returns:
        Optimal threshold used
    """
    print("Step 1: Evaluating thresholds on validation set...")
    metrics_list = evaluate_thresholds(model, val_data_path, device=device)
    
    print("\nStep 2: Finding optimal threshold...")
    opt_thresh, opt_metrics = find_optimal_threshold(metrics_list, 'f1')
    
    print(f"\nOptimal threshold: {opt_thresh:.2f}")
    print(f"Expected F1: {opt_metrics['overall']['f1']:.4f}")
    print(f"Expected Precision: {opt_metrics['overall']['precision']:.4f}")
    print(f"Expected Recall: {opt_metrics['overall']['recall']:.4f}")
    
    print(f"\nStep 3: Generating predictions with threshold {opt_thresh:.2f}...")
    
    # Run predictions on test set
    test_results = model.predict(
        source=test_data_path,
        conf=opt_thresh,
        device=device,
        verbose=False,
    )
    
    # Generate submission CSV
    import csv
    
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_id', 'prediction_string'])
        
        for result in test_results:
            image_id = Path(result.path).stem
            
            if result.boxes is not None and len(result.boxes) > 0:
                pred_parts = []
                for box in result.boxes:
                    cls = int(box.cls.item())
                    conf = float(box.conf.item())
                    xywhn = box.xywhn[0].tolist()
                    
                    pred_parts.extend([
                        str(cls),
                        f"{conf:.6f}",
                        f"{xywhn[0]:.6f}",
                        f"{xywhn[1]:.6f}",
                        f"{xywhn[2]:.6f}",
                        f"{xywhn[3]:.6f}",
                    ])
                
                pred_string = ' '.join(pred_parts)
            else:
                pred_string = 'no box'
            
            writer.writerow([image_id, pred_string])
    
    print(f"\nSubmission saved to: {output_csv}")
    print_threshold_analysis(metrics_list)
    
    return opt_thresh


if __name__ == '__main__':
    print("Confidence Threshold Optimization")
    print("=" * 70)
    print("\nUsage:")
    print("  from confidence_tuning import optimize_and_predict")
    print("  ")
    print("  # Load your trained model")
    print("  from ultralytics import YOLO")
    print("  model = YOLO('runs/detect/train/weights/best.pt')")
    print("  ")
    print("  # Optimize and generate predictions")
    print("  best_thresh = optimize_and_predict(")
    print("      model=model,")
    print("      val_data_path='val/images',")
    print("      test_data_path='test/images',")
    print("  )")