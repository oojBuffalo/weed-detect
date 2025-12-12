"""
Pseudo-Ensembling for Cotton Weed Detection
============================================

This module implements pseudo-ensembling via weighted averaging of predictions
from multiple YOLOv8n models. This is PERMITTED by competition rules:

    "Permitted: Pseudo-ensembling multiple YOLOv8n models via weighted 
     averaging of predictions"

Key Concepts:
-------------
1. Train multiple YOLOv8n models with different seeds/augmentations/hyperparameters
2. Run inference with each model
3. Combine predictions using Weighted Box Fusion (WBF)
4. Generate a single submission from the combined predictions

Why This Works:
---------------
Each model makes slightly different errors due to:
- Random initialization
- Stochastic gradient descent
- Different augmentation sequences
- Training data ordering

By averaging predictions, we reduce variance and get more robust detections.
Empirically, ensembling multiple models of the same architecture can improve
mAP by 1-5%.

Usage:
------
    from pseudo_ensemble import (
        PseudoEnsemble,
        train_ensemble_models,
        generate_ensemble_predictions
    )
    
    # Train 3-5 models with different seeds
    models = train_ensemble_models(tables, n_models=5, epochs=50)
    
    # Generate combined predictions
    ensemble = PseudoEnsemble(models)
    ensemble.predict_and_save('test/images', 'submission_ensemble.csv')
"""

import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
from collections import defaultdict
from dataclasses import dataclass
import csv


@dataclass
class Detection:
    """Single detection with class, confidence, and normalized box coordinates."""
    class_id: int
    confidence: float
    x_center: float
    y_center: float
    width: float
    height: float
    model_idx: int = 0  # Which model produced this detection
    
    def to_corners(self) -> Tuple[float, float, float, float]:
        """Convert to (x1, y1, x2, y2) format."""
        x1 = self.x_center - self.width / 2
        y1 = self.y_center - self.height / 2
        x2 = self.x_center + self.width / 2
        y2 = self.y_center + self.height / 2
        return (x1, y1, x2, y2)
    
    @classmethod
    def from_corners(cls, class_id: int, confidence: float, 
                     x1: float, y1: float, x2: float, y2: float,
                     model_idx: int = 0) -> 'Detection':
        """Create from corner coordinates."""
        return cls(
            class_id=class_id,
            confidence=confidence,
            x_center=(x1 + x2) / 2,
            y_center=(y1 + y2) / 2,
            width=x2 - x1,
            height=y2 - y1,
            model_idx=model_idx
        )


def calculate_iou(det1: Detection, det2: Detection) -> float:
    """
    Calculate Intersection over Union between two detections.
    
    IoU measures how much two boxes overlap. It ranges from 0 (no overlap)
    to 1 (perfect overlap). We use this to determine if two detections
    from different models are "about the same object."
    """
    x1_1, y1_1, x2_1, y2_1 = det1.to_corners()
    x1_2, y1_2, x2_2, y2_2 = det2.to_corners()
    
    # Intersection coordinates
    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)
    
    # No intersection
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0
    
    intersection = (xi2 - xi1) * (yi2 - yi1)
    
    # Union
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def weighted_box_fusion(
    detections: List[Detection],
    iou_threshold: float = 0.55,
    skip_box_threshold: float = 0.0,
    conf_type: str = 'avg',
    n_models: int = 1,
) -> List[Detection]:
    """
    Weighted Box Fusion algorithm for combining detections from multiple models.
    
    This is the core algorithm for pseudo-ensembling. It works by:
    1. Clustering overlapping detections (same class, IoU > threshold)
    2. Computing weighted average of box coordinates within each cluster
    3. Computing combined confidence based on cluster agreement
    
    Args:
        detections: List of all detections from all models
        iou_threshold: IoU threshold for clustering (detections with IoU > this 
                       are considered "about the same object")
        skip_box_threshold: Minimum confidence to consider a detection
        conf_type: How to compute final confidence
                   'avg' - average of confidences in cluster
                   'max' - maximum confidence in cluster
                   'box_and_model_avg' - avg weighted by number of models agreeing
        n_models: Total number of models (for confidence boosting)
        
    Returns:
        List of fused detections
        
    Algorithm Details:
    ------------------
    The key insight is that if 4 out of 5 models detect "Morning Glory" at 
    roughly the same location, that's strong evidence it's real. WBF captures
    this by:
    
    1. Starting with the highest-confidence detection as a "cluster seed"
    2. Finding all detections with IoU > threshold and same class
    3. Computing weighted average: box_fused = sum(conf_i * box_i) / sum(conf_i)
    4. Boosting confidence if multiple models agree
    
    This is superior to NMS (Non-Maximum Suppression) which simply keeps
    the highest-confidence box and discards others. WBF actually uses
    information from all models to refine the box coordinates.
    """
    if not detections:
        return []
    
    # Filter by minimum confidence
    detections = [d for d in detections if d.confidence >= skip_box_threshold]
    
    if not detections:
        return []
    
    # Group by class
    by_class = defaultdict(list)
    for det in detections:
        by_class[det.class_id].append(det)
    
    fused_detections = []
    
    for class_id, class_dets in by_class.items():
        # Sort by confidence (highest first)
        class_dets = sorted(class_dets, key=lambda d: d.confidence, reverse=True)
        
        # Track which detections have been used
        used = [False] * len(class_dets)
        
        for i, det in enumerate(class_dets):
            if used[i]:
                continue
            
            # Start a new cluster with this detection
            cluster = [det]
            used[i] = True
            
            # Find all overlapping detections
            for j, other in enumerate(class_dets):
                if used[j]:
                    continue
                
                # Check IoU with cluster representative (first detection)
                # More sophisticated: check IoU with all cluster members
                if calculate_iou(det, other) >= iou_threshold:
                    cluster.append(other)
                    used[j] = True
            
            # Fuse the cluster
            if len(cluster) == 1:
                # Single detection, no fusion needed
                fused_detections.append(cluster[0])
            else:
                # Compute weighted average of box coordinates
                total_conf = sum(d.confidence for d in cluster)
                
                fused_x = sum(d.x_center * d.confidence for d in cluster) / total_conf
                fused_y = sum(d.y_center * d.confidence for d in cluster) / total_conf
                fused_w = sum(d.width * d.confidence for d in cluster) / total_conf
                fused_h = sum(d.height * d.confidence for d in cluster) / total_conf
                
                # Compute fused confidence
                if conf_type == 'max':
                    fused_conf = max(d.confidence for d in cluster)
                elif conf_type == 'avg':
                    fused_conf = total_conf / len(cluster)
                elif conf_type == 'box_and_model_avg':
                    # Boost confidence based on model agreement
                    # More models agreeing = higher confidence
                    unique_models = len(set(d.model_idx for d in cluster))
                    base_conf = total_conf / len(cluster)
                    # Scale by fraction of models that agreed
                    fused_conf = base_conf * (0.5 + 0.5 * unique_models / n_models)
                    fused_conf = min(fused_conf, 1.0)  # Cap at 1.0
                else:
                    fused_conf = total_conf / len(cluster)
                
                fused_detections.append(Detection(
                    class_id=class_id,
                    confidence=fused_conf,
                    x_center=fused_x,
                    y_center=fused_y,
                    width=fused_w,
                    height=fused_h,
                ))
    
    return fused_detections


class PseudoEnsemble:
    """
    Manages pseudo-ensembling of multiple YOLOv8n models.
    
    This class handles:
    1. Loading multiple trained models
    2. Running inference with each model
    3. Combining predictions using Weighted Box Fusion
    4. Generating submission CSV
    
    Example:
        # Load models
        ensemble = PseudoEnsemble([
            'runs/detect/seed_42/weights/best.pt',
            'runs/detect/seed_123/weights/best.pt',
            'runs/detect/seed_456/weights/best.pt',
        ])
        
        # Generate ensemble predictions
        ensemble.predict_and_save(
            'test/images',
            'submission_ensemble.csv',
            conf_threshold=0.1,  # Low threshold, let WBF filter
        )
    """
    
    def __init__(
        self,
        model_paths: List[str],
        model_weights: Optional[List[float]] = None,
        device: int = 0,
    ):
        """
        Initialize ensemble with multiple model paths.
        
        Args:
            model_paths: List of paths to model weight files
            model_weights: Optional weights for each model (default: equal weights)
            device: GPU device
        """
        from ultralytics import YOLO
        
        self.model_paths = model_paths
        self.n_models = len(model_paths)
        self.device = device
        
        # Model weights for weighted averaging (if desired)
        if model_weights is None:
            self.model_weights = [1.0] * self.n_models
        else:
            assert len(model_weights) == self.n_models
            self.model_weights = model_weights
        
        # Load models
        print(f"Loading {self.n_models} models for ensemble...")
        self.models = []
        for i, path in enumerate(model_paths):
            print(f"  [{i+1}/{self.n_models}] Loading {path}")
            self.models.append(YOLO(path))
        print("  All models loaded.")
    
    def predict_single_image(
        self,
        image_path: str,
        conf_threshold: float = 0.1,
    ) -> List[Detection]:
        """
        Get ensemble predictions for a single image.
        
        Runs inference with all models, then applies Weighted Box Fusion.
        """
        all_detections = []
        
        # Collect predictions from each model
        for model_idx, model in enumerate(self.models):
            results = model.predict(
                source=image_path,
                conf=conf_threshold,
                device=self.device,
                verbose=False,
            )
            
            # Extract detections
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        det = Detection(
                            class_id=int(box.cls.item()),
                            confidence=float(box.conf.item()) * self.model_weights[model_idx],
                            x_center=float(box.xywhn[0][0]),
                            y_center=float(box.xywhn[0][1]),
                            width=float(box.xywhn[0][2]),
                            height=float(box.xywhn[0][3]),
                            model_idx=model_idx,
                        )
                        all_detections.append(det)
        
        # Apply Weighted Box Fusion
        fused = weighted_box_fusion(
            all_detections,
            iou_threshold=0.55,
            conf_type='box_and_model_avg',
            n_models=self.n_models,
        )
        
        return fused
    
    def predict_directory(
        self,
        image_dir: str,
        conf_threshold: float = 0.1,
        final_conf_threshold: float = 0.0,
    ) -> Dict[str, List[Detection]]:
        """
        Get ensemble predictions for all images in a directory.
        
        Args:
            image_dir: Path to directory containing images
            conf_threshold: Minimum confidence for individual model predictions
            final_conf_threshold: Minimum confidence for fused predictions
            
        Returns:
            Dict mapping image_id to list of detections
        """
        image_dir = Path(image_dir)
        image_files = list(image_dir.glob('*.jpg')) + list(image_dir.glob('*.png'))
        
        print(f"\nGenerating ensemble predictions for {len(image_files)} images...")
        print(f"  Models in ensemble: {self.n_models}")
        print(f"  Individual model threshold: {conf_threshold}")
        print(f"  Final fusion threshold: {final_conf_threshold}")
        
        predictions = {}
        
        for i, img_path in enumerate(sorted(image_files)):
            if (i + 1) % 20 == 0:
                print(f"  Processed {i+1}/{len(image_files)} images...")
            
            image_id = img_path.stem
            dets = self.predict_single_image(str(img_path), conf_threshold)
            
            # Apply final threshold
            dets = [d for d in dets if d.confidence >= final_conf_threshold]
            predictions[image_id] = dets
        
        print(f"  Done! Generated predictions for {len(predictions)} images.")
        
        return predictions
    
    def predict_and_save(
        self,
        image_dir: str,
        output_csv: str,
        conf_threshold: float = 0.1,
        final_conf_threshold: float = 0.25,
    ) -> None:
        """
        Generate ensemble predictions and save to Kaggle submission format.
        
        Args:
            image_dir: Path to test images
            output_csv: Output CSV file path
            conf_threshold: Threshold for individual model predictions
            final_conf_threshold: Threshold for final fused predictions
        """
        predictions = self.predict_directory(
            image_dir, 
            conf_threshold, 
            final_conf_threshold
        )
        
        # Generate submission CSV
        print(f"\nWriting submission to {output_csv}...")
        
        with open(output_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['image_id', 'prediction_string'])
            
            for image_id in sorted(predictions.keys()):
                dets = predictions[image_id]
                
                if dets:
                    # Format: class conf x_center y_center width height
                    parts = []
                    for d in dets:
                        parts.extend([
                            str(d.class_id),
                            f"{d.confidence:.6f}",
                            f"{d.x_center:.6f}",
                            f"{d.y_center:.6f}",
                            f"{d.width:.6f}",
                            f"{d.height:.6f}",
                        ])
                    pred_string = ' '.join(parts)
                else:
                    pred_string = 'no box'
                
                writer.writerow([image_id, pred_string])
        
        # Statistics
        total_dets = sum(len(d) for d in predictions.values())
        images_with_dets = sum(1 for d in predictions.values() if d)
        
        print(f"\nSubmission Statistics:")
        print(f"  Total images: {len(predictions)}")
        print(f"  Images with detections: {images_with_dets}")
        print(f"  Total detections: {total_dets}")
        print(f"  Avg detections/image: {total_dets / len(predictions):.2f}")
        print(f"\nSubmission saved to: {output_csv}")


def train_ensemble_models(
    tables: Dict,
    n_models: int = 5,
    epochs: int = 50,
    project_name: str = 'cotton_weed_detection',
    base_augmentation: str = 'moderate',
    device: int = 0,
    seeds: Optional[List[int]] = None,
) -> List[str]:
    """
    Train multiple YOLOv8n models for pseudo-ensembling.
    
    Each model is trained with a different random seed, producing
    slightly different learned representations. When combined, these
    models reduce variance and improve robustness.
    
    Args:
        tables: Dict with 'train' and 'val' 3LC tables
        n_models: Number of models to train
        epochs: Training epochs per model
        project_name: 3LC project name
        base_augmentation: Augmentation preset to use
        device: GPU device
        seeds: Optional list of random seeds (default: [42, 123, 456, 789, 1337])
        
    Returns:
        List of paths to trained model weights
    """
    from tlc_ultralytics import YOLO, Settings
    
    if seeds is None:
        seeds = [42, 123, 456, 789, 1337, 2023, 3141, 9999][:n_models]
    
    assert len(seeds) >= n_models, f"Need at least {n_models} seeds"
    seeds = seeds[:n_models]
    
    # Import augmentation configs if available
    try:
        from augmentation_configs import get_augmentation_config
        aug_config = get_augmentation_config(base_augmentation)
    except ImportError:
        aug_config = {}
    
    model_paths = []
    
    print("=" * 70)
    print(f"TRAINING {n_models} MODELS FOR PSEUDO-ENSEMBLE")
    print("=" * 70)
    
    for i, seed in enumerate(seeds):
        run_name = f"ensemble_model_{i+1}_seed_{seed}"
        
        print(f"\n{'='*70}")
        print(f"Training Model {i+1}/{n_models} (seed={seed})")
        print(f"{'='*70}")
        
        # Set seed for reproducibility
        import torch
        import random
        import numpy as np
        
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        
        # Create settings
        settings = Settings(
            project_name=project_name,
            run_name=run_name,
            run_description=f"Ensemble model {i+1}, seed={seed}",
            image_embeddings_dim=2,
        )
        
        # Train
        model = YOLO("yolov8n.pt")
        
        train_args = {
            'tables': tables,
            'name': run_name,
            'epochs': epochs,
            'imgsz': 640,
            'device': device,
            'settings': settings,
            'val': True,
            'seed': seed,
            **aug_config
        }
        
        results = model.train(**train_args)
        
        # Record weights path
        weights_path = f"runs/detect/{run_name}/weights/best.pt"
        model_paths.append(weights_path)
        
        # Print metrics
        mAP50 = results.results_dict.get('metrics/mAP50(B)', 0.0)
        print(f"\nModel {i+1} mAP@0.5: {mAP50:.4f}")
        print(f"Weights saved: {weights_path}")
    
    print("\n" + "=" * 70)
    print("ENSEMBLE TRAINING COMPLETE")
    print("=" * 70)
    print(f"\nTrained {n_models} models:")
    for i, path in enumerate(model_paths):
        print(f"  {i+1}. {path}")
    
    print(f"\nNext step: Create ensemble and generate predictions")
    print("  ensemble = PseudoEnsemble(model_paths)")
    print("  ensemble.predict_and_save('test/images', 'submission_ensemble.csv')")
    
    return model_paths


def compare_single_vs_ensemble(
    single_model_path: str,
    ensemble_model_paths: List[str],
    val_images_dir: str,
    val_labels_dir: str,
    device: int = 0,
) -> Dict[str, Any]:
    """
    Compare single model performance vs ensemble on validation set.
    
    This helps quantify the benefit of pseudo-ensembling.
    
    Args:
        single_model_path: Path to single best model
        ensemble_model_paths: List of paths for ensemble
        val_images_dir: Path to validation images
        val_labels_dir: Path to validation labels
        device: GPU device
        
    Returns:
        Dict with comparison metrics
    """
    from ultralytics import YOLO
    
    print("=" * 70)
    print("COMPARING SINGLE MODEL vs ENSEMBLE")
    print("=" * 70)
    
    # Single model evaluation
    print("\n1. Evaluating single model...")
    single_model = YOLO(single_model_path)
    single_results = single_model.val(
        data=str(Path(val_images_dir).parent.parent / 'dataset.yaml'),
        device=device,
    )
    single_map50 = single_results.results_dict.get('metrics/mAP50(B)', 0.0)
    
    # Ensemble evaluation (generate predictions, then evaluate)
    print("\n2. Generating ensemble predictions...")
    ensemble = PseudoEnsemble(ensemble_model_paths, device=device)
    
    # Get predictions
    predictions = ensemble.predict_directory(val_images_dir, conf_threshold=0.1)
    
    # Load ground truth and compute metrics
    # (simplified - in practice you'd use COCO evaluation)
    print("\n3. Computing metrics...")
    
    # Count statistics
    ensemble_total_dets = sum(len(d) for d in predictions.values())
    
    comparison = {
        'single_model': {
            'path': single_model_path,
            'mAP50': single_map50,
        },
        'ensemble': {
            'n_models': len(ensemble_model_paths),
            'total_detections': ensemble_total_dets,
        },
    }
    
    print("\n" + "=" * 70)
    print("COMPARISON RESULTS")
    print("=" * 70)
    print(f"\nSingle Model:")
    print(f"  mAP@0.5: {single_map50:.4f}")
    print(f"\nEnsemble ({len(ensemble_model_paths)} models):")
    print(f"  Total detections: {ensemble_total_dets}")
    print(f"\n(For full mAP comparison, run ensemble predictions through")
    print(f" the competition evaluation metric)")
    
    return comparison


# =============================================================================
# STRATEGIES FOR ENSEMBLE DIVERSITY
# =============================================================================

def get_diverse_training_configs(n_models: int = 5) -> List[Dict[str, Any]]:
    """
    Generate diverse training configurations for ensemble models.
    
    Diversity is key to effective ensembling. If all models make the same
    errors, combining them provides no benefit. This function generates
    configurations that encourage different learning dynamics.
    
    Returns:
        List of config dicts for each model
    """
    configs = []
    
    # Model 1: Baseline with seed 42
    configs.append({
        'seed': 42,
        'optimizer': 'AdamW',
        'lr0': 0.01,
        'augmentation': 'moderate',
        'description': 'Baseline AdamW',
    })
    
    # Model 2: SGD (different optimizer dynamics)
    configs.append({
        'seed': 123,
        'optimizer': 'SGD',
        'lr0': 0.01,
        'momentum': 0.95,
        'augmentation': 'moderate',
        'description': 'SGD optimizer',
    })
    
    # Model 3: Higher learning rate
    configs.append({
        'seed': 456,
        'optimizer': 'AdamW',
        'lr0': 0.02,
        'augmentation': 'moderate',
        'description': 'Higher LR',
    })
    
    # Model 4: Aggressive augmentation
    configs.append({
        'seed': 789,
        'optimizer': 'AdamW',
        'lr0': 0.01,
        'augmentation': 'aggressive',
        'description': 'Aggressive augmentation',
    })
    
    # Model 5: Focus on small objects
    configs.append({
        'seed': 1337,
        'optimizer': 'AdamW',
        'lr0': 0.01,
        'augmentation': 'small_objects',
        'description': 'Small object focus',
    })
    
    # Model 6: Higher regularization
    configs.append({
        'seed': 2023,
        'optimizer': 'AdamW',
        'lr0': 0.01,
        'weight_decay': 0.01,
        'dropout': 0.1,
        'augmentation': 'moderate',
        'description': 'Higher regularization',
    })
    
    # Model 7: Classification focus
    configs.append({
        'seed': 3141,
        'optimizer': 'AdamW',
        'lr0': 0.01,
        'cls': 1.0,  # Higher classification loss weight
        'box': 5.0,
        'augmentation': 'moderate',
        'description': 'Classification focus',
    })
    
    return configs[:n_models]


if __name__ == '__main__':
    print("Pseudo-Ensembling Module")
    print("=" * 70)
    print("""
This module enables pseudo-ensembling of multiple YOLOv8n models,
which is PERMITTED by competition rules.

Workflow:
1. Train multiple models with different seeds/configurations
2. Combine predictions using Weighted Box Fusion
3. Generate submission from fused predictions

Quick Start:
    # Train 5 diverse models
    from pseudo_ensemble import train_ensemble_models
    model_paths = train_ensemble_models(tables, n_models=5, epochs=50)
    
    # Create ensemble and predict
    from pseudo_ensemble import PseudoEnsemble
    ensemble = PseudoEnsemble(model_paths)
    ensemble.predict_and_save('test/images', 'submission_ensemble.csv')

Expected Improvement: 1-5% mAP over single model
    """)