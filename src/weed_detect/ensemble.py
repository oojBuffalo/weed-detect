"""
ensemble.py - Pseudo-Ensemble for Cotton Weed Detection

Implements Weighted Box Fusion (WBF) for combining predictions from multiple
YOLOv8n models. This is PERMITTED by competition rules as it's weighted
averaging of predictions, not a traditional model ensemble.

Key insight: Each model makes slightly different errors due to random 
initialization and training dynamics. By averaging predictions, we reduce
variance and improve robustness.

Usage:
    from weed_detect.ensemble import PseudoEnsemble, train_ensemble_models
    
    # Train multiple models
    model_paths = train_ensemble_models(tables, n_models=3, epochs=50)
    
    # Create ensemble and generate predictions
    ensemble = PseudoEnsemble(model_paths)
    ensemble.predict_and_save('test/images', 'submission_ensemble.csv')
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from collections import defaultdict
import csv

from .config import Config, default_config, AugmentationConfig


@dataclass
class Detection:
    """Single detection with class, confidence, and normalized box coordinates."""
    class_id: int
    confidence: float
    x_center: float
    y_center: float
    width: float
    height: float
    model_idx: int = 0
    
    def to_corners(self) -> Tuple[float, float, float, float]:
        """Convert to (x1, y1, x2, y2) format."""
        x1 = self.x_center - self.width / 2
        y1 = self.y_center - self.height / 2
        x2 = self.x_center + self.width / 2
        y2 = self.y_center + self.height / 2
        return (x1, y1, x2, y2)


def calculate_iou_detections(det1: Detection, det2: Detection) -> float:
    """Calculate IoU between two Detection objects."""
    x1_1, y1_1, x2_1, y2_1 = det1.to_corners()
    x1_2, y1_2, x2_2, y2_2 = det2.to_corners()
    
    xi1, yi1 = max(x1_1, x1_2), max(y1_1, y1_2)
    xi2, yi2 = min(x2_1, x2_2), min(y2_1, y2_2)
    
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0
    
    intersection = (xi2 - xi1) * (yi2 - yi1)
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
    Weighted Box Fusion algorithm for combining multi-model predictions.
    
    Clusters overlapping detections and computes weighted average of box 
    coordinates, with confidence boosted by model agreement.
    
    Args:
        detections: All detections from all models
        iou_threshold: IoU threshold for clustering
        skip_box_threshold: Minimum confidence to consider
        conf_type: 'avg', 'max', or 'box_and_model_avg'
        n_models: Total number of models (for confidence boosting)
        
    Returns:
        List of fused detections
    """
    if not detections:
        return []
    
    detections = [d for d in detections if d.confidence >= skip_box_threshold]
    if not detections:
        return []
    
    by_class = defaultdict(list)
    for det in detections:
        by_class[det.class_id].append(det)
    
    fused_detections = []
    
    for class_id, class_dets in by_class.items():
        class_dets = sorted(class_dets, key=lambda d: d.confidence, reverse=True)
        used = [False] * len(class_dets)
        
        for i, det in enumerate(class_dets):
            if used[i]:
                continue
            
            cluster = [det]
            used[i] = True
            
            for j, other in enumerate(class_dets):
                if used[j]:
                    continue
                if calculate_iou_detections(det, other) >= iou_threshold:
                    cluster.append(other)
                    used[j] = True
            
            if len(cluster) == 1:
                fused_detections.append(cluster[0])
            else:
                total_conf = sum(d.confidence for d in cluster)
                fused_x = sum(d.x_center * d.confidence for d in cluster) / total_conf
                fused_y = sum(d.y_center * d.confidence for d in cluster) / total_conf
                fused_w = sum(d.width * d.confidence for d in cluster) / total_conf
                fused_h = sum(d.height * d.confidence for d in cluster) / total_conf
                
                if conf_type == 'max':
                    fused_conf = max(d.confidence for d in cluster)
                elif conf_type == 'box_and_model_avg':
                    unique_models = len(set(d.model_idx for d in cluster))
                    base_conf = total_conf / len(cluster)
                    fused_conf = min(base_conf * (0.5 + 0.5 * unique_models / n_models), 1.0)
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
    
    Handles model loading, inference, WBF fusion, and submission generation.
    
    Example:
        ensemble = PseudoEnsemble([
            'runs/detect/seed_42/weights/best.pt',
            'runs/detect/seed_123/weights/best.pt',
        ])
        ensemble.predict_and_save('test/images', 'submission.csv')
    """
    
    def __init__(
        self,
        model_paths: List[str],
        model_weights: Optional[List[float]] = None,
        device: int = 0,
    ):
        from ultralytics import YOLO
        
        self.model_paths = model_paths
        self.n_models = len(model_paths)
        self.device = device
        self.model_weights = model_weights or [1.0] * self.n_models
        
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
        """Get ensemble predictions for a single image."""
        all_detections = []
        
        for model_idx, model in enumerate(self.models):
            results = model.predict(
                source=image_path,
                conf=conf_threshold,
                device=self.device,
                verbose=False,
            )
            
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
        
        return weighted_box_fusion(
            all_detections,
            iou_threshold=0.55,
            conf_type='box_and_model_avg',
            n_models=self.n_models,
        )
    
    def predict_directory(
        self,
        image_dir: str,
        conf_threshold: float = 0.1,
        final_conf_threshold: float = 0.0,
    ) -> Dict[str, List[Detection]]:
        """Get ensemble predictions for all images in a directory."""
        image_dir = Path(image_dir)
        image_files = list(image_dir.glob('*.jpg')) + list(image_dir.glob('*.png'))
        
        print(f"\nGenerating ensemble predictions for {len(image_files)} images...")
        predictions = {}
        
        for i, img_path in enumerate(sorted(image_files)):
            if (i + 1) % 20 == 0:
                print(f"  Processed {i+1}/{len(image_files)} images...")
            
            dets = self.predict_single_image(str(img_path), conf_threshold)
            dets = [d for d in dets if d.confidence >= final_conf_threshold]
            predictions[img_path.stem] = dets
        
        print(f"  Done! {len(predictions)} images processed.")
        return predictions
    
    def predict_and_save(
        self,
        image_dir: str,
        output_csv: str,
        conf_threshold: float = 0.1,
        final_conf_threshold: float = 0.25,
    ) -> Path:
        """Generate ensemble predictions and save to Kaggle submission format."""
        predictions = self.predict_directory(image_dir, conf_threshold, final_conf_threshold)
        
        print(f"\nWriting submission to {output_csv}...")
        with open(output_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['image_id', 'prediction_string'])
            
            for image_id in sorted(predictions.keys()):
                dets = predictions[image_id]
                if dets:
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
        
        total_dets = sum(len(d) for d in predictions.values())
        images_with_dets = sum(1 for d in predictions.values() if d)
        print(f"\n  Total images: {len(predictions)}")
        print(f"  Images with detections: {images_with_dets}")
        print(f"  Total detections: {total_dets}")
        print(f"  Submission saved to: {output_csv}")
        
        return Path(output_csv)


def train_ensemble_models(
    tables: Dict,
    n_models: int = 3,
    epochs: int = 50,
    project_name: str = 'kaggle_cotton_weed_detection',
    base_augmentation: str = 'moderate',
    device: int = 0,
    seeds: Optional[List[int]] = None,
    cfg: Config = default_config,
) -> List[str]:
    """
    Train multiple YOLOv8n models for pseudo-ensembling.
    
    Each model trains with a different random seed, producing diverse
    predictions that improve robustness when combined.
    
    Args:
        tables: Dict with 'train' and 'val' 3LC tables
        n_models: Number of models to train (3-5 recommended)
        epochs: Training epochs per model
        project_name: 3LC project name
        base_augmentation: Augmentation preset name
        device: GPU device
        seeds: Optional list of random seeds
        cfg: Config object
        
    Returns:
        List of paths to trained model weights
    """
    import torch
    import random
    import numpy as np
    from tlc_ultralytics import YOLO, Settings
    
    if seeds is None:
        seeds = [42, 123, 456, 789, 1337][:n_models]
    seeds = seeds[:n_models]
    
    aug_config = getattr(AugmentationConfig, base_augmentation, AugmentationConfig.moderate)()
    aug_args = aug_config.to_train_args()
    
    model_paths = []
    
    print("=" * 70)
    print(f"TRAINING {n_models} MODELS FOR PSEUDO-ENSEMBLE")
    print("=" * 70)
    
    for i, seed in enumerate(seeds):
        run_name = f"ensemble_model_{i+1}_seed_{seed}"
        
        print(f"\n{'='*70}")
        print(f"Training Model {i+1}/{n_models} (seed={seed})")
        print(f"{'='*70}")
        
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        
        settings = Settings(
            project_name=project_name,
            run_name=run_name,
            run_description=f"Ensemble model {i+1}, seed={seed}",
            image_embeddings_dim=2,
        )
        
        model = YOLO("yolov8n.pt")
        results = model.train(
            tables=tables,
            name=run_name,
            epochs=epochs,
            imgsz=640,
            device=device,
            settings=settings,
            val=True,
            seed=seed,
            **aug_args
        )
        
        weights_path = str(cfg.paths.abs_runs_dir / run_name / "weights" / "best.pt")
        model_paths.append(weights_path)
        
        mAP50 = results.results_dict.get('metrics/mAP50(B)', 0.0)
        print(f"\nModel {i+1} mAP@0.5: {mAP50:.4f}")
        print(f"Weights: {weights_path}")
    
    print("\n" + "=" * 70)
    print("ENSEMBLE TRAINING COMPLETE")
    print("=" * 70)
    print(f"\nTrained {n_models} models:")
    for i, path in enumerate(model_paths):
        print(f"  {i+1}. {path}")
    
    return model_paths


def get_diverse_training_configs(n_models: int = 5) -> List[Dict[str, Any]]:
    """
    Generate diverse training configurations for ensemble models.
    
    Diversity is key to effective ensembling - models making different 
    errors provide more benefit when combined.
    """
    configs = [
        {'seed': 42, 'optimizer': 'AdamW', 'lr0': 0.01, 'aug': 'moderate', 'desc': 'Baseline'},
        {'seed': 123, 'optimizer': 'SGD', 'lr0': 0.01, 'momentum': 0.95, 'aug': 'moderate', 'desc': 'SGD'},
        {'seed': 456, 'optimizer': 'AdamW', 'lr0': 0.02, 'aug': 'moderate', 'desc': 'Higher LR'},
        {'seed': 789, 'optimizer': 'AdamW', 'lr0': 0.01, 'aug': 'aggressive', 'desc': 'Aggressive aug'},
        {'seed': 1337, 'optimizer': 'AdamW', 'lr0': 0.01, 'aug': 'small_objects', 'desc': 'Small objects'},
    ]
    return configs[:n_models]