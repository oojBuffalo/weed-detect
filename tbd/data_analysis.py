"""
Data Analysis Utilities for Cotton Weed Detection
==================================================

Tools for analyzing your dataset to inform augmentation and training decisions.
Understanding your data's characteristics is essential for effective data-centric AI.

Key capabilities:
1. Class distribution analysis
2. Bounding box size statistics
3. Per-image object density analysis
4. Label file validation
5. Recommendations based on analysis

Usage:
    from data_analysis import analyze_dataset, get_recommendations
    
    stats = analyze_dataset('path/to/dataset')
    recommendations = get_recommendations(stats)
"""

import os
from pathlib import Path
from collections import defaultdict
from typing import Dict, Any, List, Tuple, Optional
import json
import math


# Class mapping for cotton weed detection
CLASS_NAMES = {
    0: 'Carpetweed',
    1: 'Morning Glory',
    2: 'Palmer Amaranth',
}


def parse_yolo_label(label_path: Path) -> List[Dict[str, Any]]:
    """
    Parse a YOLO format label file.
    
    Args:
        label_path: Path to .txt label file
        
    Returns:
        List of dicts with class_id, x_center, y_center, width, height
    """
    boxes = []
    
    if not label_path.exists() or label_path.stat().st_size == 0:
        return boxes
    
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                boxes.append({
                    'class_id': int(parts[0]),
                    'x_center': float(parts[1]),
                    'y_center': float(parts[2]),
                    'width': float(parts[3]),
                    'height': float(parts[4]),
                    'area': float(parts[3]) * float(parts[4]),  # Normalized area
                })
    
    return boxes


def analyze_dataset(
    dataset_path: str,
    splits: List[str] = ['train', 'val']
) -> Dict[str, Any]:
    """
    Comprehensive analysis of a YOLO-format dataset.
    
    Args:
        dataset_path: Root path containing train/val/test directories
        splits: Which splits to analyze
        
    Returns:
        Dictionary with detailed statistics
    """
    dataset_path = Path(dataset_path)
    
    stats = {
        'path': str(dataset_path),
        'splits': {},
        'overall': {
            'total_images': 0,
            'total_boxes': 0,
            'class_distribution': defaultdict(int),
            'box_sizes': [],
            'boxes_per_image': [],
            'empty_images': 0,
        },
    }
    
    for split in splits:
        images_dir = dataset_path / split / 'images'
        labels_dir = dataset_path / split / 'labels'
        
        if not images_dir.exists():
            print(f"Warning: {images_dir} not found, skipping {split}")
            continue
        
        split_stats = {
            'n_images': 0,
            'n_boxes': 0,
            'class_distribution': defaultdict(int),
            'box_sizes': [],  # List of (class_id, width, height, area)
            'boxes_per_image': [],
            'empty_images': 0,
            'images_by_class': defaultdict(set),  # class_id -> set of image names
        }
        
        # Get all image files
        image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
        split_stats['n_images'] = len(image_files)
        stats['overall']['total_images'] += len(image_files)
        
        for img_path in image_files:
            label_path = labels_dir / f"{img_path.stem}.txt"
            boxes = parse_yolo_label(label_path)
            
            split_stats['boxes_per_image'].append(len(boxes))
            stats['overall']['boxes_per_image'].append(len(boxes))
            
            if len(boxes) == 0:
                split_stats['empty_images'] += 1
                stats['overall']['empty_images'] += 1
            
            for box in boxes:
                cls = box['class_id']
                split_stats['n_boxes'] += 1
                stats['overall']['total_boxes'] += 1
                
                split_stats['class_distribution'][cls] += 1
                stats['overall']['class_distribution'][cls] += 1
                
                size_info = (cls, box['width'], box['height'], box['area'])
                split_stats['box_sizes'].append(size_info)
                stats['overall']['box_sizes'].append(size_info)
                
                split_stats['images_by_class'][cls].add(img_path.stem)
        
        # Convert defaultdicts to regular dicts for JSON serialization
        split_stats['class_distribution'] = dict(split_stats['class_distribution'])
        split_stats['images_by_class'] = {k: len(v) for k, v in split_stats['images_by_class'].items()}
        
        stats['splits'][split] = split_stats
    
    stats['overall']['class_distribution'] = dict(stats['overall']['class_distribution'])
    
    # Compute derived statistics
    stats['computed'] = compute_derived_stats(stats)
    
    return stats


def compute_derived_stats(stats: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute derived statistics from raw analysis.
    
    Returns insights about class imbalance, box sizes, etc.
    """
    derived = {}
    
    # Class balance analysis
    class_dist = stats['overall']['class_distribution']
    total_boxes = stats['overall']['total_boxes']
    
    if total_boxes > 0:
        class_percentages = {
            CLASS_NAMES.get(k, f'Class {k}'): v / total_boxes * 100
            for k, v in class_dist.items()
        }
        derived['class_percentages'] = class_percentages
        
        # Imbalance ratio (max/min)
        if class_dist:
            max_count = max(class_dist.values())
            min_count = min(class_dist.values())
            derived['imbalance_ratio'] = max_count / min_count if min_count > 0 else float('inf')
        
        # Identify minority class
        if class_dist:
            minority_cls = min(class_dist, key=class_dist.get)
            derived['minority_class'] = CLASS_NAMES.get(minority_cls, f'Class {minority_cls}')
            derived['minority_class_count'] = class_dist[minority_cls]
    
    # Box size analysis
    box_sizes = stats['overall']['box_sizes']
    
    if box_sizes:
        # Separate by class
        sizes_by_class = defaultdict(list)
        for cls, w, h, area in box_sizes:
            sizes_by_class[cls].append({'width': w, 'height': h, 'area': area})
        
        derived['box_stats_by_class'] = {}
        
        for cls, sizes in sizes_by_class.items():
            areas = [s['area'] for s in sizes]
            widths = [s['width'] for s in sizes]
            heights = [s['height'] for s in sizes]
            
            derived['box_stats_by_class'][CLASS_NAMES.get(cls, f'Class {cls}')] = {
                'count': len(sizes),
                'mean_area': sum(areas) / len(areas),
                'min_area': min(areas),
                'max_area': max(areas),
                'mean_width': sum(widths) / len(widths),
                'mean_height': sum(heights) / len(heights),
            }
        
        # Identify small objects
        all_areas = [s[3] for s in box_sizes]
        derived['overall_mean_area'] = sum(all_areas) / len(all_areas)
        derived['small_object_count'] = sum(1 for a in all_areas if a < 0.01)  # <1% of image
        derived['small_object_percentage'] = derived['small_object_count'] / len(all_areas) * 100
    
    # Objects per image analysis
    boxes_per_image = stats['overall']['boxes_per_image']
    
    if boxes_per_image:
        derived['mean_objects_per_image'] = sum(boxes_per_image) / len(boxes_per_image)
        derived['max_objects_per_image'] = max(boxes_per_image)
        derived['min_objects_per_image'] = min(boxes_per_image)
        derived['empty_image_percentage'] = stats['overall']['empty_images'] / len(boxes_per_image) * 100
    
    return derived


def get_recommendations(stats: Dict[str, Any]) -> List[str]:
    """
    Generate training recommendations based on dataset analysis.
    
    Args:
        stats: Output from analyze_dataset()
        
    Returns:
        List of recommendation strings
    """
    recommendations = []
    computed = stats.get('computed', {})
    
    # Class imbalance recommendations
    imbalance = computed.get('imbalance_ratio', 1.0)
    if imbalance > 3:
        minority = computed.get('minority_class', 'unknown')
        recommendations.append(
            f"HIGH CLASS IMBALANCE detected (ratio: {imbalance:.1f}x). "
            f"'{minority}' is underrepresented. Consider:\n"
            f"  - Use 'class_imbalance' augmentation preset\n"
            f"  - Enable copy_paste augmentation (0.2-0.3)\n"
            f"  - Add more training images of {minority}\n"
            f"  - Increase cls loss weight in training"
        )
    elif imbalance > 1.5:
        recommendations.append(
            f"Moderate class imbalance (ratio: {imbalance:.1f}x). "
            f"Consider enabling copy_paste augmentation (0.1-0.2)."
        )
    
    # Small object recommendations
    small_pct = computed.get('small_object_percentage', 0)
    if small_pct > 30:
        recommendations.append(
            f"MANY SMALL OBJECTS detected ({small_pct:.1f}% are <1% of image area). "
            f"Consider:\n"
            f"  - Use 'small_objects' augmentation preset\n"
            f"  - Enable high mosaic probability (1.0)\n"
            f"  - Increase scale augmentation range (0.7-0.9)\n"
            f"  - Train for more epochs\n"
            f"  - Disable or reduce mixup (blurs small objects)"
        )
    elif small_pct > 10:
        recommendations.append(
            f"Some small objects detected ({small_pct:.1f}%). "
            f"Consider using the 'small_objects' augmentation preset."
        )
    
    # Empty images
    empty_pct = computed.get('empty_image_percentage', 0)
    if empty_pct > 5:
        recommendations.append(
            f"Notable portion of images have no annotations ({empty_pct:.1f}%). "
            f"This could indicate:\n"
            f"  - Negative examples (images without weeds) - fine if intentional\n"
            f"  - Missing labels - check in 3LC Dashboard\n"
            f"  - Corrupt label files"
        )
    
    # Objects per image
    mean_objects = computed.get('mean_objects_per_image', 0)
    max_objects = computed.get('max_objects_per_image', 0)
    
    if mean_objects > 10:
        recommendations.append(
            f"High object density (mean: {mean_objects:.1f}, max: {max_objects}). "
            f"Consider:\n"
            f"  - Mosaic augmentation handles this well\n"
            f"  - May need lower confidence threshold during inference\n"
            f"  - Check for overlapping annotations in 3LC Dashboard"
        )
    
    # Size variance
    if computed.get('box_stats_by_class'):
        for cls_name, cls_stats in computed['box_stats_by_class'].items():
            if cls_stats['max_area'] / max(cls_stats['min_area'], 1e-6) > 50:
                recommendations.append(
                    f"HIGH SIZE VARIANCE in {cls_name} (50x+ range). "
                    f"Consider:\n"
                    f"  - High scale augmentation (0.7-0.9)\n"
                    f"  - Mosaic augmentation helps with multi-scale detection"
                )
    
    # Default if no issues found
    if not recommendations:
        recommendations.append(
            "Dataset looks well-balanced. Recommendations:\n"
            "  - Start with 'moderate' augmentation preset\n"
            "  - Use 'baseline' hyperparameter preset\n"
            "  - Train for 50-100 epochs\n"
            "  - Analyze errors in 3LC Dashboard after training"
        )
    
    return recommendations


def print_analysis_report(stats: Dict[str, Any]):
    """
    Print a formatted analysis report.
    
    Args:
        stats: Output from analyze_dataset()
    """
    print("=" * 70)
    print("DATASET ANALYSIS REPORT")
    print("=" * 70)
    
    print(f"\nDataset path: {stats['path']}")
    print(f"Total images: {stats['overall']['total_images']}")
    print(f"Total annotations: {stats['overall']['total_boxes']}")
    print(f"Empty images: {stats['overall']['empty_images']}")
    
    # Per-split stats
    print("\n" + "-" * 70)
    print("SPLIT STATISTICS")
    print("-" * 70)
    
    for split_name, split_stats in stats['splits'].items():
        print(f"\n{split_name.upper()}:")
        print(f"  Images: {split_stats['n_images']}")
        print(f"  Boxes:  {split_stats['n_boxes']}")
        print(f"  Empty:  {split_stats['empty_images']}")
        
        if split_stats['boxes_per_image']:
            mean_boxes = sum(split_stats['boxes_per_image']) / len(split_stats['boxes_per_image'])
            print(f"  Avg boxes/image: {mean_boxes:.2f}")
    
    # Class distribution
    print("\n" + "-" * 70)
    print("CLASS DISTRIBUTION")
    print("-" * 70)
    
    computed = stats.get('computed', {})
    class_pcts = computed.get('class_percentages', {})
    
    for cls_name, pct in sorted(class_pcts.items()):
        count = stats['overall']['class_distribution'].get(
            [k for k, v in CLASS_NAMES.items() if v == cls_name][0] if cls_name in CLASS_NAMES.values() else -1,
            0
        )
        print(f"  {cls_name:20s}: {count:5d} ({pct:5.1f}%)")
    
    if 'imbalance_ratio' in computed:
        print(f"\n  Imbalance ratio: {computed['imbalance_ratio']:.2f}x")
    
    # Box size analysis
    print("\n" + "-" * 70)
    print("BOUNDING BOX ANALYSIS")
    print("-" * 70)
    
    if 'box_stats_by_class' in computed:
        print(f"\n{'Class':<20} {'Count':>8} {'Mean Area':>12} {'Min Area':>12} {'Max Area':>12}")
        print("-" * 70)
        
        for cls_name, cls_stats in computed['box_stats_by_class'].items():
            print(f"{cls_name:<20} {cls_stats['count']:>8} "
                  f"{cls_stats['mean_area']:>12.4f} "
                  f"{cls_stats['min_area']:>12.4f} "
                  f"{cls_stats['max_area']:>12.4f}")
    
    if 'small_object_percentage' in computed:
        print(f"\nSmall objects (<1% image area): {computed['small_object_percentage']:.1f}%")
    
    # Recommendations
    print("\n" + "=" * 70)
    print("RECOMMENDATIONS")
    print("=" * 70)
    
    recommendations = get_recommendations(stats)
    for i, rec in enumerate(recommendations, 1):
        print(f"\n{i}. {rec}")
    
    print("\n" + "=" * 70)


def validate_labels(dataset_path: str, split: str = 'train') -> Dict[str, List[str]]:
    """
    Validate label files for common issues.
    
    Args:
        dataset_path: Root dataset path
        split: Which split to validate
        
    Returns:
        Dict with lists of problematic files by issue type
    """
    dataset_path = Path(dataset_path)
    labels_dir = dataset_path / split / 'labels'
    images_dir = dataset_path / split / 'images'
    
    issues = {
        'missing_labels': [],      # Images without label files
        'empty_labels': [],        # Label files with no content
        'invalid_class': [],       # Class ID outside 0-2
        'invalid_coords': [],      # Coordinates outside [0, 1]
        'malformed_lines': [],     # Lines with wrong number of values
    }
    
    # Check for missing label files
    image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
    
    for img_path in image_files:
        label_path = labels_dir / f"{img_path.stem}.txt"
        
        if not label_path.exists():
            issues['missing_labels'].append(str(img_path.name))
            continue
        
        if label_path.stat().st_size == 0:
            issues['empty_labels'].append(str(label_path.name))
            continue
        
        # Validate content
        with open(label_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                parts = line.strip().split()
                
                if len(parts) < 5:
                    issues['malformed_lines'].append(f"{label_path.name}:{line_num}")
                    continue
                
                try:
                    class_id = int(parts[0])
                    coords = [float(p) for p in parts[1:5]]
                except ValueError:
                    issues['malformed_lines'].append(f"{label_path.name}:{line_num}")
                    continue
                
                # Check class ID
                if class_id not in [0, 1, 2]:
                    issues['invalid_class'].append(f"{label_path.name}:{line_num} (class={class_id})")
                
                # Check coordinates
                if not all(0 <= c <= 1 for c in coords):
                    issues['invalid_coords'].append(f"{label_path.name}:{line_num}")
    
    return issues


def print_validation_report(issues: Dict[str, List[str]]):
    """Print label validation report."""
    print("=" * 70)
    print("LABEL VALIDATION REPORT")
    print("=" * 70)
    
    total_issues = sum(len(v) for v in issues.values())
    
    if total_issues == 0:
        print("\n✓ No issues found! Labels are valid.")
    else:
        print(f"\n⚠ Found {total_issues} issue(s):\n")
        
        for issue_type, files in issues.items():
            if files:
                print(f"\n{issue_type.upper()} ({len(files)}):")
                for f in files[:10]:  # Show first 10
                    print(f"  - {f}")
                if len(files) > 10:
                    print(f"  ... and {len(files) - 10} more")
    
    print("\n" + "=" * 70)


if __name__ == '__main__':
    # Demo with example path
    print("Data Analysis Utilities")
    print("=" * 70)
    print("\nUsage:")
    print("  from data_analysis import analyze_dataset, print_analysis_report")
    print("  stats = analyze_dataset('./cotton_weed_dataset')")
    print("  print_analysis_report(stats)")