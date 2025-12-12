"""
data.py - Dataset Handling and 3LC Table Management

Handles:
- Dataset validation and statistics
- 3LC Table registration and loading
- Data quality checks
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, List, Any
from collections import defaultdict

import tlc

from .config import Config, default_config


def validate_dataset(cfg: Config = default_config) -> Dict[str, int]:
    """
    Validate dataset structure and count files.
    
    Returns:
        Dict with counts for train_images, train_labels, val_images, val_labels, test_images
        
    Raises:
        FileNotFoundError: If dataset.yaml is missing
    """
    paths = cfg.paths
    
    dataset_yaml = paths.abs_dataset_yaml
    if not dataset_yaml.exists():
        raise FileNotFoundError(
            f"Dataset config not found: {dataset_yaml}\n"
            f"Expected at: {paths.abs_data_dir / paths.dataset_yaml}"
        )
    
    counts = {}
    counts["train_images"] = len(list(paths.abs_train_images.glob("*.jpg")))
    counts["train_labels"] = len(list(paths.abs_train_labels.glob("*.txt")))
    counts["val_images"] = len(list(paths.abs_val_images.glob("*.jpg")))
    counts["val_labels"] = len(list(paths.abs_val_labels.glob("*.txt")))
    counts["test_images"] = len(list(paths.abs_test_images.glob("*.jpg")))
    
    return counts


def get_class_distribution(labels_dir: Path, num_classes: int = 3) -> Dict[int, int]:
    """
    Count bounding boxes per class in a label directory.
    
    Args:
        labels_dir: Path to YOLO label .txt files
        num_classes: Number of expected classes
        
    Returns:
        Dict mapping class_id -> count
    """
    class_counts = defaultdict(int)
    
    for label_file in labels_dir.glob("*.txt"):
        if label_file.stat().st_size > 0:
            with open(label_file, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        class_counts[class_id] += 1
    
    return dict(class_counts)


def print_dataset_stats(cfg: Config = default_config) -> Dict[str, any]:
    """
    Print and return comprehensive dataset statistics.
    
    Returns:
        Dict with statistics for further use
    """
    print("=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    
    counts = validate_dataset(cfg)
    print(f"\nFile Counts:")
    print(f"  Training:   {counts['train_images']} images, {counts['train_labels']} labels")
    print(f"  Validation: {counts['val_images']} images, {counts['val_labels']} labels")
    print(f"  Test:       {counts['test_images']} images")
    
    # Class distribution
    train_dist = get_class_distribution(cfg.paths.abs_train_labels, cfg.num_classes)
    total_boxes = sum(train_dist.values())
    
    print(f"\nTraining Class Distribution:")
    for class_id in range(cfg.num_classes):
        count = train_dist.get(class_id, 0)
        name = cfg.class_names[class_id] if class_id < len(cfg.class_names) else f"Class {class_id}"
        pct = (count / total_boxes * 100) if total_boxes > 0 else 0
        print(f"  {name:20s}: {count:4d} ({pct:5.1f}%)")
    print(f"  {'Total':20s}: {total_boxes:4d}")
    
    # Check for imbalance
    if train_dist:
        max_count = max(train_dist.values())
        min_count = min(train_dist.values()) if min(train_dist.values()) > 0 else 1
        imbalance_ratio = max_count / min_count
        if imbalance_ratio > 2:
            print(f"\n  âš ï¸  Class imbalance detected (ratio: {imbalance_ratio:.1f}x)")
            print(f"      Consider using AugmentationConfig.aggressive() with copy_paste")
    
    return {
        "counts": counts,
        "train_distribution": train_dist,
        "total_boxes": total_boxes,
    }


def register_tables(cfg: Config = default_config, force: bool = False) -> Tuple[tlc.Table, tlc.Table]:
    """
    Register dataset with 3LC, creating Tables for tracking.
    
    Args:
        cfg: Configuration object
        force: If True, recreate tables even if they exist
        
    Returns:
        Tuple of (train_table, val_table)
    """
    tlc_cfg = cfg.tlc
    
    print("=" * 60)
    print("3LC TABLE REGISTRATION")
    print("=" * 60)
    
    train_table_name = f"{tlc_cfg.dataset_name}-train"
    val_table_name = f"{tlc_cfg.dataset_name}-val"
    
    if not force:
        try:
            train_table = tlc.Table.from_names(
                project_name=tlc_cfg.project_name,
                dataset_name=tlc_cfg.dataset_name,
                table_name=train_table_name,
            )
            val_table = tlc.Table.from_names(
                project_name=tlc_cfg.project_name,
                dataset_name=tlc_cfg.dataset_name,
                table_name=val_table_name,
            )
            
            print(f"\nâœ“ Existing tables found:")
            print(f"  Training:   {len(train_table)} samples")
            print(f"  Validation: {len(val_table)} samples")
            print("\n  (Use force=True to recreate)")
            
            return train_table, val_table
            
        except Exception:
            print("\n  No existing tables found, creating new ones...")
    
    dataset_yaml_path = str(cfg.paths.abs_dataset_yaml)
    
    print(f"\n  Creating training table from {dataset_yaml_path}...")
    train_table = tlc.Table.from_yolo(
        dataset_yaml_file=dataset_yaml_path,
        split="train",
        task="detect",
        dataset_name=tlc_cfg.dataset_name,
        project_name=tlc_cfg.project_name,
        table_name=train_table_name,
    )
    
    print(f"  Creating validation table...")
    val_table = tlc.Table.from_yolo(
        dataset_yaml_file=dataset_yaml_path,
        split="val",
        task="detect",
        dataset_name=tlc_cfg.dataset_name,
        project_name=tlc_cfg.project_name,
        table_name=val_table_name,
    )
    
    print(f"\nâœ“ Tables created successfully!")
    print(f"  Training:   {len(train_table)} samples | URL: {train_table.url}")
    print(f"  Validation: {len(val_table)} samples | URL: {val_table.url}")
    
    return train_table, val_table


def load_tables(cfg: Config = default_config) -> Dict[str, tlc.Table]:
    """
    Load 3LC tables for training.
    
    Uses URLs from config if provided, otherwise loads by name (latest version).
    
    Returns:
        Dict with 'train' and 'val' table objects
    """
    tlc_cfg = cfg.tlc
    
    print("=" * 60)
    print("LOADING 3LC TABLES")
    print("=" * 60)
    
    # Training table
    if tlc_cfg.train_table_url:
        print(f"\n  Loading train table from URL...")
        train_table = tlc.Table.from_url(tlc_cfg.train_table_url)
    else:
        print(f"\n  Loading train table by name (latest version)...")
        train_table = tlc.Table.from_names(
            project_name=tlc_cfg.project_name,
            dataset_name=tlc_cfg.dataset_name,
            table_name=f"{tlc_cfg.dataset_name}-train",
        ).latest()
    print(f"    âœ“ Loaded: {len(train_table)} samples")
    
    # Validation table
    if tlc_cfg.val_table_url:
        print(f"\n  Loading val table from URL...")
        val_table = tlc.Table.from_url(tlc_cfg.val_table_url)
    else:
        print(f"\n  Loading val table by name (latest version)...")
        val_table = tlc.Table.from_names(
            project_name=tlc_cfg.project_name,
            dataset_name=tlc_cfg.dataset_name,
            table_name=f"{tlc_cfg.dataset_name}-val",
        ).latest()
    print(f"    âœ“ Loaded: {len(val_table)} samples")
    
    return {"train": train_table, "val": val_table}


# =============================================================================
# 3LC TABLE MANAGEMENT & SYNC
# =============================================================================

def list_table_versions(cfg: Config = default_config) -> Dict[str, Any]:
    """
    List all available tables and versions in the 3LC project.
    
    Returns:
        Dict with project info and list of all tables found
    """
    tlc_cfg = cfg.tlc
    result = {
        "project_name": tlc_cfg.project_name,
        "dataset_name": tlc_cfg.dataset_name,
        "expected_tables": {
            "train": f"{tlc_cfg.dataset_name}-train",
            "val": f"{tlc_cfg.dataset_name}-val",
        },
        "tables": [],
        "errors": [],
    }
    
    # Try to find tables using the expected naming convention
    for split, table_name in [("train", f"{tlc_cfg.dataset_name}-train"), 
                               ("val", f"{tlc_cfg.dataset_name}-val")]:
        try:
            table = tlc.Table.from_names(
                project_name=tlc_cfg.project_name,
                dataset_name=tlc_cfg.dataset_name,
                table_name=table_name,
            )
            
            # Get the latest version
            latest = table.latest()
            
            result["tables"].append({
                "name": table_name,
                "split": split,
                "rows": len(latest),
                "url": latest.url,
                "is_latest": True,
            })
                    
        except Exception as e:
            result["errors"].append({
                "table_name": table_name,
                "error": str(e),
            })
    
    # Also try to discover tables from the local 3LC directory
    try:
        tlc_base = Path.home() / ".local" / "share" / "3LC" / "projects"
        project_dir = tlc_base / tlc_cfg.project_name / "datasets"
        
        if project_dir.exists():
            # List all datasets in the project
            for dataset_dir in project_dir.iterdir():
                if dataset_dir.is_dir():
                    tables_dir = dataset_dir / "tables"
                    if tables_dir.exists():
                        for table_dir in tables_dir.iterdir():
                            if table_dir.is_dir():
                                table_name = table_dir.name
                                # Check if we already found this table
                                if not any(t["name"] == table_name for t in result["tables"]):
                                    # Try to load this table
                                    try:
                                        table = tlc.Table.from_names(
                                            project_name=tlc_cfg.project_name,
                                            dataset_name=dataset_dir.name,
                                            table_name=table_name,
                                        )
                                        latest = table.latest()
                                        
                                        # Determine split from name
                                        split = "train" if "train" in table_name.lower() else (
                                            "val" if "val" in table_name.lower() else "other"
                                        )
                                        
                                        result["tables"].append({
                                            "name": table_name,
                                            "dataset": dataset_dir.name,
                                            "split": split,
                                            "rows": len(latest),
                                            "url": latest.url,
                                            "is_latest": True,
                                        })
                                    except Exception:
                                        # Skip tables that can't be loaded
                                        pass
    except Exception as e:
        result["errors"].append({"discovery": str(e)})
    
    return result


def _load_table_by_name(tlc_cfg, split: str) -> tlc.Table:
    """
    Try to load a table by name, attempting multiple naming conventions.
    
    Args:
        tlc_cfg: TLC config object
        split: Either 'train' or 'val'
        
    Returns:
        Loaded table (latest version)
        
    Raises:
        Exception: If no table can be found
    """
    # Try different naming conventions
    table_names = [
        f"{tlc_cfg.dataset_name}-{split}",      # cotton_weed_det3-train
        f"{tlc_cfg.dataset_name}-{split}1",     # cotton_weed_det3-train1
        f"{tlc_cfg.dataset_name}_{split}",      # cotton_weed_det3_train
    ]
    
    last_error = None
    for table_name in table_names:
        try:
            table = tlc.Table.from_names(
                project_name=tlc_cfg.project_name,
                dataset_name=tlc_cfg.dataset_name,
                table_name=table_name,
            )
            return table.latest()
        except Exception as e:
            last_error = e
            continue
    
    raise last_error or Exception(f"No {split} table found")


def get_table_stats(cfg: Config = default_config, 
                    train_url: Optional[str] = None,
                    val_url: Optional[str] = None) -> Dict[str, Any]:
    """
    Get statistics from 3LC tables (similar to print_dataset_stats but from tables).
    
    Args:
        cfg: Configuration object
        train_url: Optional specific train table URL (uses latest by name if None)
        val_url: Optional specific val table URL (uses latest by name if None)
        
    Returns:
        Dict with table statistics including sample counts and class distribution
    """
    tlc_cfg = cfg.tlc
    stats = {
        "train": {"samples": 0, "class_distribution": defaultdict(int), "total_boxes": 0},
        "val": {"samples": 0, "class_distribution": defaultdict(int), "total_boxes": 0},
    }
    
    # Load tables
    for split, url in [("train", train_url), ("val", val_url)]:
        try:
            if url:
                table = tlc.Table.from_url(url)
            else:
                table = _load_table_by_name(tlc_cfg, split)
            
            stats[split]["samples"] = len(table)
            stats[split]["url"] = table.url
            
            # Count bounding boxes by class from table rows
            for row in table:
                # 3LC YOLO tables store bboxes in a 'bbs' or 'boxes' column
                bboxes = row.get("bbs", row.get("boxes", row.get("yolo_bbs", [])))
                if bboxes:
                    # bboxes can be a dict with class info or list of boxes
                    if isinstance(bboxes, dict):
                        bb_list = bboxes.get("bb_list", [])
                        for bb in bb_list:
                            class_id = bb.get("label", 0)
                            stats[split]["class_distribution"][class_id] += 1
                            stats[split]["total_boxes"] += 1
                    elif isinstance(bboxes, list):
                        for bb in bboxes:
                            if isinstance(bb, dict):
                                class_id = bb.get("label", bb.get("class_id", 0))
                            else:
                                class_id = 0
                            stats[split]["class_distribution"][class_id] += 1
                            stats[split]["total_boxes"] += 1
                            
        except Exception as e:
            stats[split]["error"] = str(e)
    
    # Convert defaultdicts to regular dicts
    for split in ["train", "val"]:
        stats[split]["class_distribution"] = dict(stats[split]["class_distribution"])
    
    return stats


def print_table_stats(cfg: Config = default_config,
                      train_url: Optional[str] = None,
                      val_url: Optional[str] = None) -> Dict[str, Any]:
    """
    Print statistics from 3LC tables.
    
    Returns:
        The stats dict for further use
    """
    print("=" * 60)
    print("3LC TABLE STATISTICS")
    print("=" * 60)
    
    stats = get_table_stats(cfg, train_url, val_url)
    
    for split in ["train", "val"]:
        split_stats = stats[split]
        print(f"\n{split.upper()} Table:")
        
        if "error" in split_stats:
            print(f"  Error: {split_stats['error']}")
            continue
            
        print(f"  URL: {split_stats.get('url', 'N/A')}")
        print(f"  Samples: {split_stats['samples']}")
        print(f"  Total boxes: {split_stats['total_boxes']}")
        
        if split_stats["class_distribution"]:
            print(f"\n  Class Distribution:")
            total = split_stats["total_boxes"]
            for class_id in sorted(split_stats["class_distribution"].keys()):
                count = split_stats["class_distribution"][class_id]
                name = cfg.class_names[class_id] if class_id < len(cfg.class_names) else f"Class {class_id}"
                pct = (count / total * 100) if total > 0 else 0
                print(f"    {name:20s}: {count:4d} ({pct:5.1f}%)")
    
    print("\n" + "=" * 60)
    return stats


def compare_local_vs_tables(cfg: Config = default_config) -> Dict[str, Any]:
    """
    Compare local file counts vs 3LC table counts.
    
    Returns:
        Dict with comparison data for each split
    """
    comparison = {}
    
    # Get local stats
    try:
        local_counts = validate_dataset(cfg)
        local_train_dist = get_class_distribution(cfg.paths.abs_train_labels, cfg.num_classes)
        local_val_dist = get_class_distribution(cfg.paths.abs_val_labels, cfg.num_classes)
    except Exception as e:
        return {"error": f"Failed to read local files: {e}"}
    
    # Get table stats
    table_stats = get_table_stats(cfg)
    
    # Compare train
    comparison["train"] = {
        "local_images": local_counts["train_images"],
        "table_samples": table_stats["train"].get("samples", 0),
        "local_boxes": sum(local_train_dist.values()),
        "table_boxes": table_stats["train"].get("total_boxes", 0),
        "images_diff": table_stats["train"].get("samples", 0) - local_counts["train_images"],
        "boxes_diff": table_stats["train"].get("total_boxes", 0) - sum(local_train_dist.values()),
    }
    
    # Compare val
    comparison["val"] = {
        "local_images": local_counts["val_images"],
        "table_samples": table_stats["val"].get("samples", 0),
        "local_boxes": sum(local_val_dist.values()),
        "table_boxes": table_stats["val"].get("total_boxes", 0),
        "images_diff": table_stats["val"].get("samples", 0) - local_counts["val_images"],
        "boxes_diff": table_stats["val"].get("total_boxes", 0) - sum(local_val_dist.values()),
    }
    
    # Check for differences
    comparison["has_differences"] = (
        comparison["train"]["images_diff"] != 0 or
        comparison["train"]["boxes_diff"] != 0 or
        comparison["val"]["images_diff"] != 0 or
        comparison["val"]["boxes_diff"] != 0
    )
    
    return comparison


def print_comparison_report(cfg: Config = default_config) -> Dict[str, Any]:
    """
    Print a comparison between local files and 3LC tables.
    
    Returns:
        The comparison dict for further use
    """
    print("=" * 70)
    print("LOCAL FILES vs 3LC TABLES COMPARISON")
    print("=" * 70)
    
    comparison = compare_local_vs_tables(cfg)
    
    if "error" in comparison:
        print(f"\nError: {comparison['error']}")
        return comparison
    
    for split in ["train", "val"]:
        data = comparison[split]
        print(f"\n{split.upper()}:")
        print(f"  {'':20s} {'Local':>12s} {'3LC Table':>12s} {'Diff':>10s}")
        print(f"  {'-'*54}")
        
        img_diff = data["images_diff"]
        box_diff = data["boxes_diff"]
        img_diff_str = f"+{img_diff}" if img_diff > 0 else str(img_diff)
        box_diff_str = f"+{box_diff}" if box_diff > 0 else str(box_diff)
        
        print(f"  {'Images/Samples':20s} {data['local_images']:>12d} {data['table_samples']:>12d} {img_diff_str:>10s}")
        print(f"  {'Bounding Boxes':20s} {data['local_boxes']:>12d} {data['table_boxes']:>12d} {box_diff_str:>10s}")
    
    print("\n" + "-" * 70)
    if comparison["has_differences"]:
        print("! Differences detected between local files and 3LC tables.")
        print("  Run 'tables export' to sync 3LC changes to local files.")
    else:
        print("Local files and 3LC tables are in sync.")
    
    print("=" * 70)
    return comparison


def _convert_3lc_to_yolo(bbs_data: Dict[str, Any]) -> List[str]:
    """
    Convert 3LC bounding box format to YOLO format.
    
    3LC format: {bb_list: [{x0, x1, y0, y1, label}, ...]}
      - x0: x_center (normalized)
      - y0: y_center (normalized)
      - x1: width (normalized)
      - y1: height (normalized)
      
    YOLO format: class_id x_center y_center width height (all normalized)
    
    Note: 3LC already stores boxes in YOLO format (center + dimensions),
    so this is essentially a pass-through with validation.
    
    Returns:
        List of YOLO format strings, one per bbox
    """
    yolo_lines = []
    bb_list = bbs_data.get("bb_list", [])
    
    for bb in bb_list:
        class_id = bb.get("label", 0)
        # 3LC format: x0=x_center, y0=y_center, x1=width, y1=height
        x_center = bb.get("x0", 0)
        y_center = bb.get("y0", 0)
        width = bb.get("x1", 0)
        height = bb.get("y1", 0)
        
        # Clamp to [0, 1] range
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        width = max(0, min(1, width))
        height = max(0, min(1, height))
        
        yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    
    return yolo_lines


def export_tables(cfg: Config = default_config,
                  output_dir: Optional[Path] = None,
                  train_url: Optional[str] = None,
                  val_url: Optional[str] = None,
                  backup: bool = True) -> Dict[str, Path]:
    """
    Export 3LC tables to local YOLO format, updating the local dataset.
    
    Converts 3LC bounding box format to YOLO format and writes label files.
    Images are NOT copied - only label files are updated.
    
    Args:
        cfg: Configuration object
        output_dir: Output directory (defaults to cfg.paths.abs_data_dir)
        train_url: Specific train table URL (uses latest if None)
        val_url: Specific val table URL (uses latest if None)
        backup: If True, backup existing labels before overwriting
        
    Returns:
        Dict with paths to exported label directories
    """
    import shutil
    from datetime import datetime
    
    tlc_cfg = cfg.tlc
    exported = {}
    
    print("=" * 60)
    print("EXPORTING 3LC TABLES TO LOCAL YOLO FORMAT")
    print("=" * 60)
    
    for split, url in [("train", train_url), ("val", val_url)]:
        try:
            # Load table
            if url:
                print(f"\n  Loading {split} table from URL...")
                table = tlc.Table.from_url(url)
            else:
                print(f"\n  Loading {split} table (latest version)...")
                table = _load_table_by_name(tlc_cfg, split)
            
            print(f"    Loaded: {len(table)} samples")
            
            # Determine output paths
            if output_dir:
                labels_dir = output_dir / split / "labels"
            elif split == "train":
                labels_dir = cfg.paths.abs_train_labels
            else:
                labels_dir = cfg.paths.abs_val_labels
            
            # Backup existing labels if requested
            if backup and labels_dir.exists():
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_dir = labels_dir.parent / f"{labels_dir.name}_backup_{timestamp}"
                print(f"    Backing up existing labels to {backup_dir.name}...")
                shutil.copytree(labels_dir, backup_dir)
            
            # Ensure labels directory exists
            labels_dir.mkdir(parents=True, exist_ok=True)
            
            # Track which label files we write (to clean up orphans later)
            written_labels = set()
            
            # Export each row to YOLO format
            print(f"    Converting to YOLO format...")
            exported_count = 0
            total_boxes = 0
            
            for row in table:
                # Get image path to derive label filename
                image_path = row.get("image", "")
                if isinstance(image_path, str):
                    image_stem = Path(image_path).stem
                else:
                    continue
                
                # Get bounding boxes
                bbs = row.get("bbs", {})
                if not bbs:
                    continue
                
                # Convert to YOLO format
                yolo_lines = _convert_3lc_to_yolo(bbs)
                total_boxes += len(yolo_lines)
                
                # Write label file
                label_path = labels_dir / f"{image_stem}.txt"
                with open(label_path, "w") as f:
                    f.write("\n".join(yolo_lines))
                    if yolo_lines:
                        f.write("\n")
                
                written_labels.add(label_path.name)
                exported_count += 1
            
            # Clean up orphaned label files (labels for images removed from table)
            orphaned_count = 0
            for existing_label in labels_dir.glob("*.txt"):
                if existing_label.name not in written_labels:
                    existing_label.unlink()
                    orphaned_count += 1
            
            exported[split] = labels_dir
            print(f"    Exported: {exported_count} label files, {total_boxes} bounding boxes")
            if orphaned_count > 0:
                print(f"    Cleaned up: {orphaned_count} orphaned label files")
            
        except Exception as e:
            print(f"    Error exporting {split}: {e}")
            import traceback
            traceback.print_exc()
            exported[split] = None
    
    print("\n" + "=" * 60)
    
    # Summary
    success_count = sum(1 for v in exported.values() if v is not None)
    print(f"Export complete: {success_count}/2 splits exported")
    
    if success_count > 0:
        print("\nLocal labels updated. Run 'check' to verify new statistics.")
        print("Note: Images are not modified - only label files are updated.")
    
    return exported


def get_test_images(cfg: Config = default_config) -> List[Path]:
    """
    Get sorted list of test image paths, deduplicated by stem.
    """
    test_dir = cfg.paths.abs_test_images
    images_dict = {}
    
    for ext in ["*.jpg", "*.jpeg", "*.JPG", "*.JPEG", "*.png", "*.PNG"]:
        for img_path in test_dir.glob(ext):
            image_id = img_path.stem
            if image_id not in images_dict:
                images_dict[image_id] = img_path
    
    return [images_dict[k] for k in sorted(images_dict.keys())]


# =============================================================================
# COMPREHENSIVE DATASET ANALYSIS
# =============================================================================

def parse_yolo_label(label_path: Path) -> List[Dict[str, Any]]:
    """
    Parse a YOLO format label file.
    
    Returns:
        List of dicts with class_id, x_center, y_center, width, height, area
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
                    'area': float(parts[3]) * float(parts[4]),
                })
    return boxes


from typing import Any


def analyze_dataset(cfg: Config = default_config, splits: List[str] = None) -> Dict[str, Any]:
    """
    Comprehensive analysis of the dataset for informed training decisions.
    
    Args:
        cfg: Configuration object
        splits: Which splits to analyze (default: ['train', 'val'])
        
    Returns:
        Dict with detailed statistics including class distribution, box sizes,
        objects per image, and computed metrics.
    """
    if splits is None:
        splits = ['train', 'val']
    
    stats = {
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
    
    split_paths = {
        'train': (cfg.paths.abs_train_images, cfg.paths.abs_train_labels),
        'val': (cfg.paths.abs_val_images, cfg.paths.abs_val_labels),
    }
    
    for split in splits:
        if split not in split_paths:
            continue
        images_dir, labels_dir = split_paths[split]
        
        if not images_dir.exists():
            print(f"Warning: {images_dir} not found, skipping {split}")
            continue
        
        split_stats = {
            'n_images': 0,
            'n_boxes': 0,
            'class_distribution': defaultdict(int),
            'box_sizes': [],
            'boxes_per_image': [],
            'empty_images': 0,
            'per_image_details': [],  # For verbose mode
            'empty_image_names': [],  # For verbose mode
            'tiny_box_images': [],  # Images with potentially erroneous tiny boxes
        }
        
        image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
        split_stats['n_images'] = len(image_files)
        stats['overall']['total_images'] += len(image_files)
        
        for img_path in image_files:
            label_path = labels_dir / f"{img_path.stem}.txt"
            boxes = parse_yolo_label(label_path)
            
            # Track per-image details for verbose mode
            image_class_dist = defaultdict(int)
            for box in boxes:
                image_class_dist[box['class_id']] += 1
            
            split_stats['per_image_details'].append({
                'name': img_path.name,
                'box_count': len(boxes),
                'class_distribution': dict(image_class_dist),
            })
            
            split_stats['boxes_per_image'].append(len(boxes))
            stats['overall']['boxes_per_image'].append(len(boxes))
            
            if len(boxes) == 0:
                split_stats['empty_images'] += 1
                stats['overall']['empty_images'] += 1
                split_stats['empty_image_names'].append(img_path.name)
            
            has_tiny_box = False
            tiny_boxes_in_image = []
            for box in boxes:
                cls = box['class_id']
                split_stats['n_boxes'] += 1
                stats['overall']['total_boxes'] += 1
                split_stats['class_distribution'][cls] += 1
                stats['overall']['class_distribution'][cls] += 1
                
                size_info = (cls, box['width'], box['height'], box['area'])
                split_stats['box_sizes'].append(size_info)
                stats['overall']['box_sizes'].append(size_info)
                
                # Track tiny boxes (potential annotation errors)
                if box['area'] < 0.0001:  # < 0.01% of image area
                    has_tiny_box = True
                    tiny_boxes_in_image.append({
                        'class_id': cls,
                        'area': box['area'],
                        'width': box['width'],
                        'height': box['height'],
                    })
            
            if has_tiny_box:
                split_stats['tiny_box_images'].append({
                    'name': img_path.name,
                    'tiny_boxes': tiny_boxes_in_image,
                })
        
        split_stats['class_distribution'] = dict(split_stats['class_distribution'])
        stats['splits'][split] = split_stats
    
    stats['overall']['class_distribution'] = dict(stats['overall']['class_distribution'])
    stats['computed'] = _compute_derived_stats(stats, cfg)
    
    return stats


def _compute_derived_stats(stats: Dict[str, Any], cfg: Config) -> Dict[str, Any]:
    """Compute derived statistics from raw analysis."""
    derived = {}
    class_dist = stats['overall']['class_distribution']
    total_boxes = stats['overall']['total_boxes']
    
    if total_boxes > 0:
        derived['class_percentages'] = {
            cfg.class_names[k] if k < len(cfg.class_names) else f'Class {k}': v / total_boxes * 100
            for k, v in class_dist.items()
        }
        
        if class_dist:
            max_count = max(class_dist.values())
            min_count = min(class_dist.values()) if min(class_dist.values()) > 0 else 1
            derived['imbalance_ratio'] = max_count / min_count
            
            minority_cls = min(class_dist, key=class_dist.get)
            derived['minority_class'] = cfg.class_names[minority_cls] if minority_cls < len(cfg.class_names) else f'Class {minority_cls}'
            derived['minority_class_count'] = class_dist[minority_cls]
    
    box_sizes = stats['overall']['box_sizes']
    if box_sizes:
        sizes_by_class = defaultdict(list)
        for cls, w, h, area in box_sizes:
            sizes_by_class[cls].append({'width': w, 'height': h, 'area': area})
        
        derived['box_stats_by_class'] = {}
        for cls, sizes in sizes_by_class.items():
            areas = [s['area'] for s in sizes]
            cls_name = cfg.class_names[cls] if cls < len(cfg.class_names) else f'Class {cls}'
            
            # Sort areas for percentile calculations
            sorted_areas = sorted(areas)
            n = len(sorted_areas)
            
            derived['box_stats_by_class'][cls_name] = {
                'count': len(sizes),
                'mean_area': sum(areas) / len(areas),
                'min_area': min(areas),
                'max_area': max(areas),
                'median_area': sorted_areas[n // 2],
                'p25_area': sorted_areas[n // 4] if n >= 4 else sorted_areas[0],
                'p75_area': sorted_areas[3 * n // 4] if n >= 4 else sorted_areas[-1],
                # Small object breakdown per class
                'tiny_count': sum(1 for a in areas if a < 0.0001),  # < 0.01% - likely errors
                'very_small_count': sum(1 for a in areas if 0.0001 <= a < 0.005),  # 0.01-0.5%
                'small_count': sum(1 for a in areas if 0.005 <= a < 0.01),  # 0.5-1%
            }
        
        all_areas = [s[3] for s in box_sizes]
        derived['overall_mean_area'] = sum(all_areas) / len(all_areas)
        
        # Detailed small object breakdown
        derived['tiny_object_count'] = sum(1 for a in all_areas if a < 0.0001)  # < 0.01% - likely errors
        derived['very_small_object_count'] = sum(1 for a in all_areas if 0.0001 <= a < 0.005)  # 0.01-0.5%
        derived['small_object_count'] = sum(1 for a in all_areas if a < 0.01)  # < 1%
        derived['small_object_percentage'] = derived['small_object_count'] / len(all_areas) * 100
        
        # Area distribution bins
        derived['area_distribution'] = {
            'tiny (<0.01%)': sum(1 for a in all_areas if a < 0.0001),
            'very_small (0.01-0.5%)': sum(1 for a in all_areas if 0.0001 <= a < 0.005),
            'small (0.5-1%)': sum(1 for a in all_areas if 0.005 <= a < 0.01),
            'medium (1-5%)': sum(1 for a in all_areas if 0.01 <= a < 0.05),
            'large (5-25%)': sum(1 for a in all_areas if 0.05 <= a < 0.25),
            'very_large (>25%)': sum(1 for a in all_areas if a >= 0.25),
        }
    
    boxes_per_image = stats['overall']['boxes_per_image']
    if boxes_per_image:
        derived['mean_objects_per_image'] = sum(boxes_per_image) / len(boxes_per_image)
        derived['max_objects_per_image'] = max(boxes_per_image)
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
    
    # Class imbalance
    imbalance = computed.get('imbalance_ratio', 1.0)
    if imbalance > 3:
        minority = computed.get('minority_class', 'unknown')
        recommendations.append(
            f"HIGH CLASS IMBALANCE (ratio: {imbalance:.1f}x). '{minority}' is underrepresented.\n"
            f"  - Use AugmentationConfig.class_imbalance()\n"
            f"  - Enable copy_paste=0.2-0.3\n"
            f"  - Consider adding more {minority} training images"
        )
    elif imbalance > 1.5:
        recommendations.append(
            f"Moderate class imbalance (ratio: {imbalance:.1f}x). Consider copy_paste=0.1-0.2."
        )
    
    # Small objects
    small_pct = computed.get('small_object_percentage', 0)
    if small_pct > 30:
        recommendations.append(
            f"MANY SMALL OBJECTS ({small_pct:.1f}% are <1% of image area).\n"
            f"  - Use AugmentationConfig.small_objects()\n"
            f"  - Enable high mosaic (1.0) and scale (0.7-0.9)\n"
            f"  - Disable mixup (blurs small objects)"
        )
    elif small_pct > 10:
        recommendations.append(
            f"Some small objects detected ({small_pct:.1f}%). Consider small_objects preset."
        )
    
    # Empty images
    empty_pct = computed.get('empty_image_percentage', 0)
    if empty_pct > 5:
        recommendations.append(
            f"Notable empty images ({empty_pct:.1f}%). Check if intentional negatives or missing labels."
        )
    
    # High object density
    mean_objects = computed.get('mean_objects_per_image', 0)
    if mean_objects > 10:
        recommendations.append(
            f"High object density (mean: {mean_objects:.1f}/image). Mosaic augmentation handles this well."
        )
    
    if not recommendations:
        recommendations.append(
            "Dataset looks well-balanced. Start with AugmentationConfig.moderate() and baseline training."
        )
    
    return recommendations


def print_analysis_report(stats: Dict[str, Any], cfg: Config = default_config, 
                          verbose: bool = False) -> None:
    """
    Print a formatted dataset analysis report.
    
    Args:
        stats: Statistics from analyze_dataset()
        cfg: Configuration object
        verbose: If True, show detailed per-image breakdown
    """
    print("=" * 70)
    print("DATASET ANALYSIS REPORT")
    print("=" * 70)
    
    print(f"\nTotal images: {stats['overall']['total_images']}")
    print(f"Total annotations: {stats['overall']['total_boxes']}")
    print(f"Empty images: {stats['overall']['empty_images']}")
    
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
            max_boxes = max(split_stats['boxes_per_image'])
            min_boxes = min(split_stats['boxes_per_image'])
            print(f"  Avg boxes/image: {mean_boxes:.2f}")
            if verbose:
                print(f"  Min boxes/image: {min_boxes}")
                print(f"  Max boxes/image: {max_boxes}")
    
    computed = stats.get('computed', {})
    
    print("\n" + "-" * 70)
    print("CLASS DISTRIBUTION")
    print("-" * 70)
    
    class_pcts = computed.get('class_percentages', {})
    for cls_name, pct in sorted(class_pcts.items()):
        print(f"  {cls_name:20s}: {pct:5.1f}%")
    
    if 'imbalance_ratio' in computed:
        print(f"\n  Imbalance ratio: {computed['imbalance_ratio']:.2f}x")
    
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
    
    # Size distribution
    if 'area_distribution' in computed:
        print(f"\nBox Size Distribution:")
        total = sum(computed['area_distribution'].values())
        for size_cat, count in computed['area_distribution'].items():
            pct = (count / total * 100) if total > 0 else 0
            bar = '#' * int(pct / 2)
            print(f"  {size_cat:<22}: {count:>4} ({pct:5.1f}%) {bar}")
    
    # Small object warning
    if computed.get('tiny_object_count', 0) > 0:
        print(f"\n  WARNING: {computed['tiny_object_count']} boxes have area < 0.01% (likely annotation errors!)")
    
    if 'small_object_percentage' in computed:
        print(f"\nSmall objects (<1% image area): {computed['small_object_percentage']:.1f}%")
    
    # Verbose: Per-image details
    if verbose:
        print("\n" + "-" * 70)
        print("DETAILED SIZE ANALYSIS BY CLASS")
        print("-" * 70)
        
        if 'box_stats_by_class' in computed:
            print(f"\n{'Class':<20} {'Median':>10} {'25th%':>10} {'75th%':>10} {'Tiny':>6} {'V.Small':>8} {'Small':>6}")
            print("-" * 80)
            for cls_name, cls_stats in computed['box_stats_by_class'].items():
                print(f"{cls_name:<20} "
                      f"{cls_stats['median_area']:>10.4f} "
                      f"{cls_stats['p25_area']:>10.4f} "
                      f"{cls_stats['p75_area']:>10.4f} "
                      f"{cls_stats['tiny_count']:>6} "
                      f"{cls_stats['very_small_count']:>8} "
                      f"{cls_stats['small_count']:>6}")
            print("\n  Tiny: <0.01% area (likely errors)")
            print("  V.Small: 0.01-0.5% area")
            print("  Small: 0.5-1% area")
        
        # Show images with tiny boxes (potential annotation errors)
        print("\n" + "-" * 70)
        print("IMAGES WITH TINY BOXES (potential annotation errors)")
        print("-" * 70)
        
        for split_name, split_stats in stats['splits'].items():
            tiny_box_images = split_stats.get('tiny_box_images', [])
            if tiny_box_images:
                print(f"\n{split_name.upper()} - {len(tiny_box_images)} images with tiny boxes:")
                print(f"  {'Image':<40} {'Class':<18} {'Area':>10} {'W x H'}")
                print(f"  {'-'*80}")
                for img_info in tiny_box_images[:15]:
                    for box in img_info['tiny_boxes']:
                        cls_name = cfg.class_names[box['class_id']] if box['class_id'] < len(cfg.class_names) else f"Class {box['class_id']}"
                        print(f"  {img_info['name']:<40} {cls_name:<18} {box['area']:>10.6f} {box['width']:.4f} x {box['height']:.4f}")
                if len(tiny_box_images) > 15:
                    print(f"  ... and {len(tiny_box_images) - 15} more images")
            else:
                print(f"\n{split_name.upper()} - No tiny boxes found (good!)")
        
        print("\n" + "-" * 70)
        print("DETAILED PER-IMAGE BREAKDOWN")
        print("-" * 70)
        
        for split_name, split_stats in stats['splits'].items():
            print(f"\n{split_name.upper()} - Top 10 images by box count:")
            
            # Sort by box count descending
            per_image = split_stats.get('per_image_details', [])
            sorted_images = sorted(per_image, key=lambda x: x['box_count'], reverse=True)
            
            print(f"  {'Image':<40} {'Boxes':>6}  Class breakdown")
            print(f"  {'-'*65}")
            for img_info in sorted_images[:10]:
                class_str = ", ".join(
                    f"{cfg.class_names[k] if k < len(cfg.class_names) else f'C{k}'}:{v}"
                    for k, v in sorted(img_info['class_distribution'].items())
                )
                print(f"  {img_info['name']:<40} {img_info['box_count']:>6}  {class_str}")
            
            # Show images with fewest boxes (non-empty)
            non_empty = [x for x in sorted_images if x['box_count'] > 0]
            if non_empty:
                print(f"\n{split_name.upper()} - Bottom 5 images by box count (non-empty):")
                print(f"  {'Image':<40} {'Boxes':>6}  Class breakdown")
                print(f"  {'-'*65}")
                for img_info in reversed(non_empty[-5:]):
                    class_str = ", ".join(
                        f"{cfg.class_names[k] if k < len(cfg.class_names) else f'C{k}'}:{v}"
                        for k, v in sorted(img_info['class_distribution'].items())
                    )
                    print(f"  {img_info['name']:<40} {img_info['box_count']:>6}  {class_str}")
            
            # Show empty images
            empty_names = split_stats.get('empty_image_names', [])
            if empty_names:
                print(f"\n{split_name.upper()} - Empty images ({len(empty_names)}):")
                for name in empty_names[:10]:
                    print(f"  - {name}")
                if len(empty_names) > 10:
                    print(f"  ... and {len(empty_names) - 10} more")
    
    print("\n" + "=" * 70)
    print("RECOMMENDATIONS")
    print("=" * 70)
    
    for i, rec in enumerate(get_recommendations(stats), 1):
        print(f"\n{i}. {rec}")
    
    print("\n" + "=" * 70)


def validate_labels(cfg: Config = default_config, split: str = 'train') -> Dict[str, List[str]]:
    """
    Validate label files for common issues.
    
    Returns:
        Dict with lists of problematic files by issue type
    """
    split_paths = {
        'train': (cfg.paths.abs_train_images, cfg.paths.abs_train_labels),
        'val': (cfg.paths.abs_val_images, cfg.paths.abs_val_labels),
    }
    
    if split not in split_paths:
        raise ValueError(f"Unknown split: {split}")
    
    images_dir, labels_dir = split_paths[split]
    
    issues = {
        'missing_labels': [],
        'empty_labels': [],
        'invalid_class': [],
        'invalid_coords': [],
        'malformed_lines': [],
    }
    
    image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
    
    for img_path in image_files:
        label_path = labels_dir / f"{img_path.stem}.txt"
        
        if not label_path.exists():
            issues['missing_labels'].append(str(img_path.name))
            continue
        
        if label_path.stat().st_size == 0:
            issues['empty_labels'].append(str(label_path.name))
            continue
        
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
                
                if class_id not in [0, 1, 2]:
                    issues['invalid_class'].append(f"{label_path.name}:{line_num} (class={class_id})")
                
                if not all(0 <= c <= 1 for c in coords):
                    issues['invalid_coords'].append(f"{label_path.name}:{line_num}")
    
    return issues


def print_validation_report(issues: Dict[str, List[str]]) -> None:
    """Print label validation report."""
    print("=" * 70)
    print("LABEL VALIDATION REPORT")
    print("=" * 70)
    
    total_issues = sum(len(v) for v in issues.values())
    
    if total_issues == 0:
        print("\n✓ No issues found! Labels are valid.")
    else:
        print(f"\n⚠ Found {total_issues} issue(s):")
        
        for issue_type, files in issues.items():
            if files:
                print(f"\n{issue_type.upper()} ({len(files)}):")
                for f in files[:10]:
                    print(f"  - {f}")
                if len(files) > 10:
                    print(f"  ... and {len(files) - 10} more")
    
    print("\n" + "=" * 70)