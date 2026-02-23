#!/usr/bin/env python3
"""
Comparison Script
Compares PyTorch and ONNX inference results using IoU metric
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple


def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    
    Args:
        box1: [x1, y1, x2, y2] format
        box2: [x1, y1, x2, y2] format
        
    Returns:
        IoU value between 0 and 1
    """
    # Convert to numpy arrays
    box1 = np.array(box1)
    box2 = np.array(box2)
    
    # Calculate intersection area
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])
    
    if x2_inter <= x1_inter or y2_inter <= y1_inter:
        return 0.0
    
    intersection_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    
    # Calculate union area
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - intersection_area
    
    if union_area == 0:
        return 0.0
    
    iou = intersection_area / union_area
    return float(iou)


def match_detections(pytorch_dets: List[Dict], onnx_dets: List[Dict], 
                    iou_threshold: float = 0.5, conf_threshold: float = 0.25) -> List[Dict]:
    """
    Match detections between PyTorch and ONNX results.
    
    Args:
        pytorch_dets: PyTorch detection results
        onnx_dets: ONNX detection results
        iou_threshold: Minimum IoU to consider a match
        conf_threshold: Minimum confidence to consider
        
    Returns:
        List of matched detection pairs with IoU scores
    """
    # Filter by confidence threshold
    pytorch_filtered = [d for d in pytorch_dets if d["confidence"] >= conf_threshold]
    onnx_filtered = [d for d in onnx_dets if d["confidence"] >= conf_threshold]
    
    matches = []
    used_onnx_indices = set()
    
    # Sort PyTorch detections by confidence (highest first)
    pytorch_sorted = sorted(pytorch_filtered, key=lambda x: x["confidence"], reverse=True)
    
    for pytorch_det in pytorch_sorted:
        best_match = None
        best_iou = 0.0
        best_onnx_idx = -1
        
        # Find best matching ONNX detection
        for idx, onnx_det in enumerate(onnx_filtered):
            if idx in used_onnx_indices:
                continue
            
            # Must be same class
            if pytorch_det["class_id"] != onnx_det["class_id"]:
                continue
            
            # Calculate IoU
            iou = calculate_iou(pytorch_det["bbox"], onnx_det["bbox"])
            
            if iou > best_iou and iou >= iou_threshold:
                best_iou = iou
                best_match = onnx_det
                best_onnx_idx = idx
        
        if best_match is not None:
            matches.append({
                "pytorch_detection": pytorch_det,
                "onnx_detection": best_match,
                "iou": best_iou,
                "class_id": pytorch_det["class_id"],
                "class_name": pytorch_det.get("class_name", f"class_{pytorch_det['class_id']}")
            })
            used_onnx_indices.add(best_onnx_idx)
    
    return matches


def analyze_comparison(pytorch_results_path: str = "pytorch_results.json",
                      onnx_results_path: str = "onnx_results.json"):
    """
    Load results and perform comparison analysis.
    
    Args:
        pytorch_results_path: Path to PyTorch results JSON
        onnx_results_path: Path to ONNX results JSON
    """
    # Load results
    if not Path(pytorch_results_path).exists():
        raise FileNotFoundError(f"PyTorch results not found: {pytorch_results_path}")
    if not Path(onnx_results_path).exists():
        raise FileNotFoundError(f"ONNX results not found: {onnx_results_path}")
    
    with open(pytorch_results_path, 'r') as f:
        pytorch_dets = json.load(f)
    
    with open(onnx_results_path, 'r') as f:
        onnx_dets = json.load(f)
    
    print("\n" + "="*60)
    print("PYTORCH vs ONNX COMPARISON")
    print("="*60)
    
    print(f"\nPyTorch detections: {len(pytorch_dets)}")
    print(f"ONNX detections: {len(onnx_dets)}")
    
    # Match detections
    matches = match_detections(pytorch_dets, onnx_dets, iou_threshold=0.5)
    
    print(f"\nMatched detections: {len(matches)}")
    
    if len(matches) == 0:
        print("\n⚠ No matching detections found. Results may differ significantly.")
        return
    
    # Calculate IoU statistics
    ious = [match["iou"] for match in matches]
    mean_iou = np.mean(ious)
    max_iou = np.max(ious)
    min_iou = np.min(ious)
    median_iou = np.median(ious)
    
    print("\n" + "-"*60)
    print("IoU STATISTICS")
    print("-"*60)
    print(f"Mean IoU:   {mean_iou:.4f}")
    print(f"Median IoU: {median_iou:.4f}")
    print(f"Max IoU:    {max_iou:.4f}")
    print(f"Min IoU:    {min_iou:.4f}")
    print(f"Std Dev:    {np.std(ious):.4f}")
    
    # Analyze discrepancies
    print("\n" + "-"*60)
    print("DETECTION ANALYSIS")
    print("-"*60)
    
    # Count detections by class
    pytorch_classes = {}
    onnx_classes = {}
    
    for det in pytorch_dets:
        class_id = det["class_id"]
        pytorch_classes[class_id] = pytorch_classes.get(class_id, 0) + 1
    
    for det in onnx_dets:
        class_id = det["class_id"]
        onnx_classes[class_id] = onnx_classes.get(class_id, 0) + 1
    
    print("\nDetections by class:")
    all_classes = set(list(pytorch_classes.keys()) + list(onnx_classes.keys()))
    for class_id in sorted(all_classes):
        pytorch_count = pytorch_classes.get(class_id, 0)
        onnx_count = onnx_classes.get(class_id, 0)
        diff = pytorch_count - onnx_count
        print(f"  Class {class_id}: PyTorch={pytorch_count}, ONNX={onnx_count}, Diff={diff:+d}")
    
    # Show some example matches
    print("\n" + "-"*60)
    print("EXAMPLE MATCHES (Top 5 by IoU)")
    print("-"*60)
    
    sorted_matches = sorted(matches, key=lambda x: x["iou"], reverse=True)
    for i, match in enumerate(sorted_matches[:5], 1):
        pytorch_det = match["pytorch_detection"]
        onnx_det = match["onnx_detection"]
        print(f"\nMatch {i}:")
        print(f"  Class: {match['class_name']} (ID: {match['class_id']})")
        print(f"  IoU: {match['iou']:.4f}")
        print(f"  PyTorch bbox: {[f'{x:.2f}' for x in pytorch_det['bbox']]}")
        print(f"  ONNX bbox:    {[f'{x:.2f}' for x in onnx_det['bbox']]}")
        print(f"  PyTorch conf: {pytorch_det['confidence']:.4f}")
        print(f"  ONNX conf:    {onnx_det['confidence']:.4f}")
    
    # Explain discrepancies
    print("\n" + "-"*60)
    print("DISCREPANCY ANALYSIS")
    print("-"*60)
    
    if mean_iou < 0.9:
        print("\n⚠ Mean IoU is below 0.9. Possible reasons:")
        print("  1. Numerical precision differences between PyTorch and ONNX Runtime")
        print("  2. Different NMS implementations or thresholds")
        print("  3. Slight differences in preprocessing (normalization, resizing)")
        print("  4. Model quantization or optimization during ONNX export")
    else:
        print("\n✓ Mean IoU is high (>0.9). Results are well-aligned.")
    
    if len(pytorch_dets) != len(onnx_dets):
        print(f"\n⚠ Detection count mismatch: PyTorch={len(pytorch_dets)}, ONNX={len(onnx_dets)}")
        print("  This could be due to:")
        print("  - Different NMS thresholds")
        print("  - Different confidence thresholds")
        print("  - Edge cases in postprocessing")
    
    print("\n" + "="*60)
    
    # Save comparison results
    comparison_results = {
        "pytorch_detections": len(pytorch_dets),
        "onnx_detections": len(onnx_dets),
        "matched_detections": len(matches),
        "iou_statistics": {
            "mean": float(mean_iou),
            "median": float(median_iou),
            "max": float(max_iou),
            "min": float(min_iou),
            "std": float(np.std(ious))
        },
        "matches": matches
    }
    
    with open("comparison_results.json", "w") as f:
        json.dump(comparison_results, f, indent=2)
    
    print("\nComparison results saved to comparison_results.json")


def main():
    """Main execution function."""
    try:
        analyze_comparison()
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
