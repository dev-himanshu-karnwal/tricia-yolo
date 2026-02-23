#!/usr/bin/env python3
"""
PyTorch YOLO Inference Script
Loads yolo11n.pt and runs inference on image.png
"""

import json
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from typing import List, Dict, Tuple
import torch


def load_model(model_path: str = "yolo11n.pt") -> YOLO:
    """
    Load YOLO model from PyTorch checkpoint.
    
    Args:
        model_path: Path to .pt model file
        
    Returns:
        Loaded YOLO model
    """
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    print(f"Loading PyTorch model from {model_path}...")
    model = YOLO(model_path)
    model.to('cpu')  # Ensure CPU mode for compatibility
    model.eval()
    print("Model loaded successfully.")
    return model


def run_inference(model: YOLO, image_path: str = "image.png") -> List[Dict]:
    """
    Run inference on an image using PyTorch YOLO model.
    
    Args:
        model: Loaded YOLO model
        image_path: Path to input image
        
    Returns:
        List of detection dictionaries with bbox, class, confidence
    """
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    print(f"Running inference on {image_path}...")
    
    # Run inference
    results = model(image_path, verbose=False)
    
    # Extract detections
    detections = []
    result = results[0]  # Get first (and only) result
    
    if result.boxes is not None:
        boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2 format
        confidences = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)
        class_names = [result.names[cls_id] for cls_id in class_ids]
        
        for i in range(len(boxes)):
            detections.append({
                "bbox": boxes[i].tolist(),
                "class_id": int(class_ids[i]),
                "class_name": class_names[i],
                "confidence": float(confidences[i])
            })
    
    print(f"Found {len(detections)} detections.")
    return detections


def draw_boxes(image_path: str, detections: List[Dict], output_path: str = "pytorch_result.png"):
    """
    Draw bounding boxes and labels on image.
    
    Args:
        image_path: Path to input image
        detections: List of detection dictionaries
        output_path: Path to save output image
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    for det in detections:
        bbox = det["bbox"]
        x1, y1, x2, y2 = map(int, bbox)
        class_name = det["class_name"]
        confidence = det["confidence"]
        
        # Draw bounding box
        color = (0, 255, 0)  # Green
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        label = f"{class_name}: {confidence:.2f}"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        label_y = max(y1, label_size[1] + 10)
        
        # Background for text
        cv2.rectangle(img_rgb, (x1, label_y - label_size[1] - 10), 
                     (x1 + label_size[0], label_y), color, -1)
        cv2.putText(img_rgb, label, (x1, label_y - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    
    # Convert back to BGR for saving
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, img_bgr)
    print(f"Saved visualization to {output_path}")


def log_results(detections: List[Dict]):
    """
    Log detection results in structured JSON-like format.
    
    Args:
        detections: List of detection dictionaries
    """
    print("\n" + "="*60)
    print("PYTORCH INFERENCE RESULTS")
    print("="*60)
    
    results_dict = {
        "total_detections": len(detections),
        "detections": detections
    }
    
    print(json.dumps(results_dict, indent=2))
    print("="*60 + "\n")


def main():
    """Main execution function."""
    try:
        # Load model
        model = load_model("yolo11n.pt")
        
        # Run inference
        detections = run_inference(model, "image.png")
        
        # Log results
        log_results(detections)
        
        # Save visualization
        draw_boxes("image.png", detections, "pytorch_result.png")
        
        # Save results to JSON for comparison
        with open("pytorch_results.json", "w") as f:
            json.dump(detections, f, indent=2)
        
        print("PyTorch inference completed successfully!")
        
    except Exception as e:
        print(f"ERROR: {e}")
        raise


if __name__ == "__main__":
    main()
