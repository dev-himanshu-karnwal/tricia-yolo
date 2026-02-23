#!/usr/bin/env python3
"""
ONNX Runtime Inference Script
Loads yolo11n.onnx and runs inference on image.png using ONNX Runtime
"""

import json
import cv2
import numpy as np
from pathlib import Path
import onnxruntime as ort
from typing import List, Dict


def load_onnx_model(onnx_path: str = "yolo11n.onnx"):
    """
    Load ONNX model and create inference session.
    
    Args:
        onnx_path: Path to ONNX model file
        
    Returns:
        ONNX Runtime inference session
    """
    if not Path(onnx_path).exists():
        raise FileNotFoundError(f"ONNX model file not found: {onnx_path}")
    
    print(f"Loading ONNX model from {onnx_path}...")
    
    # Create inference session with CPU provider
    session = ort.InferenceSession(
        onnx_path,
        providers=['CPUExecutionProvider']
    )
    
    # Get model metadata
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    output_names = [output.name for output in session.get_outputs()]
    
    print(f"Model loaded successfully.")
    print(f"Input name: {input_name}")
    print(f"Input shape: {input_shape}")
    print(f"Output names: {output_names}")
    
    return session, input_name, input_shape, output_names


def preprocess_image(image_path: str, target_size: tuple = (640, 640)) -> tuple:
    """
    Preprocess image for YOLO inference.
    Matches PyTorch YOLO preprocessing exactly.
    
    Args:
        image_path: Path to input image
        target_size: Target size (width, height)
        
    Returns:
        Tuple of (preprocessed_image, original_image, scale, pad)
    """
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    original_img = img.copy()
    original_height, original_width = img.shape[:2]
    
    # Resize with letterboxing (maintain aspect ratio)
    target_width, target_height = target_size
    
    # Calculate scale
    scale = min(target_width / original_width, target_height / original_height)
    new_width = int(original_width * scale)
    new_height = int(original_height * scale)
    
    # Resize image
    resized = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    
    # Create padded image
    padded = np.full((target_height, target_width, 3), 114, dtype=np.uint8)  # 114 is YOLO pad value
    
    # Calculate padding offsets (center the image)
    pad_x = (target_width - new_width) // 2
    pad_y = (target_height - new_height) // 2
    
    # Place resized image in center
    padded[pad_y:pad_y + new_height, pad_x:pad_x + new_width] = resized
    
    # Convert BGR to RGB
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    
    # Normalize to [0, 1] and convert to float32
    normalized = rgb.astype(np.float32) / 255.0
    
    # Convert HWC to CHW format
    chw = np.transpose(normalized, (2, 0, 1))
    
    # Add batch dimension: (1, 3, H, W)
    batch = np.expand_dims(chw, axis=0)
    
    return batch, original_img, scale, (pad_x, pad_y)


def postprocess_outputs(outputs: List[np.ndarray], scale: float, pad: tuple, 
                       conf_threshold: float = 0.25, iou_threshold: float = 0.45) -> List[Dict]:
    """
    Postprocess YOLO outputs to extract bounding boxes, classes, and confidences.
    Handles both raw YOLO outputs and pre-NMS outputs from Ultralytics export.
    
    Args:
        outputs: Model output tensors
        scale: Scale factor from preprocessing
        pad: Padding offsets (pad_x, pad_y)
        conf_threshold: Confidence threshold
        iou_threshold: IoU threshold for NMS
        
    Returns:
        List of detection dictionaries
    """
    # Get the first output (main detection output)
    predictions = outputs[0]
    
    if len(predictions.shape) != 3:
        raise ValueError(f"Unexpected output shape: {predictions.shape}. Expected 3D tensor")
    
    batch_size, dim1, dim2 = predictions.shape
    
    # YOLO ONNX output can be either:
    # Format A: (batch, num_boxes, features) - e.g., (1, 8400, 84)
    # Format B: (batch, features, num_boxes) - e.g., (1, 84, 8400)
    # We need to detect which format it is
    if dim1 > dim2:
        # Format A: (batch, num_boxes, features)
        num_boxes, num_features = dim1, dim2
        predictions = predictions[0]  # Remove batch dimension: (num_boxes, features)
    else:
        # Format B: (batch, features, num_boxes) - transpose to (batch, num_boxes, features)
        num_features, num_boxes = dim1, dim2
        predictions = predictions[0].transpose(1, 0)  # (features, num_boxes) -> (num_boxes, features)
    
    # YOLO v8/v11 ONNX export typically outputs: (batch, num_boxes, 4 + num_classes)
    # Where 4 = bbox coordinates (could be center or corner format)
    # Ultralytics export may already apply NMS, so boxes might be in xyxy format
    
    if num_features < 5:
        raise ValueError(f"Unexpected number of features: {num_features}. Expected at least 5 (4 bbox + 1 class)")
    
    detections = []
    pad_x, pad_y = pad
    input_width, input_height = 640, 640
    
    # Ultralytics YOLO v8+ ONNX export typically outputs:
    # Option 1: (batch, num_detections, 6) - [x1, y1, x2, y2, confidence, class_id] - post-NMS
    # Option 2: (batch, num_boxes, 4 + num_classes) - [cx, cy, w, h, class_probs...] - pre-NMS
    
    # Detect format based on number of features
    # Ultralytics export typically produces 6 features: [x1, y1, x2, y2, conf, class]
    # But raw YOLO outputs have 4 + num_classes features: [cx, cy, w, h, class_probs...]
    if num_features == 6:
        # Format: [x1, y1, x2, y2, confidence, class_id] - already postprocessed by Ultralytics
        is_postprocessed = True
    elif num_features >= 5:
        # Format: [cx, cy, w, h, class_probs...] - needs postprocessing
        is_postprocessed = False
    else:
        raise ValueError(f"Unexpected number of features: {num_features}")
    
    # Try to detect if coordinates are normalized or absolute
    sample_box = predictions[0, :4]
    is_normalized = np.all(np.abs(sample_box) < 2.0)  # Normalized values are typically < 1.0
    
    for i in range(num_boxes):
        box_data = predictions[i, :]
        
        if is_postprocessed:
            # Format: [x1, y1, x2, y2, confidence, class_id]
            x1, y1, x2, y2 = box_data[:4]
            confidence = float(box_data[4])
            class_id = int(box_data[5])
            
            # Filter by confidence
            if confidence < conf_threshold:
                continue
            
            # Coordinates are already in xyxy format, but may be normalized or absolute
            if is_normalized:
                # Normalized xyxy format - convert to absolute
                x1 *= input_width
                y1 *= input_height
                x2 *= input_width
                y2 *= input_height
            # else: already in absolute coordinates
        else:
            # Format: [cx, cy, w, h, class_probs...] - needs conversion
            bbox_coords = box_data[:4]
            cx, cy, w, h = bbox_coords
            
            # Get class probabilities
            class_probs = box_data[4:]
            class_id = np.argmax(class_probs)
            confidence = float(class_probs[class_id])
            
            # Filter by confidence
            if confidence < conf_threshold:
                continue
            
            # Convert from normalized center format to absolute corner format
            if is_normalized:
                # Normalized center format: (cx, cy, w, h) all normalized [0, 1]
                cx_abs = cx * input_width
                cy_abs = cy * input_height
                w_abs = w * input_width
                h_abs = h * input_height
            else:
                # Absolute center format
                cx_abs = cx
                cy_abs = cy
                w_abs = w
                h_abs = h
            
            # Convert center format to corner format
            x1 = cx_abs - w_abs / 2
            y1 = cy_abs - h_abs / 2
            x2 = cx_abs + w_abs / 2
            y2 = cy_abs + h_abs / 2
        
        # Remove padding and scale back to original image size
        x1 = (x1 - pad_x) / scale
        y1 = (y1 - pad_y) / scale
        x2 = (x2 - pad_x) / scale
        y2 = (y2 - pad_y) / scale
        
        # Ensure valid box
        if x2 <= x1 or y2 <= y1:
            continue
        
        # Clip to image bounds (we don't know original size here, so just ensure positive)
        x1 = max(0, x1)
        y1 = max(0, y1)
        
        detections.append({
            "bbox": [float(x1), float(y1), float(x2), float(y2)],
            "class_id": int(class_id),
            "confidence": confidence
        })
    
    # Apply Non-Maximum Suppression (even if model already applied it, this ensures consistency)
    detections = apply_nms(detections, iou_threshold)
    
    return detections


def apply_nms(detections: List[Dict], iou_threshold: float = 0.45) -> List[Dict]:
    """
    Apply Non-Maximum Suppression to remove overlapping boxes.
    
    Args:
        detections: List of detection dictionaries
        iou_threshold: IoU threshold for NMS
        
    Returns:
        Filtered list of detections
    """
    if len(detections) == 0:
        return detections
    
    # Sort by confidence (descending)
    detections = sorted(detections, key=lambda x: x["confidence"], reverse=True)
    
    # Get class names (COCO classes for YOLO)
    coco_classes = [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
        'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
        'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
        'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
        'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
        'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
        'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
        'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
        'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
        'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
        'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
        'toothbrush'
    ]
    
    # Add class names
    for det in detections:
        class_id = det["class_id"]
        if class_id < len(coco_classes):
            det["class_name"] = coco_classes[class_id]
        else:
            det["class_name"] = f"class_{class_id}"
    
    # Group by class
    class_groups = {}
    for det in detections:
        class_id = det["class_id"]
        if class_id not in class_groups:
            class_groups[class_id] = []
        class_groups[class_id].append(det)
    
    # Apply NMS per class
    filtered = []
    for class_id, class_dets in class_groups.items():
        boxes = np.array([det["bbox"] for det in class_dets])
        confidences = np.array([det["confidence"] for det in class_dets])
        
        # Use OpenCV NMS
        # Signature: NMSBoxes(boxes, scores, score_threshold, nms_threshold)
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(),
            confidences.tolist(),
            0.0,  # score_threshold (already filtered by confidence, so use 0.0)
            iou_threshold  # nms_threshold
        )
        
        if len(indices) > 0:
            indices = indices.flatten()
            for idx in indices:
                filtered.append(class_dets[idx])
    
    return filtered


def run_inference(session: ort.InferenceSession, input_name: str, 
                 image_path: str = "image.png") -> List[Dict]:
    """
    Run inference on an image using ONNX Runtime.
    
    Args:
        session: ONNX Runtime inference session
        input_name: Input tensor name
        image_path: Path to input image
        
    Returns:
        List of detection dictionaries
    """
    print(f"Running ONNX inference on {image_path}...")
    
    # Preprocess image
    preprocessed, original_img, scale, pad = preprocess_image(image_path, target_size=(640, 640))
    
    # Run inference
    outputs = session.run(None, {input_name: preprocessed})
    
    # Postprocess outputs
    detections = postprocess_outputs(outputs, scale, pad)
    
    print(f"Found {len(detections)} detections.")
    return detections, original_img


def draw_boxes(image: np.ndarray, detections: List[Dict], 
               output_path: str = "onnx_result.png"):
    """
    Draw bounding boxes and labels on image.
    
    Args:
        image: Input image (BGR format)
        detections: List of detection dictionaries
        output_path: Path to save output image
    """
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    for det in detections:
        bbox = det["bbox"]
        x1, y1, x2, y2 = map(int, bbox)
        class_name = det.get("class_name", f"class_{det['class_id']}")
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
    print("ONNX RUNTIME INFERENCE RESULTS")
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
        # Load ONNX model
        session, input_name, input_shape, output_names = load_onnx_model("yolo11n.onnx")
        
        # Run inference
        detections, original_img = run_inference(session, input_name, "image.png")
        
        # Log results
        log_results(detections)
        
        # Save visualization
        draw_boxes(original_img, detections, "onnx_result.png")
        
        # Save results to JSON for comparison
        with open("onnx_results.json", "w") as f:
            json.dump(detections, f, indent=2)
        
        print("ONNX inference completed successfully!")
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
