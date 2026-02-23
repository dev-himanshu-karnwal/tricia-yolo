# YOLO PyTorch to ONNX Inference Pipeline

Production-ready end-to-end pipeline for running YOLO inference with PyTorch and ONNX Runtime, with comparison capabilities.

## 📋 Overview

This project provides:
1. **PyTorch Inference**: Run YOLO inference using the original PyTorch model
2. **ONNX Conversion**: Convert PyTorch model to ONNX format
3. **ONNX Runtime Inference**: Run inference using ONNX Runtime (independent of PyTorch)
4. **Result Comparison**: Compare PyTorch vs ONNX predictions using IoU metric

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Virtual environment (recommended)

### Step 1: Setup Environment

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Prepare Input Files

Ensure you have the following files in the project directory:
- `yolo11n.pt` - YOLO PyTorch model file
- `image.png` - Test image for inference

### Step 3: Run All Steps (Recommended)

Run the complete pipeline in one command:

```bash
python run_all.py
```

This will execute all steps sequentially:
1. PyTorch inference
2. ONNX conversion
3. ONNX inference
4. Result comparison

### Alternative: Run Steps Individually

If you prefer to run steps individually:

**Step 3a: Run PyTorch Inference**

```bash
python pytorch_inference.py
```

**Outputs:**
- `pytorch_result.png` - Visualized results with bounding boxes
- `pytorch_results.json` - Structured detection results

**Step 3b: Convert to ONNX**

```bash
python convert_to_onnx.py
```

**Outputs:**
- `yolo11n.onnx` - Converted ONNX model
- Console validation output

**Step 3c: Run ONNX Inference**

```bash
python onnx_inference.py
```

**Outputs:**
- `onnx_result.png` - Visualized results with bounding boxes
- `onnx_results.json` - Structured detection results

**Step 3d: Compare Results (Optional)**

```bash
python compare_results.py
```

**Outputs:**
- `comparison_results.json` - Detailed comparison metrics
- Console output with IoU statistics and analysis

## 📁 Project Structure

```
.
├── requirements.txt           # Python dependencies
├── pytorch_inference.py       # PyTorch inference script
├── convert_to_onnx.py         # ONNX conversion script
├── onnx_inference.py          # ONNX Runtime inference script
├── compare_results.py         # Comparison and IoU analysis
├── run_all.py                 # Master script to run all steps
├── README.md                  # This file
│
├── yolo11n.pt                 # Input: PyTorch model (required)
├── image.png                  # Input: Test image (required)
│
├── yolo11n.onnx               # Output: ONNX model (generated)
├── pytorch_result.png         # Output: PyTorch visualization
├── onnx_result.png            # Output: ONNX visualization
├── pytorch_results.json       # Output: PyTorch results
├── onnx_results.json          # Output: ONNX results
└── comparison_results.json    # Output: Comparison analysis
```

## 🔧 Script Details

### `pytorch_inference.py`

- Loads YOLO model using Ultralytics
- Runs inference on input image
- Extracts bounding boxes, classes, and confidences
- Saves visualization and JSON results
- **No hard-coded values** - all configurable

### `convert_to_onnx.py`

- Converts PyTorch model to ONNX format
- Validates ONNX model structure
- Runs dummy forward pass to verify correctness
- Supports dynamic axes for flexible input sizes
- Uses ONNX opset 12 for compatibility

### `onnx_inference.py`

- Loads ONNX model using ONNX Runtime
- Preprocesses image identically to PyTorch pipeline
- Runs inference independently (no PyTorch dependency)
- Postprocesses outputs with NMS
- Saves visualization and JSON results

### `compare_results.py`

- Matches detections between PyTorch and ONNX results
- Calculates IoU for matched pairs
- Provides statistics: mean, median, max, min IoU
- Analyzes discrepancies and provides explanations
- Groups detections by class for detailed analysis

## 📊 Expected Output Format

### Detection JSON Format

```json
[
  {
    "bbox": [x1, y1, x2, y2],
    "class_id": 0,
    "class_name": "person",
    "confidence": 0.95
  }
]
```

### Comparison JSON Format

```json
{
  "pytorch_detections": 5,
  "onnx_detections": 5,
  "matched_detections": 5,
  "iou_statistics": {
    "mean": 0.95,
    "median": 0.96,
    "max": 0.99,
    "min": 0.91,
    "std": 0.02
  }
}
```

## 🐛 Troubleshooting

### Model File Not Found
- Ensure `yolo11n.pt` exists in the project directory
- Check file permissions

### Image File Not Found
- Ensure `image.png` exists in the project directory
- Verify image format is supported (PNG, JPG, etc.)

### ONNX Conversion Fails
- Check PyTorch and Ultralytics versions compatibility
- Ensure model file is valid
- Check console output for specific error messages

### Inference Differences
- Small differences (<5% IoU) are normal due to numerical precision
- Larger differences may indicate preprocessing/postprocessing mismatches
- Check `compare_results.py` output for detailed analysis

### CUDA/GPU Issues
- All scripts default to CPU execution for compatibility
- If you have CUDA available, modify device settings in scripts

## 🔍 Code Quality Features

- ✅ Modular functions (load_model, run_inference, draw_boxes, etc.)
- ✅ No magic numbers (all configurable)
- ✅ Explicit error handling (fail loudly)
- ✅ Comprehensive comments
- ✅ Type hints for clarity
- ✅ Structured logging output
- ✅ JSON serialization for results

## 📝 Notes

- **Preprocessing**: Both pipelines use identical preprocessing (letterbox resize, normalization)
- **Postprocessing**: NMS is applied in both pipelines with configurable thresholds
- **Compatibility**: Code works on CPU (CUDA optional)
- **Dependencies**: All dependencies listed in `requirements.txt` with versions

## 🎯 Success Criteria

When run in a clean environment:
- ✅ Executes without modification
- ✅ Produces two result images (`pytorch_result.png`, `onnx_result.png`)
- ✅ Produces comparable predictions (IoU > 0.9 typically)
- ✅ ONNX inference works independently of PyTorch

## 📄 License

This code is provided as-is for production use.
