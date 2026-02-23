#!/usr/bin/env python3
"""
ONNX Conversion Script
Converts PyTorch YOLO model (yolo11n.pt) to ONNX format (yolo11n.onnx)
"""

import onnx
import torch
from pathlib import Path
from typing import Tuple
from ultralytics import YOLO
import numpy as np


def convert_to_onnx(model_path: str = "yolo11n.pt", output_path: str = "yolo11n.onnx", 
                    input_size: Tuple[int, int] = (640, 640), dynamic: bool = True):
    """
    Convert YOLO PyTorch model to ONNX format.
    
    Args:
        model_path: Path to input .pt model file
        output_path: Path to save ONNX model
        input_size: Input image size (height, width)
        dynamic: Enable dynamic axes for batch and image dimensions
    """
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    print(f"Loading PyTorch model from {model_path}...")
    model = YOLO(model_path)
    model.to('cpu')
    model.eval()
    
    print(f"Converting to ONNX format...")
    print(f"Input size: {input_size}")
    print(f"Dynamic axes: {dynamic}")
    
    # Export to ONNX using Ultralytics built-in method
    # This handles the conversion properly
    success = model.export(
        format='onnx',
        imgsz=input_size,
        dynamic=dynamic,
        simplify=True,
        opset=12  # ONNX opset version
    )
    
    # Ultralytics saves with a specific naming convention
    # Find the generated ONNX file
    model_dir = Path(model_path).parent
    onnx_files = list(model_dir.glob("*.onnx"))
    
    if not onnx_files:
        raise RuntimeError("ONNX export failed - no output file generated")
    
    # Get the most recently created ONNX file
    generated_onnx = max(onnx_files, key=lambda p: p.stat().st_mtime)
    
    # Rename to desired output name if different
    if generated_onnx.name != Path(output_path).name:
        import shutil
        shutil.move(str(generated_onnx), output_path)
        print(f"Renamed {generated_onnx} to {output_path}")
    
    print(f"ONNX model saved to {output_path}")
    return output_path


def validate_onnx(onnx_path: str, input_size: Tuple[int, int] = (640, 640)):
    """
    Validate ONNX model by loading it and running a dummy forward pass.
    
    Args:
        onnx_path: Path to ONNX model file
        input_size: Input image size (height, width)
    """
    if not Path(onnx_path).exists():
        raise FileNotFoundError(f"ONNX file not found: {onnx_path}")
    
    print(f"\nValidating ONNX model: {onnx_path}")
    
    # Load and check ONNX model
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX model structure is valid")
    
    # Check input/output shapes
    print("\nModel inputs:")
    for inp in onnx_model.graph.input:
        shape = [dim.dim_value if dim.dim_value > 0 else 'dynamic' 
                for dim in inp.type.tensor_type.shape.dim]
        print(f"  {inp.name}: {shape}")
    
    print("\nModel outputs:")
    for out in onnx_model.graph.output:
        shape = [dim.dim_value if dim.dim_value > 0 else 'dynamic' 
                for dim in out.type.tensor_type.shape.dim]
        print(f"  {out.name}: {shape}")
    
    # Test with ONNX Runtime
    try:
        import onnxruntime as ort
        
        # Create dummy input
        dummy_input = np.random.randn(1, 3, input_size[0], input_size[1]).astype(np.float32)
        
        # Create inference session
        session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        
        # Get input/output names
        input_name = session.get_inputs()[0].name
        
        # Run inference
        outputs = session.run(None, {input_name: dummy_input})
        
        print(f"\n✓ Dummy forward pass successful")
        print(f"  Output shape: {outputs[0].shape}")
        
    except Exception as e:
        print(f"⚠ Warning: Could not run dummy inference: {e}")
        raise
    
    print("\n✓ ONNX model validation complete")


def main():
    """Main execution function."""
    try:
        # Convert to ONNX
        onnx_path = convert_to_onnx(
            model_path="yolo11n.pt",
            output_path="yolo11n.onnx",
            input_size=(640, 640),
            dynamic=True
        )
        
        # Validate ONNX model
        validate_onnx(onnx_path, input_size=(640, 640))
        
        print("\n" + "="*60)
        print("ONNX CONVERSION COMPLETED SUCCESSFULLY")
        print("="*60)
        
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
