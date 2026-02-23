#!/usr/bin/env python3
"""
Master Script - Run all inference steps in sequence
Executes: PyTorch inference -> ONNX conversion -> ONNX inference -> Comparison
"""

import sys
import subprocess
from pathlib import Path


def run_script(script_name: str, description: str) -> bool:
    """
    Run a Python script and check for errors.
    
    Args:
        script_name: Name of the script to run
        description: Description of what the script does
        
    Returns:
        True if successful, False otherwise
    """
    print("\n" + "="*70)
    print(f"STEP: {description}")
    print("="*70)
    
    if not Path(script_name).exists():
        print(f"ERROR: Script not found: {script_name}")
        return False
    
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False  # Show output in real-time
        )
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed with exit code {e.returncode}")
        return False
    except Exception as e:
        print(f"✗ Error running {script_name}: {e}")
        return False


def check_prerequisites() -> bool:
    """Check if required input files exist."""
    print("\n" + "="*70)
    print("CHECKING PREREQUISITES")
    print("="*70)
    
    required_files = ["yolo11n.pt", "image.png"]
    missing_files = []
    
    for file in required_files:
        if Path(file).exists():
            print(f"✓ Found: {file}")
        else:
            print(f"✗ Missing: {file}")
            missing_files.append(file)
    
    if missing_files:
        print(f"\nERROR: Missing required files: {', '.join(missing_files)}")
        return False
    
    print("\n✓ All prerequisites met")
    return True


def main():
    """Main execution function."""
    print("\n" + "="*70)
    print("YOLO PyTorch to ONNX Inference Pipeline")
    print("="*70)
    
    # Check prerequisites
    if not check_prerequisites():
        print("\nPlease ensure all required files are present before running.")
        sys.exit(1)
    
    # Define execution steps
    steps = [
        ("pytorch_inference.py", "PyTorch Inference"),
        ("convert_to_onnx.py", "ONNX Conversion"),
        ("onnx_inference.py", "ONNX Runtime Inference"),
        ("compare_results.py", "Result Comparison")
    ]
    
    # Execute each step
    for script, description in steps:
        success = run_script(script, description)
        if not success:
            print(f"\nPipeline stopped at: {description}")
            print("Please fix the error and try again.")
            sys.exit(1)
    
    # Summary
    print("\n" + "="*70)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("="*70)
    print("\nGenerated files:")
    output_files = [
        "pytorch_result.png",
        "onnx_result.png",
        "yolo11n.onnx",
        "pytorch_results.json",
        "onnx_results.json",
        "comparison_results.json"
    ]
    
    for file in output_files:
        if Path(file).exists():
            print(f"  ✓ {file}")
        else:
            print(f"  ⚠ {file} (not found)")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
