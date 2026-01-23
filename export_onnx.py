import torch
import torch.onnx
import os
import sys
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.tracknet import TrackNetV2

# --- Configuration ---
ONNX_PATH = 'models/weights/tracknet.onnx'
INPUT_SHAPE = (1, 9, 288, 512)

def export_heavy():
    print(f"--- Diagnostic Info ---")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"Numpy Version: {np.__version__}")
    print(f"Targeting Opset: 12 (Compromise candidate)")
    
    # 1. Initialize Model
    print("[1/3] Initializing TrackNetV2...")
    model = TrackNetV2(input_channels=9, out_channels=1)
    model.eval()
    
    # 2. Dummy Input
    dummy_input = torch.randn(INPUT_SHAPE)

    # 3. Export
    print(f"[2/3] Exporting to {ONNX_PATH}...")
    
    os.makedirs(os.path.dirname(ONNX_PATH), exist_ok=True)
    
    try:
        torch.onnx.export(
            model, 
            dummy_input, 
            ONNX_PATH,
            export_params=True,
            opset_version=12,          # CHANGED: 11 -> 12 to fix Int64 crash
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
        )
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Export Failed: {e}")
        return

    # 4. Size Verification
    if not os.path.exists(ONNX_PATH):
        print("[ERROR] File was not created.")
        return

    size_bytes = os.path.getsize(ONNX_PATH)
    size_mb = size_bytes / (1024 * 1024)
    print(f"[3/3] Export Complete. File Size: {size_mb:.2f} MB")
    
    if size_mb < 10:
        print("\n[SCREAMING ALARM] ⚠️ FILE IS TOO SMALL! ⚠️")
    else:
        print("\n[SUCCESS] File size looks correct. Ready for Compilation.")

if __name__ == "__main__":
    export_heavy()