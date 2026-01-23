import torch
import torch.onnx
from models.tracknet import TrackNetV2
import os

# --- Configuration ---
MODEL_PATH = 'models/weights/dry_run.pth'  # The weights you just trained
ONNX_PATH = 'models/weights/tracknet.onnx'
INPUT_SHAPE = (1, 9, 288, 512)  # (Batch, Channels, Height, Width)

def export():
    print(f"Loading checkpoint from {MODEL_PATH}...")
    
    # 1. Initialize Model
    model = TrackNetV2(input_channels=9, out_channels=1)
    
    # 2. Load Weights
    # map_location='cpu' ensures it works even if you haven't fixed the CUDA issue yet
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    except FileNotFoundError:
        print("Error: Checkpoint not found. Did the training finish?")
        return

    model.eval() 

    # 3. Create Dummy Input
    # This helps ONNX understand the shape of data flowing through the network
    dummy_input = torch.randn(INPUT_SHAPE)

    print(f"Exporting to {ONNX_PATH}...")
    
    # 4. Export
    torch.onnx.export(
        model, 
        dummy_input, 
        ONNX_PATH,
        export_params=True,
        opset_version=11,          # Opset 11 is stable for DeepStream
        do_constant_folding=True,
        input_names=['input'],     # Important for DeepStream config
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print("Success! ONNX model generated.")
    print(f"Size: {os.path.getsize(ONNX_PATH) / 1024 / 1024:.2f} MB")

if __name__ == "__main__":
    export()