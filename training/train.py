import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# --- Path Setup ---
# Add the project root to path so we can import 'court' and 'models'
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from models.tracknet import TrackNetV2
from court.dataset import PickleballTrackNetDataset

# --- Configuration ---
BATCH_SIZE = 2
LEARNING_RATE = 1e-4
EPOCHS = 1
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train_dry_run():
    print(f"--- Starting Dry Run on {DEVICE} ---")

    # 1. Initialize Model
    print("[1/4] Initializing TrackNetV2...")
    model = TrackNetV2(input_channels=9, out_channels=1)
    model.to(DEVICE)
    print("      Model loaded successfully.")

    # 2. Mock Dataset (If real data is missing)
    # We will try to load the real dataset, if it fails, we mock the tensors for the test.
    try:
        print("[2/4] Attempting to load Dataset...")
        dataset = PickleballTrackNetDataset(data_root=os.path.join(project_root, 'dataset_raw'))
        if len(dataset) == 0:
            raise ValueError("Dataset Empty")
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        print(f"      Loaded {len(dataset)} samples.")
    except Exception as e:
        print(f"      Warning: Could not load real data ({e}). Switching to SYNTHETIC MODE.")
        # Create fake tensors: (Batch, 9, 288, 512)
        loader = [
            (torch.randn(BATCH_SIZE, 9, 288, 512), torch.randn(BATCH_SIZE, 1, 288, 512)) 
            for _ in range(5)
        ]

    # 3. Loss Function & Optimizer
    criterion = nn.MSELoss() # For heatmap regression
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4. Training Loop
    print("[3/4] Starting Training Loop...")
    model.train()
    
    for batch_idx, (inputs, targets) in enumerate(loader):
        # Move data to GPU
        inputs = inputs.to(DEVICE)
        targets = targets.to(DEVICE)

        # Zero gradients
        optimizer.zero_grad()

        # Forward Pass
        outputs = model(inputs)

        # Calculate Loss
        loss = criterion(outputs, targets)

        # Backward Pass
        loss.backward()
        optimizer.step()

        print(f"      Batch {batch_idx+1}: Loss = {loss.item():.6f}")

    print("[4/4] Dry Run Complete. System is ready for Real Data.")
    
    # Optional: Save a dummy weight file to prove write permissions
    save_path = os.path.join(project_root, 'models', 'weights', 'dry_run.pth')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"      Saved checkpoint to {save_path}")

if __name__ == "__main__":
    train_dry_run()