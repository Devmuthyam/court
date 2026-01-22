import torch
from torch.utils.data import Dataset
import cv2
import numpy as np
import pandas as pd
import os

class PickleballTrackNetDataset(Dataset):
    def __init__(self, data_root, input_height=288, input_width=512, seq_len=3):
        """
        Args:
            data_root (str): Path to the dataset root (e.g., 'dataset_raw/')
            input_height (int): Target height for the network (Downsampled)
            input_width (int): Target width for the network
            seq_len (int): Number of frames in a sequence (TrackNet uses 3)
        """
        self.data_root = data_root
        self.h = input_height
        self.w = input_width
        self.seq_len = seq_len
        
        # Load the Master CSV that contains paths to all frames and their labels
        # You will generate this CSV after labeling with CVAT
        self.label_csv_path = os.path.join(data_root, 'master_labels.csv')
        
        if not os.path.exists(self.label_csv_path):
             raise FileNotFoundError(f"Label file not found at {self.label_csv_path}")

        self.df = pd.read_csv(self.label_csv_path)
        
        # Valid indices are those where we can grab 'seq_len' previous frames
        self.valid_indices = self.df.index[self.df.index >= (self.seq_len - 1)].tolist()

    def _generate_heatmap(self, x, y, sigma=4):
        """
        Generates a 2D Gaussian heatmap centered at (x, y).
        Sigma controls the 'spread' - for Pickleball (larger than tennis), use 4-5.
        """
        xx, yy = np.meshgrid(np.arange(self.w), np.arange(self.h))
        # Calculate squared distance
        dist_sq = (xx - x)**2 + (yy - y)**2
        # Gaussian function
        heatmap = np.exp(-dist_sq / (2 * sigma**2))
        return heatmap

    def __getitem__(self, idx):
        # We need to retrieve a sequence of 3 frames ending at 'idx'
        # Frame indices: [idx-2, idx-1, idx]
        current_idx = self.valid_indices[idx]
        indices = range(current_idx - self.seq_len + 1, current_idx + 1)
        
        frames = []
        
        for i in indices:
            img_path = os.path.join(self.data_root, self.df.iloc[i]['image_path'])
            img = cv2.imread(img_path)
            
            if img is None:
                raise ValueError(f"Failed to load image: {img_path}")
                
            # Resize to network input size
            img = cv2.resize(img, (self.w, self.h))
            frames.append(img)

        # Concatenate along channel dimension
        # 3 frames * 3 channels (BGR) = 9 Channels Input
        input_tensor = np.concatenate(frames, axis=2)
        
        # Transpose to PyTorch format: (Channels, Height, Width) -> (9, 288, 512)
        input_tensor = input_tensor.transpose(2, 0, 1)
        
        # Normalize to [0, 1] range
        input_tensor = input_tensor.astype(np.float32) / 255.0

        # --- Label Handling ---
        # We only predict the heatmap for the LAST frame in the sequence (the target)
        row = self.df.iloc[current_idx]
        
        if row['visibility'] == 1:
            # Scale coordinates if the label was made on 1280x800 but we train on 512x288
            orig_w, orig_h = 1280, 800  # Adjust based on your recording
            scale_x = self.w / orig_w
            scale_y = self.h / orig_h
            
            gx = row['x'] * scale_x
            gy = row['y'] * scale_y
            
            gt_heatmap = self._generate_heatmap(gx, gy)
        else:
            # Ball is occluded or out of frame -> Blank Heatmap
            gt_heatmap = np.zeros((self.h, self.w), dtype=np.float32)

        # Return Tensors
        # Heatmap needs shape (1, H, W) for the loss function
        return torch.from_numpy(input_tensor), torch.from_numpy(gt_heatmap).unsqueeze(0)

    def __len__(self):
        return len(self.valid_indices)