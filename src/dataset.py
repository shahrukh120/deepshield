import cv2
import torch
import numpy as np
from torch.utils.data import Dataset

class DualStreamDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None):
        """
        Args:
            file_paths (list): List of paths to image files.
            labels (list): List of integer labels (0 for Real, 1 for Fake).
            transform (callable, optional): PyTorch transforms for data augmentation.
        """
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = str(self.file_paths[idx])
        label = self.labels[idx]

        # 1. Read Image
        img = cv2.imread(img_path)
        if img is None:
            # Safety fallback: return the previous item if current is bad
            return self.__getitem__(idx - 1)
            
        # 2. Resize immediately to 224x224 (Standard for ViT)
        # This ensures dimensions are always even for DCT
        img = cv2.resize(img, (224, 224))

        # --- Stream 1: RGB (Spatial) ---
        # OpenCV is BGR, convert to RGB
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # --- Stream 2: Frequency (DCT) ---
        # Convert to Grayscale -> Float32 -> DCT -> Log Scale
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_float = np.float32(gray_img) / 255.0
        dct = cv2.dct(img_float)
        dct_log = np.log(np.abs(dct) + 1e-5)

        # Normalize DCT to be roughly between 0 and 1 (visual approximation)
        # This helps the neural network learn faster
        dct_norm = (dct_log - np.min(dct_log)) / (np.max(dct_log) - np.min(dct_log))
        
        # Expand dimensions to make it (H, W, 1) so it acts like an image channel
        dct_norm = np.expand_dims(dct_norm, axis=2)
        
        # 3. Apply Transforms (Convert to Tensor)
        if self.transform:
            # We apply the same transform to both if possible, 
            # but usually, we just convert to tensor here.
            rgb_tensor = self.transform(rgb_img)
            dct_tensor = self.transform(dct_norm)
        else:
            # Manual ToTensor conversion if no transform provided
            rgb_tensor = torch.from_numpy(rgb_img).permute(2, 0, 1).float() / 255.0
            dct_tensor = torch.from_numpy(dct_norm).permute(2, 0, 1).float()

        return rgb_tensor, dct_tensor, label