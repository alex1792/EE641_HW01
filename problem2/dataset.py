import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import json

class KeypointDataset(Dataset):
    def __init__(self, image_dir, annotation_file, output_type='heatmap', 
                 heatmap_size=64, sigma=2.0):
        """
        Initialize the keypoint dataset.
        
        Args:
            image_dir: Path to directory containing images
            annotation_file: Path to JSON annotations
            output_type: 'heatmap' or 'regression'
            heatmap_size: Size of output heatmaps (for heatmap mode)
            sigma: Gaussian sigma for heatmap generation
        """
        self.image_dir = image_dir
        self.output_type = output_type
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        # Load annotations
        with open(annotation_file, 'r') as f:
            self.annotations = json.load(f)['images']
    
    def generate_heatmap(self, keypoints, height, width):
        """
        Generate gaussian heatmaps for keypoints.
        
        Args:
            keypoints: Array of shape [num_keypoints, 2] in (x, y) format
            height, width: Dimensions of the heatmap
            
        Returns:
            heatmaps: Tensor of shape [num_keypoints, height, width]
        """
        # For each keypoint:
        # 1. Create 2D gaussian centered at keypoint location
        # 2. Handle boundary cases
        num_keypoints = len(keypoints)
        heatmaps = np.zeros((num_keypoints, height, width))
        
        for i, (x, y) in enumerate(keypoints):
            # Scale keypoint coordinates to heatmap size
            x_scaled = x * width / 128.0
            y_scaled = y * height / 128.0
            
            # Create coordinate grids
            x_coords = np.arange(width)
            y_coords = np.arange(height)
            X, Y = np.meshgrid(x_coords, y_coords)
            
            # Calculate gaussian
            gaussian = np.exp(-((X - x_scaled)**2 + (Y - y_scaled)**2) / (2 * self.sigma**2))
            
            # Handle boundary cases - ensure keypoint is within bounds
            if 0 <= x_scaled < width and 0 <= y_scaled < height:
                heatmaps[i] = gaussian
            else:
                # If keypoint is outside bounds, create a zero heatmap
                heatmaps[i] = np.zeros((height, width))
        
        return torch.tensor(heatmaps, dtype=torch.float32)
    
    def __getitem__(self, idx):
        """
        Return a sample from the dataset.
        
        Returns:
            image: Tensor of shape [1, 128, 128] (grayscale)
            If output_type == 'heatmap':
                targets: Tensor of shape [5, 64, 64] (5 heatmaps)
            If output_type == 'regression':
                targets: Tensor of shape [10] (x,y for 5 keypoints, normalized to [0,1])
        """
        # Get annotation data
        annotation = self.annotations[idx]
        filename = annotation['file_name']
        keypoints = np.array(annotation['keypoints'])  # Shape: [5, 2]
        
        # Load and preprocess image
        image_path = f"{self.image_dir}/{filename}"
        image = Image.open(image_path).convert('L')  # Convert to grayscale
        image = image.resize((128, 128))  # Ensure 128x128 size
        image = np.array(image, dtype=np.float32) / 255.0  # Normalize to [0, 1]
        image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)  # Add channel dimension
        
        if self.output_type == 'heatmap':
            # Generate heatmaps
            targets = self.generate_heatmap(keypoints, self.heatmap_size, self.heatmap_size)
        else:  # regression
            # Normalize keypoints to [0, 1] range
            targets = keypoints.flatten() / 128.0  # Shape: [10]
            targets = torch.tensor(targets, dtype=torch.float32)
        
        return image, targets
    
    def __len__(self):
        return len(self.annotations)