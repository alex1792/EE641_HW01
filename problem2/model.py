import torch
import torch.nn as nn
import torch.nn.functional as F

class HeatmapNet(nn.Module):
    def __init__(self, num_keypoints=5, output_size=64, use_skip_connections=True):
        """
        Initialize the heatmap regression network.
        
        Args:
            num_keypoints: Number of keypoints to detect
            output_size: Size of output heatmaps (default: 64)
            use_skip_connections: Whether to use skip connections (default: True)
        """
        super().__init__()
        self.num_keypoints = num_keypoints
        self.output_size = output_size
        self.use_skip_connections = use_skip_connections
        
        # Encoder (downsampling path)
        """
        Conv1: Conv(1→32) → BN → ReLU → MaxPool (128→64)
        Conv2: Conv(32→64) → BN → ReLU → MaxPool (64→32)
        Conv3: Conv(64→128) → BN → ReLU → MaxPool (32→16)
        Conv4: Conv(128→256) → BN → ReLU → MaxPool (16→8)
        """
        # Input: [batch, 1, 128, 128]
        # Progressively downsample to extract features
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 128 -> 64
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 64 -> 32
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 32 -> 16
        )
        
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 16 -> 8
        )
        
        # Decoder (upsampling path)
        # Progressively upsample back to heatmap resolution
        # Output: [batch, num_keypoints, output_size, output_size]
        
        # Skip connections between encoder and decoder
        self.deconv4 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),  # 8 -> 16
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        
        if use_skip_connections:
            # With skip connections: input channels = 128 + 128 = 256
            self.deconv3 = nn.Sequential(
                nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2),  # 16 -> 32
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True)
            )
            
            # With skip connections: input channels = 64 + 64 = 128
            if output_size == 32:
                self.deconv2 = nn.Sequential(
                    nn.Conv2d(128, 32, kernel_size=3, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True)
                )
            elif output_size == 64:
                self.deconv2 = nn.Sequential(
                    nn.ConvTranspose2d(128, 32, kernel_size=2, stride=2),  # 32 -> 64
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True)
                )
            elif output_size == 128:
                self.deconv2 = nn.Sequential(
                    nn.ConvTranspose2d(128, 32, kernel_size=4, stride=4),  # 32 -> 128
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True)
                )
            else:
                self.deconv2 = nn.Sequential(
                    nn.ConvTranspose2d(128, 32, kernel_size=2, stride=2),  # 32 -> 64
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True)
                )
                self.adaptive_upsample = nn.AdaptiveAvgPool2d(output_size)
        else:
            # Without skip connections: input channels = 128
            self.deconv3 = nn.Sequential(
                nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),  # 16 -> 32
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True)
            )
            
            # Without skip connections: input channels = 64
            if output_size == 32:
                self.deconv2 = nn.Sequential(
                    nn.Conv2d(64, 32, kernel_size=3, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True)
                )
            elif output_size == 64:
                self.deconv2 = nn.Sequential(
                    nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),  # 32 -> 64
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True)
                )
            elif output_size == 128:
                self.deconv2 = nn.Sequential(
                    nn.ConvTranspose2d(64, 32, kernel_size=4, stride=4),  # 32 -> 128
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True)
                )
            else:
                self.deconv2 = nn.Sequential(
                    nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),  # 32 -> 64
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True)
                )
                self.adaptive_upsample = nn.AdaptiveAvgPool2d(output_size)
        
        self.final_conv = nn.Conv2d(32, num_keypoints, kernel_size=1)  # No activation
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape [batch, 1, 128, 128]
            
        Returns:
            heatmaps: Tensor of shape [batch, num_keypoints, output_size, output_size]
        """
        # Encoder forward pass
        e1 = self.conv1(x)  # [batch, 32, 64, 64]
        e2 = self.conv2(e1)  # [batch, 64, 32, 32]
        e3 = self.conv3(e2)  # [batch, 128, 16, 16]
        e4 = self.conv4(e3)  # [batch, 256, 8, 8]
        
        # Decoder forward pass
        d4 = self.deconv4(e4)  # [batch, 128, 16, 16]
        
        if self.use_skip_connections:
            # With skip connections
            d4 = torch.cat([d4, e3], dim=1)  # [batch, 256, 16, 16]
            d3 = self.deconv3(d4)  # [batch, 64, 32, 32]
            d3 = torch.cat([d3, e2], dim=1)  # [batch, 128, 32, 32]
        else:
            # Without skip connections
            d3 = self.deconv3(d4)  # [batch, 64, 32, 32]
        
        d2 = self.deconv2(d3)  # [batch, 32, output_size, output_size]
        
        # Apply adaptive upsampling if needed for non-standard sizes
        if hasattr(self, 'adaptive_upsample'):
            d2 = self.adaptive_upsample(d2)
        
        # Final output
        heatmaps = self.final_conv(d2)  # [batch, num_keypoints, output_size, output_size]
        
        return heatmaps

class RegressionNet(nn.Module):
    def __init__(self, num_keypoints=5):
        """
        Initialize the direct regression network.
        
        Args:
            num_keypoints: Number of keypoints to detect
        """
        super().__init__()
        self.num_keypoints = num_keypoints
        
        # Use same encoder architecture as HeatmapNet
        # But add global pooling and fully connected layers
        # Output: [batch, num_keypoints * 2]
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 128 -> 64
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 64 -> 32
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 32 -> 16
        )
        
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 16 -> 8
        )
        
        # Global Average Pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # Fully connected layers
        self.fc1 = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
        
        self.fc2 = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
        
        self.fc3 = nn.Sequential(
            nn.Linear(64, num_keypoints * 2),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape [batch, 1, 128, 128]
            
        Returns:
            coords: Tensor of shape [batch, num_keypoints * 2]
                   Values in range [0, 1] (normalized coordinates)
        """
        # Encoder forward pass
        e1 = self.conv1(x)  # [batch, 32, 64, 64]
        e2 = self.conv2(e1)  # [batch, 64, 32, 32]
        e3 = self.conv3(e2)  # [batch, 128, 16, 16]
        e4 = self.conv4(e3)  # [batch, 256, 8, 8]
        
        # Global average pooling
        pooled = self.global_avg_pool(e4)  # [batch, 256, 1, 1]
        pooled = pooled.view(pooled.size(0), -1)  # [batch, 256]
        
        # Fully connected layers
        fc1_out = self.fc1(pooled)  # [batch, 128]
        fc2_out = self.fc2(fc1_out)  # [batch, 64]
        coords = self.fc3(fc2_out)  # [batch, num_keypoints * 2]
        
        return coords