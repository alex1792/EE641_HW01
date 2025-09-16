import torch
import torch.nn as nn

class MultiScaleDetector(nn.Module):
    def __init__(self, num_classes=3, num_anchors=3):
        """
        Initialize the multi-scale detector.
        
        Args:
            num_classes: Number of object classes (not including background)
            num_anchors: Number of anchors per spatial location
        """
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        
        # Feature extraction backbone
        # Extract features at 3 different scales
        # Block 1 (Stem): Conv(3→32, stride=1) → BN → ReLU → Conv(32→64, stride=2) → BN → ReLU [224→112]
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # Block 2: Conv(64→128, stride=2) → BN → ReLU [112→56] → Output as Scale 1
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # Block 3: Conv(128→256, stride=2) → BN → ReLU [56→28] → Output as Scale 2
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        # Block 4: Conv(256→512, stride=2) → BN → ReLU [28→14] → Output as Scale 3
        self.block4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        
        
        # Detection heads for each scale
        # Each head outputs: [batch, num_anchors * (4 + 1 + num_classes), H, W]
        # scale 1
        self.head1_conv = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.head1_out = nn.Conv2d(128, num_anchors * (5 + num_classes), kernel_size=1, padding=0)

        # scale 2
        self.head2_conv = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.head2_out = nn.Conv2d(256, num_anchors * (5 + num_classes), kernel_size=1, padding=0)

        # scale 3
        self.head3_conv = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1)
        self.head3_out = nn.Conv2d(512, num_anchors * (5 + num_classes), kernel_size=1, padding=0)
        
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape [batch, 3, 224, 224]
            
        Returns:
            List of 3 tensors (one per scale), each containing predictions
            Shape: [batch, num_anchors * (5 + num_classes), H, W]
            where 5 = 4 bbox coords + 1 objectness score
        """
        
        # block 1 (stem)
        x = self.stem(x)

        # block 2 (scale 1)
        scale1_features = self.block2(x)

        # block 3 (scale 2)
        scale2_features = self.block3(scale1_features)

        # block 4 (scale 3)
        scale3_features = self.block4(scale2_features)

        # detection heads
        scale1_output = self.head1_conv(scale1_features)
        scale1_output = self.head1_out(scale1_output)

        scale2_output = self.head2_conv(scale2_features)
        scale2_output = self.head2_out(scale2_output)

        scale3_output = self.head3_conv(scale3_features)
        scale3_output = self.head3_out(scale3_output)

        return [scale1_output, scale2_output, scale3_output]
        