import torch
import torch.nn as nn
from torchvision.models import vgg16_bn, VGG16_BN_Weights

class TrackNetV2(nn.Module):
    def __init__(self, input_channels=9, out_channels=1):
        """
        TrackNetV2: A VGG16-based U-Net for small object tracking.
        Args:
            input_channels (int): 9 for 3 consecutive RGB frames (3x3). 
                                  3 for 3 consecutive Grayscale frames.
            out_channels (int): 1 for a single Gaussian Heatmap.
        """
        super(TrackNetV2, self).__init__()
        
        # Load VGG16 with Batch Normalization
        # We use pre-trained weights to speed up convergence (Transfer Learning)
        vgg = vgg16_bn(weights=VGG16_BN_Weights.DEFAULT)
        features = list(vgg.features.children())

        # --- Encoder (Downsampling) ---
        
        # Layer 1 (Conv1_1, Conv1_2)
        # We must modify the first layer to accept 'input_channels' instead of 3
        self.conv1 = nn.Sequential(*features[:6])
        self.conv1[0] = nn.Conv2d(input_channels, 64, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Layer 2 (Conv2_1, Conv2_2)
        self.conv2 = nn.Sequential(*features[7:13])
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Layer 3 (Conv3_1, Conv3_2, Conv3_3)
        self.conv3 = nn.Sequential(*features[14:23])
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck (Conv4_1 ... Conv4_3) - We stop VGG here for the U-Net bottom
        self.conv4 = nn.Sequential(*features[24:33])
        # We do not use the 4th/5th pooling layers to preserve some spatial resolution
        # or we can follow standard U-Net and pool, then upsample.
        # TrackNetV2 paper typically keeps it simpler. Let's stick to VGG structure.
        
        # --- Decoder (Upsampling) ---
        # We need to upsample back to the input resolution (Width x Height)
        
        self.upsample4 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.decoder4 = nn.Sequential(
            nn.Conv2d(512 + 256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        self.upsample3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.decoder3 = nn.Sequential(
            nn.Conv2d(256 + 128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.upsample2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.decoder2 = nn.Sequential(
            nn.Conv2d(128 + 64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # Final Prediction Layer (1x1 Conv)
        self.final = nn.Conv2d(64, out_channels, kernel_size=1)
        # Sigmoid? No, usually Linear for regression or Sigmoid for heatmap probability.
        # TrackNet uses values 0-1 (Gaussian), so Sigmoid is safer to force range.
        self.sigmoid = nn.Sigmoid()

        self._initialize_weights()

    def forward(self, x):
        # Encoder
        c1 = self.conv1(x)       # 64 channels
        p1 = self.pool1(c1)
        
        c2 = self.conv2(p1)      # 128 channels
        p2 = self.pool2(c2)
        
        c3 = self.conv3(p2)      # 256 channels
        p3 = self.pool3(c3)
        
        c4 = self.conv4(p3)      # 512 channels
        
        # Decoder (with Skip Connections)
        u4 = self.upsample4(c4)
        # Check shapes for concatenation (sometimes VGG pooling causes off-by-1 size)
        # We assume input is multiple of 8 (e.g. 512x288) to avoid size mismatch
        
        # Skip connection from c3
        d4 = torch.cat([u4, c3], dim=1)
        d4 = self.decoder4(d4)

        u3 = self.upsample3(d4)
        d3 = torch.cat([u3, c2], dim=1)
        d3 = self.decoder3(d3)

        u2 = self.upsample2(d3)
        d2 = torch.cat([u2, c1], dim=1)
        d2 = self.decoder2(d2)

        out = self.final(d2)
        out = self.sigmoid(out)
        
        return out

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)