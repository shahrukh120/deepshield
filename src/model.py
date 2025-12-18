import torch
import torch.nn as nn
import timm

class DualStreamTransformer(nn.Module):
    def __init__(self, num_classes=2):
        super(DualStreamTransformer, self).__init__()
        
        # --- Stream 1: RGB (Spatial) ---
        # We use a pre-trained Vision Transformer (ViT-Tiny)
        # num_classes=0 removes the final classification layer, giving us the raw features
        self.rgb_backbone = timm.create_model('vit_tiny_patch16_224', pretrained=True, num_classes=0)
        
        # --- Stream 2: Frequency (Spectral) ---
        # We use another independent ViT-Tiny for the frequency domain
        self.freq_backbone = timm.create_model('vit_tiny_patch16_224', pretrained=True, num_classes=0)
        
        # Get the feature dimension (ViT-Tiny usually outputs 192 features)
        feature_dim = self.rgb_backbone.num_features
        
        # --- Fusion Layer ---
        # We concatenate RGB features + Freq features, so input is feature_dim * 2
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),  # Helps prevent overfitting
            nn.Linear(feature_dim * 2, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, rgb_images, freq_images):
        # 1. Process RGB Stream
        rgb_features = self.rgb_backbone(rgb_images)
        
        # 2. Process Frequency Stream
        # The DCT input is 1-channel (grayscale). ViT expects 3 channels.
        # We repeat the frequency map 3 times to make it compatible.
        freq_images_3c = freq_images.repeat(1, 3, 1, 1)
        freq_features = self.freq_backbone(freq_images_3c)
        
        # 3. Fuse (Concatenate)
        # Combine the two "brains" into one feature vector
        combined_features = torch.cat((rgb_features, freq_features), dim=1)
        
        # 4. Classify
        output = self.classifier(combined_features)
        
        return output