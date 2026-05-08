import torch
import torch.nn as nn
import torchvision.models as models

class BoneAgeModel(nn.Module):
    def __init__(self, backbone='mobilenetv2', pretrained=True, use_sex=True, sex_embedding_dim=16,
                 mean=0.0, std=1.0):
        super(BoneAgeModel, self).__init__()
        self.use_sex = use_sex
        self.sex_embedding_dim = sex_embedding_dim
        self.mean = mean  # 用于z-score归一
        self.std = std

        # 1. Backbone
        if backbone == 'mobilenetv2':
            base = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
            self.feature_extractor = base.features
            self.backbone_out = base.last_channel  # 1280
        elif backbone == 'resnet18':
            base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            self.feature_extractor = nn.Sequential(*list(base.children())[:-2])
            self.backbone_out = base.fc.in_features
        elif backbone == 'efficientnet_b0':
            base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
            self.feature_extractor = base.features
            self.backbone_out = base.classifier[1].in_features
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # 2. Sex Embedding
        if self.use_sex:
            self.sex_embedding = nn.Embedding(num_embeddings=2, embedding_dim=sex_embedding_dim)
            total_feat = self.backbone_out + sex_embedding_dim
        else:
            total_feat = self.backbone_out

        # 3. Attention Mechanism (Deeplasia-style: self-attention block)
        self.attention = nn.Sequential(
            nn.Linear(total_feat, total_feat),
            nn.ReLU(inplace=True),
            nn.Linear(total_feat, total_feat),
            nn.Sigmoid()
        )

        # 4. Region-specific branch（模拟分区注意力，可拓展为多区域输入）
        self.region_attention = nn.Sequential(
            nn.Linear(total_feat, total_feat // 2),
            nn.ReLU(inplace=True),
            nn.Linear(total_feat // 2, total_feat),
            nn.Sigmoid()
        )

        # 5. Output heads
        self.regressor = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(total_feat, 1)
        )
        self.sex_classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(total_feat, 2)
        )

    def forward(self, x, sex=None):
        x = self.feature_extractor(x)
        x = self.pool(x).view(x.size(0), -1)

        if self.use_sex:
            if sex is None:
                raise ValueError("Sex input is required when use_sex=True")
            sex_embed = self.sex_embedding(sex)
            x = torch.cat([x, sex_embed], dim=1)

        # Apply attention mechanisms
        attention_weights = self.attention(x)
        region_weights = self.region_attention(x)
        x = x * attention_weights * region_weights

        age_pred = self.regressor(x).squeeze(1)
        sex_pred = self.sex_classifier(x)

        # z-score反归一化处理（inference 阶段）
        age_pred = age_pred * self.std + self.mean

        return {
            'bone_age': age_pred,
            'sex_logits': sex_pred
        }

class EffB4Model(nn.Module):
    def __init__(self):
        super(EffB4Model, self).__init__()

        self.base = models.efficientnet_b4(weights=None)

        # Modify first layer to take grayscale
        # self.base.features[0][0] == nn.Conv2d(
        #     in_channels=1, #from 3 to 1
        #     out_channels=self.base.features[0][0].out_channels,
        #     kernel_size=self.base.features[0][0].kernel_size,
        #     stride=self.base.features[0][0].stride,
        #     padding=self.base.features[0][0].padding,
        #     bias=False
        # )

        self.base.classifier = nn.Identity() #remove final classifier
        num_features = self.base.classifier.in_features if hasattr(self.base.classifier, 'in_features') else 1792 #from above line, will default to 1792

        # Fully connected layer with 32 neurons for gender
        self.gender_fc = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU()
        )
        # Fully connected layer
        self.fc_combined = nn.Sequential(
            nn.Linear(num_features + 32, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1)  # Output: bone age (1 neuron)
        )

    def forward(self, image, gender):
        # image: [B, C, H, W] (1 channel for grayscale, 3 for rgb)
        features = self.base.features(image) # shape: [B, C, H, W]
        pooled = features.mean(dim=[2,3]) # shape: [B, C]

        gender = gender.view(-1,1).float()
        gender_repr = self.gender_fc(gender)

        combined = torch.cat((pooled, gender_repr), dim=1)
        output = self.fc_combined(combined)
        return output