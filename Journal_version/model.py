import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention_fea(nn.Module):
    """Pool patch features at one magnification."""

    def __init__(self):
        super(Attention_fea, self).__init__()
        self.L = 512
        self.D = 512
        self.K = 1

        self.attention = nn.Sequential(
            nn.Linear(self.L, self.D),
            nn.Tanh(),
            nn.Linear(self.D, self.K)
        )

    def forward(self, x):
        H = x.squeeze(0)

        A = self.attention(H)
        A = torch.transpose(A, 1, 0)
        A = F.softmax(A, dim=1)

        M = torch.mm(A, H)

        return M


class Siamese_Net(nn.Module):
    """Project each pooled feature with the same weights."""

    def __init__(self):
        super(Siamese_Net, self).__init__()
        self.L = 512
        self.D = 64
        self.K = 1

        self.feature_extractor_part2 = nn.Sequential(
            nn.Linear(self.L, self.D),
            nn.ReLU(),
            nn.Dropout(p=0.5)
        )

    def forward(self, x):
        feature_small = self.feature_extractor_part2(x)
        return feature_small


class Attention_fea_2(nn.Module):
    """Pool the three scale-specific embeddings."""

    def __init__(self):
        super(Attention_fea_2, self).__init__()
        self.L = 64
        self.D = 64
        self.K = 1

        self.attention = nn.Sequential(
            nn.Linear(self.L, self.D),
            nn.Tanh(),
            nn.Linear(self.D, self.K)
        )

    def forward(self, x):
        H = x.squeeze(0)

        A = self.attention(H)
        A = torch.transpose(A, 1, 0)
        A = F.softmax(A, dim=1)

        M = torch.mm(A, H)

        return M


class ClinicalModulateAllFeatures(nn.Module):
    """Modulate the three scales and the cross-scale feature."""

    def __init__(self, clinical_dim=6, feat_dim=64, cross_scale_dim=64, dropout=0.3):
        super().__init__()

        self.feat_dim = feat_dim
        self.cross_scale_dim = cross_scale_dim
        self.clinical_dim = clinical_dim

        gate_input_dim = feat_dim * 3
        self.gate = nn.Sequential(
            nn.Linear(gate_input_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, clinical_dim * 4),
            nn.Sigmoid()
        )

        self.clinical_mlp = nn.Sequential(
            nn.Linear(clinical_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.ReLU()
        )

        fusion_input_dim = feat_dim * 3 + cross_scale_dim + 16
        self.post_fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.fusion_dim = 256

        self.last_gate_weights = None

    def forward(self, clinical_feat, fea_5x, fea_10x, fea_20x, shared_feature):
        scale_concat = torch.cat([fea_5x, fea_10x, fea_20x], dim=1)

        gate_weights = self.gate(scale_concat)

        # Columns: 5x, 10x, 20x and cross-scale.
        gate_weights = gate_weights.view(-1, self.clinical_dim, 4)
        self.last_gate_weights = gate_weights

        clinical_contrib_5x = (clinical_feat.unsqueeze(-1) * gate_weights[:, :, 0:1]).sum(dim=1)
        clinical_contrib_10x = (clinical_feat.unsqueeze(-1) * gate_weights[:, :, 1:2]).sum(dim=1)
        clinical_contrib_20x = (clinical_feat.unsqueeze(-1) * gate_weights[:, :, 2:3]).sum(dim=1)
        clinical_contrib_shared = (clinical_feat.unsqueeze(-1) * gate_weights[:, :, 3:4]).sum(dim=1)

        # Broadcast one weighted sum over each branch.
        fea_5x_enhanced = fea_5x + clinical_contrib_5x
        fea_10x_enhanced = fea_10x + clinical_contrib_10x
        fea_20x_enhanced = fea_20x + clinical_contrib_20x
        shared_enhanced = shared_feature + clinical_contrib_shared

        clinical_enhanced = self.clinical_mlp(clinical_feat)

        fused = torch.cat([
            fea_5x_enhanced,
            fea_10x_enhanced,
            fea_20x_enhanced,
            shared_enhanced,
            clinical_enhanced
        ], dim=1)

        fused = self.post_fusion(fused)  # 272 -> 256

        return fused

    def get_fusion_dim(self):
        return self.fusion_dim

    def get_attention_weights(self):
        if self.last_gate_weights is not None:
            return self.last_gate_weights.squeeze(0)
        return None


class Classifier_head(nn.Module):
    """Predict a binary outcome from a slide-level feature."""

    def __init__(self, input_dim, hidden_dims=[128, 64], dropout=0.3):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))

        self.classifier = nn.Sequential(*layers)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        logits = self.classifier(x)
        prob = self.sigmoid(logits)
        pred = (prob > 0.5).float()
        return prob, pred
