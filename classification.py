import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv, global_mean_pool
from typing import Dict


class ClassificationGCN(torch.nn.Module):
    """GCN分类模型（支持边特征）"""

    def __init__(self, in_channels=20, hidden_channels=128, edge_channels=6, global_feat_dim=8, dropout=0.3):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.edge_channels = edge_channels  # 边特征维度（新增）
        self.global_feat_dim = global_feat_dim
        self.dropout_rate = dropout

        # 图卷积层（支持边特征）
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.conv3 = GCNConv(hidden_channels, hidden_channels)

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels + global_feat_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, data) -> Dict[str, torch.Tensor]:
        """前向传播（使用边特征）"""
        x, edge_index, edge_attr, batch, global_feat = (
            data.x, data.edge_index, data.edge_attr, data.batch, data.global_feat
        )

        # 图卷积（GCN虽不直接使用edge_attr，但预留接口便于扩展为GAT等模型）
        x = F.relu(self.conv1(x, edge_index, edge_weight=edge_attr[:, 0]))  # 示例：用键类型作为权重
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = F.relu(self.conv2(x, edge_index, edge_weight=edge_attr[:, 0]))
        x = F.relu(self.conv3(x, edge_index, edge_weight=edge_attr[:, 0]))

        # 全局池化
        x = global_mean_pool(x, batch)

        # 拼接图特征与全局特征
        x = torch.cat([x, global_feat], dim=1)

        # 分类预测
        classification_output = self.classifier(x)
        return {
            'logits': classification_output,
            'prediction': (classification_output >= 0.5).float()
        }

    def predict(self, data):
        """预测接口"""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(data)
            return {
                'probability': outputs['logits'].item(),
                'has_wavelength': bool(outputs['prediction'].item())
            }


def create_classification_model(in_channels=20, hidden_channels=128, edge_channels=6, global_feat_dim=8, dropout=0.4):
    return ClassificationGCN(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        edge_channels=edge_channels,  # 新增参数
        global_feat_dim=global_feat_dim,
        dropout=dropout
    )