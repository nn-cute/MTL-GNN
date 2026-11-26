import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, global_max_pool, global_mean_pool
from typing import Dict, Tuple, Optional
import numpy as np


class DualRepresentationModel(torch.nn.Module):
    """基于双重表示学习的荧光波长预测模型（优化训练策略）"""

    def __init__(self, in_channels=20, hidden_channels=192, edge_channels=6,
                 global_feat_dim=8, dropout=0.2, embed_dim=128, heads=8,
                 loss_type='mse', task_weights: Optional[Tuple[float, float]] = (1.0, 1.0)):
        super().__init__()
        self.dropout_rate = dropout
        self.hidden_channels = hidden_channels
        self.embed_dim = embed_dim
        self.heads = heads
        self.loss_type = loss_type  # 支持'mse'或'huber'
        self.task_weights = task_weights  # 任务权重（吸收，发射）

        # 1. 分子图编码器（依赖edge_index定义原子连接关系）
        self.gat_conv1 = GATConv(
            in_channels, hidden_channels // 4,
            heads=heads,
            dropout=dropout,
            edge_dim=edge_channels
        )
        self.gat_conv2 = GATConv(
            hidden_channels // 4 * heads, hidden_channels // 2,
            heads=heads,
            dropout=dropout,
            edge_dim=edge_channels
        )
        self.gat_conv3 = GATConv(
            hidden_channels // 2 * heads, hidden_channels,
            heads=1,
            dropout=dropout,
            edge_dim=edge_channels
        )

        # 分子图特征投影层
        self.mol_projection = nn.Sequential(
            nn.Linear(hidden_channels, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.Tanh()
        )

        # 2. 全局特征编码器
        self.global_encoder = nn.Sequential(
            nn.Linear(global_feat_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.Tanh()
        )

        # 3. 边特征编码器（改进：使用线性投影而非padding）
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_channels, embed_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 4, embed_dim),  # 直接投影到embed_dim，避免padding
            nn.Tanh()
        )

        # 4. 特征融合注意力机制
        self.fusion_attention = nn.MultiheadAttention(embed_dim, num_heads=4, dropout=dropout)

        # 5. 双重表示学习 - 任务私有头
        self.excitation_private = self._create_private_head(embed_dim)
        self.emission_private = self._create_private_head(embed_dim)

        # 6. 共享特征提取器
        self.shared_encoder = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Tanh()
        )

    def _create_private_head(self, input_dim):
        """创建任务特定的私有特征提取头"""
        return nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(input_dim // 2, input_dim // 4),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate * 0.5),
            nn.Linear(input_dim // 4, 1)
        )

    def forward(self, data) -> Dict[str, torch.Tensor]:
        """前向传播：显式使用edge_index定义图结构"""
        x, edge_index, edge_attr, batch, global_feat = (
            data.x, data.edge_index, data.edge_attr, data.batch, data.global_feat
        )

        # 1. 分子图特征提取
        x_graph = F.elu(self.gat_conv1(x, edge_index, edge_attr=edge_attr))
        x_graph = F.dropout(x_graph, p=self.dropout_rate, training=self.training)
        x_graph = F.elu(self.gat_conv2(x_graph, edge_index, edge_attr=edge_attr))
        x_graph = F.dropout(x_graph, p=self.dropout_rate, training=self.training)
        x_graph = F.elu(self.gat_conv3(x_graph, edge_index, edge_attr=edge_attr))

        graph_embedding = global_max_pool(x_graph, batch)
        graph_embedding = self.mol_projection(graph_embedding)

        # 2. 全局特征编码
        global_embedding = self.global_encoder(global_feat.squeeze(1))

        # 3. 边特征编码（改进：直接投影到目标维度）
        if edge_attr.numel() > 0:
            edge_batch = batch[edge_index[0]]
            edge_graph_embedding = global_mean_pool(edge_attr, edge_batch)
            edge_embedding = self.edge_encoder(edge_graph_embedding)  # 输出维度=embed_dim
        else:
            edge_embedding = torch.zeros(
                batch.max().item() + 1, self.embed_dim,
                device=x.device
            )

        # 4. 多特征融合
        features = torch.stack([graph_embedding, global_embedding, edge_embedding], dim=1)
        fused_features, _ = self.fusion_attention(features, features, features)
        fused_features = fused_features.mean(dim=1)

        # 5. 共享特征提取
        shared_representation = self.shared_encoder(
            torch.cat([graph_embedding, global_embedding, edge_embedding], dim=1)
        )

        # 6. 双重表示预测
        excitation_pred = self.excitation_private(shared_representation)
        emission_pred = self.emission_private(shared_representation)

        return {
            'excitation_prediction': excitation_pred,
            'emission_prediction': emission_pred,
            'shared_representation': shared_representation,
            'graph_embedding': graph_embedding,
            'global_embedding': global_embedding
        }

    def compute_loss(self, predictions, targets):
        """计算损失（支持MSE和Huber对比）"""
        exc_pred = predictions['excitation_prediction']
        emi_pred = predictions['emission_prediction']
        exc_true = targets[:, 0].unsqueeze(1)
        emi_true = targets[:, 1].unsqueeze(1)

        # 根据配置选择损失函数
        if self.loss_type == 'huber':
            loss_exc = F.huber_loss(exc_pred, exc_true, delta=1.0)
            loss_emi = F.huber_loss(emi_pred, emi_true, delta=1.0)
        else:  # mse
            loss_exc = F.mse_loss(exc_pred, exc_true)
            loss_emi = F.mse_loss(emi_pred, emi_true)

        # 应用任务权重
        total_loss = self.task_weights[0] * loss_exc + self.task_weights[1] * loss_emi
        return total_loss, (loss_exc.item(), loss_emi.item())


class AdaboostEnsemble:
    """Adaboost集成学习框架（适配优化后的模型）"""

    def __init__(self, base_model_class, config, n_estimators=5):
        self.base_model_class = base_model_class
        self.config = config
        self.n_estimators = n_estimators
        self.estimators = []
        self.estimator_weights = []

    def compute_adaboost_weights(self, predictions, targets, current_weights):
        errors = torch.abs(predictions - targets)
        error_mask = errors > torch.median(errors)
        error_rate = (error_mask.float() * current_weights).sum() / current_weights.sum()

        if error_rate >= 0.5:
            return None, None

        alpha = 0.5 * torch.log((1 - error_rate) / error_rate)
        new_weights = current_weights * torch.exp(alpha * error_mask.float())
        return new_weights / new_weights.sum(), alpha

    def predict(self, data_loader):
        all_exc_preds, all_emi_preds = [], []

        for batch in data_loader:
            batch = batch.to(self.config.device)
            batch_exc, batch_emi = [], []

            for estimator, weight in zip(self.estimators, self.estimator_weights):
                with torch.no_grad():
                    output = estimator(batch)
                    batch_exc.append(output['excitation_prediction'] * weight)
                    batch_emi.append(output['emission_prediction'] * weight)

            ensemble_exc = torch.sum(torch.stack(batch_exc), dim=0) / sum(self.estimator_weights)
            ensemble_emi = torch.sum(torch.stack(batch_emi), dim=0) / sum(self.estimator_weights)

            all_exc_preds.append(ensemble_exc.cpu())
            all_emi_preds.append(ensemble_emi.cpu())

        return torch.cat(all_exc_preds, dim=0), torch.cat(all_emi_preds, dim=0)


def create_prediction_model(
        in_channels=20,
        hidden_channels=192,
        edge_channels=6,
        global_feat_dim=8,
        dropout=0.2,
        use_adaboost=False,
        loss_type='mse',  # 新增：损失函数类型
        task_weights=(1.0, 1.0)  # 新增：任务权重
):
    """创建预测模型（支持损失函数和任务权重配置）"""
    if use_adaboost:
        config = type('Config', (), {
            'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        })()
        return AdaboostEnsemble(DualRepresentationModel, config, n_estimators=5)
    else:
        return DualRepresentationModel(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            edge_channels=edge_channels,
            global_feat_dim=global_feat_dim,
            dropout=dropout,
            loss_type=loss_type,  # 传入损失函数类型
            task_weights=task_weights  # 传入任务权重
        )


class PredictionGAT(torch.nn.Module):
    """兼容原有训练框架的包装器（适配新参数）"""

    def __init__(self, in_channels=20, hidden_channels=192, edge_channels=6,
                 global_feat_dim=8, dropout=0.2, loss_type='mse', task_weights=(1.0, 1.0)):
        super().__init__()
        self.core_model = DualRepresentationModel(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            edge_channels=edge_channels,
            global_feat_dim=global_feat_dim,
            dropout=dropout,
            loss_type=loss_type,
            task_weights=task_weights
        )

    def forward(self, data):
        output = self.core_model(data)
        return {
            'prediction': torch.cat([output['excitation_prediction'], output['emission_prediction']], dim=1),
            'excitation_prediction': output['excitation_prediction'],
            'emission_prediction': output['emission_prediction']
        }

    def compute_loss(self, predictions, targets):
        """包装损失计算接口，适配训练框架"""
        return self.core_model.compute_loss(predictions, targets)