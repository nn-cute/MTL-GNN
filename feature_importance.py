import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, global_max_pool, global_mean_pool
from torch_geometric.data import Data
from typing import Dict, Tuple, Optional, List
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem import Descriptors
import warnings
import joblib
from torch_geometric.loader import DataLoader
from torch_geometric.explain import GNNExplainer
import os

# 忽略无关警告
warnings.filterwarnings("ignore", category=UserWarning, module="rdkit")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning, module="torch_geometric")


class FeatureImportanceConfig:
    """特征重要性计算的配置参数"""
    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 模型与数据路径（需与trainpredict.py的输出路径一致）
    model_path = "best_mtl_model_optimized.pth"
    scaler_exc_path = "scaler_exc_optimized.pkl"
    scaler_emi_path = "scaler_emi_optimized.pkl"
    data_path = r"D:\桌面\所有的代码\全部数据.xlsx"  # 原始数据路径
    # 计算参数
    explainer_epochs = 100  # GNNExplainer训练轮次（无需过大，100-200足够）
    sample_num = 5  # 选择前N个验证集样本计算节点重要性（避免全量耗时）
    target_task = 0  # 0=吸收波长预测，1=发射波长预测（对应论文图4的λ_abs）
    # 输出路径
    node_heatmap_dir = "node_importance_heatmaps/"  # 原子热力图保存目录
    feature_plot_path = "feature_importance_plots.png"  # 特征排序图保存路径
    result_csv_path = "feature_importance_results.csv"  # 重要性得分表格保存路径


def create_dir_if_not_exist(dir_path: str):
    """创建目录（若不存在）"""
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
    return dir_path


# 初始化目录
create_dir_if_not_exist(FeatureImportanceConfig.node_heatmap_dir)


# ======================== 数据加载（复用data.py逻辑） ========================
def get_atom_features(atom):
    """提取原子特征（与data.py完全一致，避免跨文件依赖）"""
    element = atom.GetSymbol()
    elem_features = [
        1 if element == 'C' else 0, 1 if element == 'N' else 0, 1 if element == 'O' else 0,
        1 if element == 'S' else 0, 1 if element == 'F' else 0, 1 if element == 'Cl' else 0,
        1 if element == 'Br' else 0, 1 if element == 'I' else 0,
        1 if element not in ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I'] else 0
    ]
    atom_features = [
        atom.GetAtomicNum() / 100, atom.GetDegree(), atom.GetImplicitValence(),
        atom.GetFormalCharge(), atom.GetNumRadicalElectrons(),
        1 if atom.GetIsAromatic() else 0, 1 if atom.IsInRing() else 0,
        len(atom.GetNeighbors())
    ]
    pi_electrons = 0.0
    if atom.GetIsAromatic():
        pi_electrons = 1.0
    else:
        for bond in atom.GetBonds():
            bond_order = bond.GetBondTypeAsDouble()
            if bond_order == 2.0:
                pi_electrons += 0.5
            elif bond_order == 3.0:
                pi_electrons += 1.0
    pi_electrons_norm = min(pi_electrons, 2.0) / 2.0
    in_conj_chain = 1.0 if atom.GetIsAromatic() else 0.0
    for bond in atom.GetBonds():
        if bond.GetBondTypeAsDouble() >= 2.0:
            in_conj_chain = 1.0
            break
    orbital_energy = {
        'H': 0.8, 'C': 0.6, 'N': 0.4, 'O': 0.3, 'S': 0.5, 'F': 0.2, 'Cl': 0.4, 'Br': 0.5, 'I': 0.6
    }.get(element, 0.5)
    fluo_features = [pi_electrons_norm, in_conj_chain, orbital_energy]
    return np.array(elem_features + atom_features + fluo_features, dtype=np.float32)


def get_bond_features(bond):
    """提取边特征（与data.py完全一致）"""
    bond_type = bond.GetBondType()
    bond_type_feat = [
        1 if bond_type == Chem.rdchem.BondType.SINGLE else 0,
        1 if bond_type == Chem.rdchem.BondType.DOUBLE else 0,
        1 if bond_type == Chem.rdchem.BondType.TRIPLE else 0,
        1 if bond_type == Chem.rdchem.BondType.AROMATIC else 0
    ]
    is_conjugated = 1.0 if bond.GetIsConjugated() else 0.0
    is_in_ring = 1.0 if bond.IsInRing() else 0.0
    return np.array(bond_type_feat + [is_conjugated, is_in_ring], dtype=np.float32)


def get_global_features(mol, solvent_mol, ph):
    """提取全局特征（与data.py完全一致）"""
    mol_desc = [
        Descriptors.MolWt(mol) / 500, Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol), 1 if Descriptors.RingCount(mol) > 0 else 0
    ]
    solvent_desc = [
        Descriptors.MolWt(solvent_mol) / 200, Descriptors.NumHDonors(solvent_mol),
        Descriptors.NumHAcceptors(solvent_mol)
    ]
    ph_norm = (ph + 1) / 2
    return np.array(mol_desc + solvent_desc + [ph_norm], dtype=np.float32)


def smiles_to_graph(mol_smiles, solvent_smiles="O", ph=0.0):
    """生成图数据（与data.py完全一致）"""
    mol = Chem.MolFromSmiles(mol_smiles)
    solvent_mol = Chem.MolFromSmiles(solvent_smiles)
    if mol is None or solvent_mol is None:
        print(f"警告：无效SMILES（分子：{mol_smiles} | 溶剂：{solvent_smiles}）")
        return None
    atom_features = [get_atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(np.array(atom_features), dtype=torch.float)
    edges = []
    edge_features = []
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        edges.append((u, v))
        edges.append((v, u))
        bond_feat = get_bond_features(bond)
        edge_features.append(bond_feat)
        edge_features.append(bond_feat)
    if edges:
        edge_index = torch.tensor(np.array(edges).T, dtype=torch.long)
        edge_attr = torch.tensor(np.array(edge_features), dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 6), dtype=torch.float)
    global_feat = get_global_features(mol, solvent_mol, ph)
    global_feat = torch.tensor(global_feat, dtype=torch.float).unsqueeze(0)
    return Data(
        x=x, edge_index=edge_index, edge_attr=edge_attr, global_feat=global_feat,
        smiles=mol_smiles, solvent_smiles=solvent_smiles, ph=ph, batch=torch.tensor([0])
    )


def load_valid_graph_data(file_path: str, sample_num: int = 10):
    """加载验证集有效样本（用于特征重要性计算）"""
    df = pd.read_excel(file_path)
    required_cols = ['Molecular Structure (M) in SMILES', 'Solvent A in SMILES', 'pH', 'Excitation', 'Emission']
    if not set(required_cols).issubset(df.columns):
        missing = [col for col in required_cols if col not in df.columns]
        raise ValueError(f"数据缺少必要列：{missing}")

    # 筛选有效样本（有波长值）
    df['is_valid'] = df.apply(
        lambda row: 1 if (pd.notna(row['Excitation']) and float(row['Excitation']) > 0)
                         and (pd.notna(row['Emission']) and float(row['Emission']) > 0)
        else 0, axis=1
    )
    valid_df = df[df['is_valid'] == 1].head(sample_num).reset_index(drop=True)
    print(f"加载有效样本：{len(valid_df)} 个（用于节点重要性计算）")

    # 生成图数据
    graph_list = []
    for idx, row in valid_df.iterrows():
        try:
            ph = float(row['pH']) if pd.notna(row['pH']) else 0.0
            if ph not in [-1.0, 0.0, 1.0]:
                ph = 0.0
            graph = smiles_to_graph(
                mol_smiles=row['Molecular Structure (M) in SMILES'],
                solvent_smiles=row['Solvent A in SMILES'],
                ph=ph
            )
            if graph is not None:
                graph_list.append(graph)
        except Exception as e:
            print(f"处理样本{idx}失败：{e}")
    return graph_list, valid_df


# ======================== 模型定义（与predict.py完全一致） ========================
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


def load_trained_model(config: FeatureImportanceConfig) -> Tuple[
    DualRepresentationModel, joblib.Parallel, joblib.Parallel]:
    """加载训练好的最优模型"""
    model = create_prediction_model(
        in_channels=20,
        hidden_channels=192,
        edge_channels=6,
        global_feat_dim=8,
        dropout=0.2,
        loss_type='mse',
        task_weights=(1.0, 1.1)
    ).to(config.device)

    # 加载模型权重
    try:
        model.load_state_dict(torch.load(config.model_path, map_location=config.device))
        model.eval()  # 切换到评估模式
        print(f"成功加载模型：{config.model_path}")
    except Exception as e:
        raise ValueError(f"模型加载失败：{e}")

    # 加载标准化器（用于计算预测误差）
    try:
        scaler_exc = joblib.load(config.scaler_exc_path)
        scaler_emi = joblib.load(config.scaler_emi_path)
        print(f"成功加载标准化器：{config.scaler_exc_path}、{config.scaler_emi_path}")
    except Exception as e:
        raise ValueError(f"标准化器加载失败：{e}")

    return model, scaler_exc, scaler_emi


# ======================== 核心：特征重要性计算 ========================
class FeatureImportanceCalculator:
    def __init__(self, model: DualRepresentationModel, scaler_exc, scaler_emi, config: FeatureImportanceConfig):
        self.model = model
        self.scaler_exc = scaler_exc
        self.scaler_emi = scaler_emi
        self.config = config
        self.device = config.device

        # 特征名称映射（与data.py中特征顺序对应，用于可视化）
        self.node_feat_names = [
            # 元素类型（9维）
            'C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', '其他元素',
            # 基础原子属性（8维）
            '原子序数/100', '连接键数', '隐含价电子', '形式电荷', '自由基电子', '芳香性', '环内标记', '相邻原子数',
            # 荧光相关特征（3维）
            'π电子数/2', '共轭链位置', '轨道能级'
        ]
        self.edge_feat_names = ['单键', '双键', '三键', '芳香键', '共轭性', '环内键']
        self.global_feat_names = ['分子量/500', '氢键供体', '氢键受体', '含环标记', '溶剂分子量/200', '溶剂供体',
                                  '溶剂受体', 'pH归一化']

    def _calculate_original_rmse(self, data_loader: DataLoader, valid_df: pd.DataFrame) -> float:
        """计算原始预测的RMSE（用于特征扰动后的对比）"""
        self.model.eval()
        preds = []
        trues = []
        with torch.no_grad():
            for batch in data_loader:
                batch = batch.to(self.device)
                # 构造伪标签（仅用于模型forward，不影响RMSE计算）
                batch.y = torch.zeros((batch.num_graphs, 2), dtype=torch.float, device=self.device)
                output = self.model(batch)
                pred = output['excitation_prediction'] if self.config.target_task == 0 else output[
                    'emission_prediction']
                # 反标准化（模拟真实误差计算）
                pred_original = self.scaler_exc.inverse_transform(pred.cpu().numpy().reshape(-1, 1)).flatten()
                # 从valid_df中获取真实波长
                for smiles in batch.smiles:
                    true_val = valid_df[valid_df['Molecular Structure (M) in SMILES'] == smiles]['Excitation'].values
                    if len(true_val) > 0:
                        trues.append(true_val[0])
                    else:
                        trues.append(650.0)  # fallback值
                preds.extend(pred_original)
        return np.sqrt(np.mean((np.array(preds) - np.array(trues)) ** 2))

    def compute_node_importance(self, graph_list: List[Data]) -> Dict[str, np.ndarray]:
        """
        计算节点特征重要性（对应论文图4b/c）
        返回：key=SMILES，value=节点重要性得分（shape=[num_atoms,]）
        """
        node_importance_dict = {}
        explainer = GNNExplainer(
            self.model, epochs=self.config.explainer_epochs,
            return_type='raw'  # 匹配回归任务
        )

        for idx, graph in enumerate(graph_list):
            graph = graph.to(self.device)
            try:
                # GNNExplainer计算节点特征掩码（掩码值越高，特征越重要）
                node_feat_mask, _ = explainer.explain_graph(
                    x=graph.x, edge_index=graph.edge_index, edge_attr=graph.edge_attr,
                    batch=graph.batch, global_feat=graph.global_feat,
                    target=self.config.target_task
                )
                # 节点重要性 = 该节点所有特征掩码的均值（综合该节点对预测的贡献）
                node_importance = node_feat_mask.mean(dim=1).detach().cpu().numpy()
                node_importance_dict[graph.smiles] = node_importance
                print(f"完成样本{idx + 1}/{len(graph_list)}的节点重要性计算（SMILES：{graph.smiles[:30]}...）")
            except Exception as e:
                print(f"样本{idx + 1}节点重要性计算失败：{e}")
                continue
        return node_importance_dict

    def compute_edge_global_importance(self, data_loader: DataLoader, valid_df: pd.DataFrame,
                                       feat_type: str = 'edge') -> np.ndarray:
        """
        计算边特征/全局特征重要性（扰动测试法）
        feat_type: 'edge'（边特征，6维）或 'global'（全局特征，8维）
        返回：特征重要性得分（shape=[feat_dim,]，得分越高越重要）
        """
        if feat_type not in ['edge', 'global']:
            raise ValueError("feat_type必须为'edge'或'global'")

        # 1. 计算原始RMSE
        original_rmse = self._calculate_original_rmse(data_loader, valid_df)
        # 2. 初始化特征重要性数组
        feat_dim = 6 if feat_type == 'edge' else 8
        feat_importance = np.zeros(feat_dim)

        self.model.eval()
        with torch.no_grad():
            for feat_idx in range(feat_dim):
                # 3. 扰动单个特征（置零）
                perturbed_preds = []
                perturbed_trues = []
                for batch in data_loader:
                    batch = batch.to(self.device)
                    # 构造伪标签
                    batch.y = torch.zeros((batch.num_graphs, 2), dtype=torch.float, device=self.device)

                    # 扰动目标特征
                    if feat_type == 'edge' and batch.edge_attr.numel() > 0:
                        batch.edge_attr[:, feat_idx] = 0.0  # 边特征置零
                    elif feat_type == 'global':
                        batch.global_feat[:, feat_idx] = 0.0  # 全局特征置零

                    # 4. 计算扰动后的预测
                    output = self.model(batch)
                    pred = output['excitation_prediction'] if self.config.target_task == 0 else output[
                        'emission_prediction']
                    pred_original = self.scaler_exc.inverse_transform(pred.cpu().numpy().reshape(-1, 1)).flatten()
                    # 从valid_df中获取真实波长
                    for smiles in batch.smiles:
                        true_val = valid_df[valid_df['Molecular Structure (M) in SMILES'] == smiles][
                            'Excitation'].values
                        if len(true_val) > 0:
                            perturbed_trues.append(true_val[0])
                        else:
                            perturbed_trues.append(650.0)  # fallback值

                    perturbed_preds.extend(pred_original)

                # 5. 计算扰动后的RMSE
                perturbed_rmse = np.sqrt(np.mean((np.array(perturbed_preds) - np.array(perturbed_trues)) ** 2))
                # 6. 重要性得分 = RMSE变化率（越大表示特征越关键）
                feat_importance[feat_idx] = (perturbed_rmse - original_rmse) / original_rmse

        print(f"{feat_type.capitalize()}特征重要性计算完成")
        return feat_importance

    # ======================== 可视化：类似论文图4 ========================
    def plot_node_heatmap(self, node_importance_dict: Dict[str, np.ndarray]):
        """
        绘制节点重要性热力图（对应论文图4c）：分子结构上标注原子重要性
        """
        for idx, (smiles, importance) in enumerate(node_importance_dict.items()):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                print(f"无效SMILES，跳过热力图绘制：{smiles}")
                continue

            # 为每个原子添加重要性标签
            for atom_idx, atom in enumerate(mol.GetAtoms()):
                if atom_idx < len(importance):
                    atom.SetProp('atomNote', f'{importance[atom_idx]:.2f}')
                else:
                    atom.SetProp('atomNote', '0.00')

            # 绘制分子结构+热力图
            drawer = rdMolDraw2D.MolDraw2DSVG(600, 400)
            drawer.DrawMolecule(mol)
            drawer.FinishDrawing()
            svg_content = drawer.GetDrawingText()

            # 保存SVG文件
            save_path = f"{self.config.node_heatmap_dir}node_heatmap_{idx + 1}.svg"
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(svg_content)
            print(f"节点热力图保存：{save_path}")

    def plot_feature_ranking(self, edge_importance: np.ndarray, global_importance: np.ndarray):
        """
        绘制特征重要性排序图（对应论文图4b）：Top特征柱状图
        """
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
        plt.rcParams['axes.unicode_minus'] = False

        # 创建2x1子图（边特征 + 全局特征）
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        fig.suptitle(f'特征重要性排序（目标任务：{"吸收波长" if self.config.target_task == 0 else "发射波长"}）',
                     fontsize=14, y=0.95)

        # 1. 边特征排序
        edge_df = pd.DataFrame({
            '特征名称': self.edge_feat_names,
            '重要性得分': edge_importance
        }).sort_values('重要性得分', ascending=False)
        sns.barplot(x='重要性得分', y='特征名称', data=edge_df, ax=ax1, palette='Blues_r')
        ax1.set_title('边特征重要性', fontsize=12)
        ax1.set_xlabel('重要性得分（RMSE变化率）')
        ax1.grid(axis='x', alpha=0.3)

        # 2. 全局特征排序
        global_df = pd.DataFrame({
            '特征名称': self.global_feat_names,
            '重要性得分': global_importance
        }).sort_values('重要性得分', ascending=False)
        sns.barplot(x='重要性得分', y='特征名称', data=global_df, ax=ax2, palette='Greens_r')
        ax2.set_title('全局特征重要性', fontsize=12)
        ax2.set_xlabel('重要性得分（RMSE变化率）')
        ax2.grid(axis='x', alpha=0.3)

        # 保存图片
        plt.tight_layout()
        plt.subplots_adjust(top=0.92)
        plt.savefig(self.config.feature_plot_path, dpi=300, bbox_inches='tight')
        print(f"特征排序图保存：{self.config.feature_plot_path}")

    def save_importance_results(self, node_importance_dict: Dict[str, np.ndarray],
                                edge_importance: np.ndarray, global_importance: np.ndarray):
        """
        保存特征重要性结果到CSV文件
        """
        # 1. 节点重要性（按SMILES分组）
        node_results = []
        for smiles, importance in node_importance_dict.items():
            for atom_idx, score in enumerate(importance):
                node_results.append({
                    '特征类型': '节点特征',
                    'SMILES': smiles,
                    '原子索引': atom_idx,
                    '重要性得分': round(score, 4),
                    '备注': f'原子{atom_idx}对预测的贡献'
                })

        # 2. 边特征重要性
        edge_results = [
            {'特征类型': '边特征', '特征名称': name, '重要性得分': round(score, 4), '备注': ''}
            for name, score in zip(self.edge_feat_names, edge_importance)
        ]

        # 3. 全局特征重要性
        global_results = [
            {'特征类型': '全局特征', '特征名称': name, '重要性得分': round(score, 4), '备注': ''}
            for name, score in zip(self.global_feat_names, global_importance)
        ]

        # 合并并保存
        all_results = pd.DataFrame(node_results + edge_results + global_results)
        all_results.to_csv(self.config.result_csv_path, index=False, encoding='utf-8-sig')
        print(f"重要性结果保存：{self.config.result_csv_path}")


# ======================== 主函数：一键运行 ========================
def main():
    # 1. 加载配置
    config = FeatureImportanceConfig()

    # 2. 加载模型与数据
    model, scaler_exc, scaler_emi = load_trained_model(config)
    valid_graphs, valid_df = load_valid_graph_data(config.data_path, sample_num=config.sample_num)

    # 3. 创建特征重要性计算器
    calculator = FeatureImportanceCalculator(model, scaler_exc, scaler_emi, config)

    # 4. 计算各类特征重要性
    print("\n===== 开始计算节点特征重要性 =====")
    node_importance = calculator.compute_node_importance(valid_graphs)

    print("\n===== 开始计算边特征重要性 =====")
    edge_loader = DataLoader(valid_graphs, batch_size=2)  # 小批量提高效率
    edge_importance = calculator.compute_edge_global_importance(edge_loader, valid_df, feat_type='edge')

    print("\n===== 开始计算全局特征重要性 =====")
    global_importance = calculator.compute_edge_global_importance(edge_loader, valid_df, feat_type='global')

    # 5. 可视化与结果保存
    print("\n===== 开始可视化 =====")
    calculator.plot_node_heatmap(node_importance)
    calculator.plot_feature_ranking(edge_importance, global_importance)

    print("\n===== 开始保存结果 =====")
    calculator.save_importance_results(node_importance, edge_importance, global_importance)

    print("\n===== 特征重要性计算完成 =====")
    print(f"1. 节点热力图：{config.node_heatmap_dir}")
    print(f"2. 特征排序图：{config.feature_plot_path}")
    print(f"3. 结果表格：{config.result_csv_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"程序运行失败：{str(e)}")
        raise