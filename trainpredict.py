import torch
import numpy as np
import seaborn as sns
import pandas as pd
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
import matplotlib.pyplot as plt
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import torch.nn.functional as F
import joblib

from data import load_and_preprocess_data
from predict import create_prediction_model  # 导入修改后的模型创建函数


class Config:
    # 核心训练参数调整
    batch_size = 16
    epochs = 400  # 延长训练周期
    weight_decay = 5e-5
    hidden_channels = 256
    edge_channels = 6
    global_feat_dim = 8
    dropout = 0.2  # 适度提高dropout防止过拟合
    in_channels = 20
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lr_step_size = 80  # 延长学习率衰减周期
    lr_gamma = 0.5
    patience = 30  # 配合延长早停耐心值
    lr = 3e-4  # 降低学习率

    # 新增：损失函数和任务权重配置
    loss_type = 'mse'  # 可选 'mse' 或 'huber'
    task_weights = [1.0, 1.1]  # 可通过验证集搜索最优比例

    # 路径配置
    result_excel_path = "val_prediction_results_optimized.xlsx"
    train_result_excel_path = "train_best_results_optimized.xlsx"
    scaler_exc_path = "scaler_exc_optimized.pkl"
    scaler_emi_path = "scaler_emi_optimized.pkl"


def inverse_transform_wavelengths(pred_std, scaler_exc, scaler_emi):
    """反标准化波长值"""
    exc_std = pred_std[:, 0].reshape(-1, 1)
    emi_std = pred_std[:, 1].reshape(-1, 1)
    exc_original = scaler_exc.inverse_transform(exc_std).flatten()
    emi_original = scaler_emi.inverse_transform(emi_std).flatten()
    return np.column_stack((exc_original, emi_original))


def create_mtl_model(config):
    """创建多任务模型（适配新的损失函数和任务权重参数）"""
    model = create_prediction_model(
        in_channels=config.in_channels,
        hidden_channels=config.hidden_channels,
        edge_channels=config.edge_channels,
        global_feat_dim=config.global_feat_dim,
        dropout=config.dropout,
        loss_type=config.loss_type,  # 传入损失函数类型
        task_weights=config.task_weights  # 传入任务权重
    ).to(config.device)

    # 优化BatchNorm参数
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm1d):
            module.eps = 1e-3
            module.momentum = 0.1

    optimizer = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    return model, optimizer


def evaluate_train_model(model, train_loader, device, scaler_exc, scaler_emi):
    """评估训练集性能"""
    model.eval()
    exc_preds_std, exc_trues_std = [], []
    emi_preds_std, emi_trues_std = [], []

    with torch.no_grad():
        for batch in train_loader:
            batch = batch.to(device)
            output = model(batch)
            exc_pred_std = output['excitation_prediction']
            emi_pred_std = output['emission_prediction']

            exc_preds_std.extend(exc_pred_std.cpu().numpy().flatten())
            exc_trues_std.extend(batch.y[:, 0].cpu().numpy())
            emi_preds_std.extend(emi_pred_std.cpu().numpy().flatten())
            emi_trues_std.extend(batch.y[:, 1].cpu().numpy())

    exc_preds_std = np.array(exc_preds_std)
    exc_trues_std = np.array(exc_trues_std)
    emi_preds_std = np.array(emi_preds_std)
    emi_trues_std = np.array(emi_trues_std)

    metrics = {
        'exc_rmse': np.sqrt(mean_squared_error(exc_trues_std, exc_preds_std)),
        'exc_mae': mean_absolute_error(exc_trues_std, exc_preds_std),
        'exc_mse': mean_squared_error(exc_trues_std, exc_preds_std),
        'exc_mre': mean_absolute_percentage_error(exc_trues_std, exc_preds_std),
        'exc_r2': r2_score(exc_trues_std, exc_preds_std),
        'emi_rmse': np.sqrt(mean_squared_error(emi_trues_std, emi_preds_std)),
        'emi_mae': mean_absolute_error(emi_trues_std, emi_preds_std),
        'emi_mse': mean_squared_error(emi_trues_std, emi_preds_std),
        'emi_mre': mean_absolute_percentage_error(emi_trues_std, emi_preds_std),
        'emi_r2': r2_score(emi_trues_std, emi_preds_std)
    }

    return metrics


def save_train_pred_results(train_loader, model, config, scaler_exc, scaler_emi):
    """保存训练集最佳结果"""
    model.eval()
    results = []
    sample_idx = 0

    with torch.no_grad():
        for batch in train_loader:
            batch = batch.to(config.device)
            output = model(batch)
            exc_pred_std = output['excitation_prediction'].cpu().numpy()
            emi_pred_std = output['emission_prediction'].cpu().numpy()

            true_std = batch.y.cpu().numpy()

            # 反标准化
            exc_pred_original = scaler_exc.inverse_transform(exc_pred_std.reshape(-1, 1)).flatten()
            emi_pred_original = scaler_emi.inverse_transform(emi_pred_std.reshape(-1, 1)).flatten()
            true_original = inverse_transform_wavelengths(true_std, scaler_exc, scaler_emi)

            smiles_list = batch.smiles
            solvent_smiles_list = batch.solvent_smiles
            ph_list = batch.ph.cpu().numpy()

            for i in range(len(exc_pred_std)):
                results.append({
                    '训练集样本索引': sample_idx,
                    '分子SMILES': smiles_list[i],
                    '溶剂SMILES': solvent_smiles_list[i],
                    'pH值': ph_list[i],
                    '真实吸收波长(原始)': round(true_original[i, 0], 4),
                    '真实吸收波长(标准化)': round(true_std[i, 0], 4),
                    '预测吸收波长': round(exc_pred_original[i], 4),
                    '吸收波长误差(原始)': round(true_original[i, 0] - exc_pred_original[i], 4),
                    '真实发射波长(原始)': round(true_original[i, 1], 4),
                    '真实发射波长(标准化)': round(true_std[i, 1], 4),
                    '预测发射波长': round(emi_pred_original[i], 4),
                    '发射波长误差(原始)': round(true_original[i, 1] - emi_pred_original[i], 4)
                })
                sample_idx += 1

    df = pd.DataFrame(results)
    try:
        df.to_excel(config.train_result_excel_path, index=False)
        print(f"✅ 训练集最佳结果已保存至：{config.train_result_excel_path}")
    except Exception as e:
        print(f"❌ 保存训练集最佳结果失败：{str(e)}")


def save_val_pred_results(val_loader, model, config, scaler_exc, scaler_emi):
    """保存验证集预测结果"""
    model.eval()
    results = []
    sample_idx = 0

    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(config.device)
            output = model(batch)
            exc_pred_std = output['excitation_prediction'].cpu().numpy()
            emi_pred_std = output['emission_prediction'].cpu().numpy()

            true_std = batch.y.cpu().numpy()

            # 反标准化
            exc_pred_original = scaler_exc.inverse_transform(exc_pred_std.reshape(-1, 1)).flatten()
            emi_pred_original = scaler_emi.inverse_transform(emi_pred_std.reshape(-1, 1)).flatten()
            true_original = inverse_transform_wavelengths(true_std, scaler_exc, scaler_emi)

            smiles_list = batch.smiles
            solvent_smiles_list = batch.solvent_smiles
            ph_list = batch.ph.cpu().numpy()

            for i in range(len(exc_pred_std)):
                results.append({
                    '验证集样本索引': sample_idx,
                    '分子SMILES': smiles_list[i],
                    '溶剂SMILES': solvent_smiles_list[i],
                    'pH值': ph_list[i],
                    '真实吸收波长(原始)': round(true_original[i, 0], 4),
                    '真实吸收波长(标准化)': round(true_std[i, 0], 4),
                    '预测吸收波长': round(exc_pred_original[i], 4),
                    '吸收波长误差(原始)': round(true_original[i, 0] - exc_pred_original[i], 4),
                    '真实发射波长(原始)': round(true_original[i, 1], 4),
                    '真实发射波长(标准化)': round(true_std[i, 1], 4),
                    '预测发射波长': round(emi_pred_original[i], 4),
                    '发射波长误差(原始)': round(true_original[i, 1] - emi_pred_original[i], 4)
                })
                sample_idx += 1

    df = pd.DataFrame(results)
    try:
        df.to_excel(config.result_excel_path, index=False)
        print(f"✅ 验证集预测结果已保存至：{config.result_excel_path}")
    except Exception as e:
        print(f"❌ 保存验证集预测结果失败：{str(e)}")


def evaluate_mtl_model(model, loader, device, scaler_exc, scaler_emi, return_preds=False):
    """评估模型性能"""
    model.eval()
    exc_preds_std, exc_trues_std = [], []
    emi_preds_std, emi_trues_std = [], []
    exc_preds, emi_preds = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            output = model(batch)
            exc_pred_std = output['excitation_prediction']
            emi_pred_std = output['emission_prediction']

            exc_preds_std.extend(exc_pred_std.cpu().numpy().flatten())
            exc_trues_std.extend(batch.y[:, 0].cpu().numpy())
            emi_preds_std.extend(emi_pred_std.cpu().numpy().flatten())
            emi_trues_std.extend(batch.y[:, 1].cpu().numpy())

            # 反标准化
            exc_pred_original = scaler_exc.inverse_transform(
                exc_pred_std.cpu().numpy().reshape(-1, 1)
            ).flatten()
            emi_pred_original = scaler_emi.inverse_transform(
                emi_pred_std.cpu().numpy().reshape(-1, 1)
            ).flatten()

            exc_preds.extend(exc_pred_original)
            emi_preds.extend(emi_pred_original)

    exc_preds_std = np.array(exc_preds_std)
    exc_trues_std = np.array(exc_trues_std)
    emi_preds_std = np.array(emi_preds_std)
    emi_trues_std = np.array(emi_trues_std)
    exc_preds = np.array(exc_preds)
    emi_preds = np.array(emi_preds)

    metrics = {
        'exc_rmse': np.sqrt(mean_squared_error(exc_trues_std, exc_preds_std)),
        'exc_mae': mean_absolute_error(exc_trues_std, exc_preds_std),
        'exc_mse': mean_squared_error(exc_trues_std, exc_preds_std),
        'exc_mre': mean_absolute_percentage_error(exc_trues_std, exc_preds_std),
        'exc_r2': r2_score(exc_trues_std, exc_preds_std),
        'emi_rmse': np.sqrt(mean_squared_error(emi_trues_std, emi_preds_std)),
        'emi_mae': mean_absolute_error(emi_trues_std, emi_preds_std),
        'emi_mse': mean_squared_error(emi_trues_std, emi_preds_std),
        'emi_mre': mean_absolute_percentage_error(emi_trues_std, emi_preds_std),
        'emi_r2': r2_score(emi_trues_std, emi_preds_std)
    }

    if return_preds:
        metrics.update({
            'exc_preds': exc_preds,
            'emi_preds': emi_preds,
            'exc_trues_std': exc_trues_std,
            'exc_preds_std': exc_preds_std,
            'emi_trues_std': emi_trues_std,
            'emi_preds_std': emi_preds_std
        })
    return metrics


def plot_curves(train_losses,
                train_exc_r2s, train_emi_r2s,
                val_exc_r2s, val_emi_r2s,
                train_exc_rmses, train_emi_rmses,
                val_exc_rmses, val_emi_rmses,
                train_exc_maes, train_emi_maes,
                val_exc_maes, val_emi_maes,
                train_exc_mres, train_emi_mres,
                val_exc_mres, val_emi_mres):
    """绘制训练曲线"""
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False
    epochs = range(1, len(train_losses) + 1)

    fig, axes = plt.subplots(3, 2, figsize=(16, 18))
    fig.suptitle('多任务模型训练曲线（优化后）', fontsize=16, y=0.98)

    # 训练损失
    axes[0, 0].plot(epochs, train_losses, color='#2E86AB', linewidth=2, label='训练损失')
    axes[0, 0].set_xlabel('训练轮次')
    axes[0, 0].set_ylabel('损失值')
    axes[0, 0].set_title('训练损失变化')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # R²对比
    axes[0, 1].plot(epochs, train_exc_r2s, color='#C73E1D', linestyle='--', linewidth=2, label='吸收波长R²（训练）')
    axes[0, 1].plot(epochs, val_exc_r2s, color='#C73E1D', linewidth=2, label='吸收波长R²（验证）')
    axes[0, 1].plot(epochs, train_emi_r2s, color='#FF5722', linestyle='--', linewidth=2, label='发射波长R²（训练）')
    axes[0, 1].plot(epochs, val_emi_r2s, color='#FF5722', linewidth=2, label='发射波长R²（验证）')
    axes[0, 1].set_xlabel('训练轮次')
    axes[0, 1].set_ylabel('R²分数')
    axes[0, 1].set_title('R²变化对比')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim(-0.2, 1.0)

    # RMSE对比
    axes[1, 0].plot(epochs, train_exc_rmses, color='#A23B72', linestyle='--', linewidth=2, label='吸收波长RMSE（训练）')
    axes[1, 0].plot(epochs, val_exc_rmses, color='#A23B72', linewidth=2, label='吸收波长RMSE（验证）')
    axes[1, 0].plot(epochs, train_emi_rmses, color='#4CAF50', linestyle='--', linewidth=2, label='发射波长RMSE（训练）')
    axes[1, 0].plot(epochs, val_emi_rmses, color='#4CAF50', linewidth=2, label='发射波长RMSE（验证）')
    axes[1, 0].set_xlabel('训练轮次')
    axes[1, 0].set_ylabel('RMSE')
    axes[1, 0].set_title('RMSE对比')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # MAE对比
    axes[1, 1].plot(epochs, train_exc_maes, color='#5B85AA', linestyle='--', linewidth=2, label='吸收波长MAE（训练）')
    axes[1, 1].plot(epochs, val_exc_maes, color='#5B85AA', linewidth=2, label='吸收波长MAE（验证）')
    axes[1, 1].plot(epochs, train_emi_maes, color='#F4B942', linestyle='--', linewidth=2, label='发射波长MAE（训练）')
    axes[1, 1].plot(epochs, val_emi_maes, color='#F4B942', linewidth=2, label='发射波长MAE（验证）')
    axes[1, 1].set_xlabel('训练轮次')
    axes[1, 1].set_ylabel('MAE')
    axes[1, 1].set_title('MAE对比')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # MRE对比
    axes[2, 0].plot(epochs, train_exc_mres, color='#8A9045', linestyle='--', linewidth=2, label='吸收波长MRE（训练）')
    axes[2, 0].plot(epochs, val_exc_mres, color='#8A9045', linewidth=2, label='吸收波长MRE（验证）')
    axes[2, 0].plot(epochs, train_emi_mres, color='#D96C06', linestyle='--', linewidth=2, label='发射波长MRE（训练）')
    axes[2, 0].plot(epochs, val_emi_mres, color='#D96C06', linewidth=2, label='发射波长MRE（验证）')
    axes[2, 0].set_xlabel('训练轮次')
    axes[2, 0].set_ylabel('MRE（小数）')
    axes[2, 0].set_title('MRE对比')
    axes[2, 0].legend()
    axes[2, 0].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    plt.show()


def plot_predictions(exc_preds, exc_trues_std, emi_preds, emi_trues_std, scaler_exc, scaler_emi):
    """绘制预测结果图"""
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False

    exc_trues = scaler_exc.inverse_transform(exc_trues_std.reshape(-1, 1)).flatten()
    emi_trues = scaler_emi.inverse_transform(emi_trues_std.reshape(-1, 1)).flatten()

    exc_rmse = np.sqrt(mean_squared_error(exc_trues, exc_preds))
    exc_mae = mean_absolute_error(exc_trues, exc_preds)
    exc_mre = mean_absolute_percentage_error(exc_trues, exc_preds)
    exc_r2 = r2_score(exc_trues, exc_preds)

    emi_rmse = np.sqrt(mean_squared_error(emi_trues, emi_preds))
    emi_mae = mean_absolute_error(emi_trues, emi_preds)
    emi_mre = mean_absolute_percentage_error(emi_trues, emi_preds)
    emi_r2 = r2_score(emi_trues, emi_preds)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('多任务模型预测结果分析（优化后）', fontsize=16, y=0.98)

    # 吸收波长预测vs真实
    axes[0, 0].scatter(exc_trues, exc_preds, alpha=0.6, color='#C73E1D', s=30)
    min_val, max_val = min(exc_trues.min(), exc_preds.min()), max(exc_trues.max(), exc_preds.max())
    axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想线(y=x)')
    metric_text = (f'R²={exc_r2:.3f}\nRMSE={exc_rmse:.3f}\n'
                   f'MAE={exc_mae:.3f}\nMRE={exc_mre:.4f}')
    axes[0, 0].text(0.05, 0.95, metric_text,
                    transform=axes[0, 0].transAxes, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    axes[0, 0].set_xlabel('真实吸收波长（nm）')
    axes[0, 0].set_ylabel('预测吸收波长（nm）')
    axes[0, 0].set_title('吸收波长预测结果')
    axes[0, 0].legend()

    # 发射波长预测vs真实
    axes[0, 1].scatter(emi_trues, emi_preds, alpha=0.6, color='#FF5722', s=30)
    min_val, max_val = min(emi_trues.min(), emi_preds.min()), max(emi_trues.max(), emi_preds.max())
    axes[0, 1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想线(y=x)')
    metric_text = (f'R²={emi_r2:.3f}\nRMSE={emi_rmse:.3f}\n'
                   f'MAE={emi_mae:.3f}\nMRE={emi_mre:.4f}')
    axes[0, 1].text(0.05, 0.95, metric_text,
                    transform=axes[0, 1].transAxes, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    axes[0, 1].set_xlabel('真实发射波长（nm）')
    axes[0, 1].set_ylabel('预测发射波长（nm）')
    axes[0, 1].set_title('发射波长预测结果')
    axes[0, 1].legend()

    # 吸收波长残差分布
    exc_res = exc_trues - exc_preds
    sns.histplot(exc_res, bins=25, kde=True, color='#C73E1D', alpha=0.7, ax=axes[1, 0])
    axes[1, 0].axvline(x=0, color='red', linestyle='--', linewidth=2, label='残差=0')
    axes[1, 0].set_xlabel('残差（真实-预测）（nm）')
    axes[1, 0].set_title('吸收波长残差分布')

    # 发射波长残差分布
    emi_res = emi_trues - emi_preds
    sns.histplot(emi_res, bins=25, kde=True, color='#FF5722', alpha=0.7, ax=axes[1, 1])
    axes[1, 1].axvline(x=0, color='red', linestyle='--', linewidth=2, label='残差=0')
    axes[1, 1].set_xlabel('残差（真实-预测）（nm）')
    axes[1, 1].set_title('发射波长残差分布')

    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    plt.show()


def prepare_data(config, file_path):
    """数据准备"""
    print("===== 数据准备阶段 =====")
    try:
        graph_data_list, original_df, scaler_exc, scaler_emi = load_and_preprocess_data(
            file_path=file_path,
            for_prediction=True,
            augment=True
        )
        print(f"数据加载完成：共{len(graph_data_list)}个图样本")
    except Exception as e:
        raise ValueError(f"数据加载失败：{str(e)}")

    valid_samples = [data for data in graph_data_list if data.class_label.item() == 1]
    if len(valid_samples) == 0:
        raise ValueError("无有效样本，无法训练")
    print(f"有效样本筛选完成：共{len(valid_samples)}个")

    # 调整样本数量
    remainder = len(valid_samples) % config.batch_size
    if remainder != 0:
        valid_samples = valid_samples[:-remainder]
        print(f"调整样本数量以匹配批次大小：移除{remainder}个样本，剩余{len(valid_samples)}个")

    # 分层划分
    exc_labels = np.array([data.y[0, 0].item() for data in valid_samples])
    try:
        qcut = pd.qcut(exc_labels, q=3, labels=False, retbins=True, duplicates='drop')[0]
        stratify = qcut
    except ValueError:
        qcut = pd.qcut(exc_labels, q=2, labels=False, retbins=True, duplicates='drop')[0]
        stratify = qcut
    except:
        print("警告：无法分层，使用随机划分")
        stratify = None

    train_data, val_data = train_test_split(
        valid_samples, test_size=0.2, random_state=42, stratify=stratify
    )
    print(f"划分完成：训练集{len(train_data)}个 | 验证集{len(val_data)}个")

    # 创建DataLoader
    train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_data, batch_size=config.batch_size, shuffle=False, drop_last=False)

    # 验证批次维度（新增边索引检查）
    batch_sample = next(iter(train_loader))
    print(f"\nDataLoader输出维度验证：")
    print(f"批次节点特征：{batch_sample.x.shape}（预期：[total_atoms, 20]）")
    print(f"批次边索引：{batch_sample.edge_index.shape}（预期：[2, total_edges]）")  # 新增
    print(f"批次边特征：{batch_sample.edge_attr.shape}（预期：[total_edges, 6]）")
    print(f"批次全局特征：{batch_sample.global_feat.shape}（预期：[batch_size, 8]）")
    print(f"批次标签：{batch_sample.y.shape}（预期：[batch_size, 2]）")

    return train_loader, val_loader, original_df, scaler_exc, scaler_emi


def train_mtl_model(train_loader, val_loader, config, model_save_path, scaler_exc, scaler_emi):
    print(f"\n===== 开始多任务模型训练 =====")
    print(
        f"配置：设备={config.device.type} | 学习率={config.lr} | 损失函数={config.loss_type} | 任务权重={config.task_weights}")

    model, optimizer = create_mtl_model(config)
    scheduler = StepLR(optimizer, step_size=config.lr_step_size, gamma=config.lr_gamma)
    best_val_metric = -float('inf')
    no_improve = 0

    # 训练记录
    train_losses = []
    train_exc_r2s, train_emi_r2s = [], []
    train_exc_rmses, train_emi_rmses = [], []
    train_exc_maes, train_emi_maes = [], []
    train_exc_mres, train_emi_mres = [], []

    val_exc_r2s, val_emi_r2s = [], []
    val_exc_rmses, val_emi_rmses = [], []
    val_exc_maes, val_emi_maes = [], []
    val_exc_mres, val_emi_mres = [], []

    best_train_metrics = None
    best_val_metrics = None
    best_model_state = None

    for epoch in range(1, config.epochs + 1):
        # 训练阶段
        model.train()
        total_loss = 0.0
        total_samples = 0

        for batch in train_loader:
            if batch.num_graphs == 1:
                print(f"警告：出现单样本批次，已跳过（Epoch {epoch}）")
                continue

            batch = batch.to(config.device)
            optimizer.zero_grad()

            outputs = model(batch)
            # 使用模型内置的损失计算方法（支持MSE/Huber+任务权重）
            loss, (loss_exc, loss_emi) = model.compute_loss(outputs, batch.y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch.num_graphs
            total_samples += batch.num_graphs

        if total_samples == 0:
            print(f"警告：Epoch {epoch} 无有效训练样本")
            continue

        avg_train_loss = total_loss / total_samples
        train_losses.append(avg_train_loss)

        # 评估训练集
        train_metrics = evaluate_train_model(model, train_loader, config.device, scaler_exc, scaler_emi)
        train_exc_r2s.append(train_metrics['exc_r2'])
        train_emi_r2s.append(train_metrics['emi_r2'])
        train_exc_rmses.append(train_metrics['exc_rmse'])
        train_emi_rmses.append(train_metrics['emi_rmse'])
        train_exc_maes.append(train_metrics['exc_mae'])
        train_emi_maes.append(train_metrics['emi_mae'])
        train_exc_mres.append(train_metrics['exc_mre'])
        train_emi_mres.append(train_metrics['emi_mre'])

        # 评估验证集
        val_metrics = evaluate_mtl_model(model, val_loader, config.device, scaler_exc, scaler_emi)
        val_exc_r2s.append(val_metrics['exc_r2'])
        val_emi_r2s.append(val_metrics['emi_r2'])
        val_exc_rmses.append(val_metrics['exc_rmse'])
        val_emi_rmses.append(val_metrics['emi_rmse'])
        val_exc_maes.append(val_metrics['exc_mae'])
        val_emi_maes.append(val_metrics['emi_mae'])
        val_exc_mres.append(val_metrics['exc_mre'])
        val_emi_mres.append(val_metrics['emi_mre'])

        # 早停逻辑
        current_metric = 0.6 * (val_metrics['exc_r2'] + val_metrics['emi_r2']) - 0.4 * (
                val_metrics['exc_rmse'] + val_metrics['emi_rmse'])
        if current_metric > best_val_metric:
            best_val_metric = current_metric
            best_model_state = model.state_dict()
            torch.save(best_model_state, model_save_path)
            no_improve = 0
            best_train_metrics = train_metrics.copy()
            best_val_metrics = val_metrics.copy()
        else:
            no_improve += 1
            if no_improve >= config.patience:
                print(f"\n早停触发：Epoch {epoch:03d}，连续{config.patience}轮无提升")
                break

        # 日志打印
        scheduler.step()
        if epoch % 10 == 0 or epoch == 1:  # 调整日志打印频率
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch [{epoch:03d}/{config.epochs}] | LR: {current_lr:.6f} | "
                  f"训练损失: {avg_train_loss:.4f} | "
                  f"吸收: RMSE={val_metrics['exc_rmse']:.4f}, MAE={val_metrics['exc_mae']:.4f}, "
                  f"MRE={val_metrics['exc_mre']:.4f}, R²={val_metrics['exc_r2']:.3f} | "
                  f"发射: RMSE={val_metrics['emi_rmse']:.4f}, MAE={val_metrics['emi_mae']:.4f}, "
                  f"MRE={val_metrics['emi_mre']:.4f}, R²={val_metrics['emi_r2']:.3f}")

    # 打印最佳结果对比
    print("\n===== 最佳状态下训练集与验证集性能对比 =====")
    print(f"{'指标':<15} | {'训练集':<10} | {'验证集':<10} | {'差异率(验证-训练)/训练':<10}")
    print("-" * 75)

    metrics = [
        ('吸收波长RMSE', 'exc_rmse'),
        ('吸收波长MAE', 'exc_mae'),
        ('吸收波长MSE', 'exc_mse'),
        ('吸收波长MRE', 'exc_mre'),
        ('吸收波长R²', 'exc_r2'),
        ('发射波长RMSE', 'emi_rmse'),
        ('发射波长MAE', 'emi_mae'),
        ('发射波长MSE', 'emi_mse'),
        ('发射波长MRE', 'emi_mre'),
        ('发射波长R²', 'emi_r2')
    ]

    for metric_name, metric_key in metrics:
        train_val = best_train_metrics[metric_key]
        val_val = best_val_metrics[metric_key]
        if train_val == 0:
            diff_rate = 0.0
        else:
            diff_rate = (val_val - train_val) / train_val
        print(f"{metric_name:<15} | {train_val:.4f} | {val_val:.4f} | {diff_rate:.4f}")

    # 可视化
    plot_curves(
        train_losses,
        train_exc_r2s, train_emi_r2s,
        val_exc_r2s, val_emi_r2s,
        train_exc_rmses, train_emi_rmses,
        val_exc_rmses, val_emi_rmses,
        train_exc_maes, train_emi_maes,
        val_exc_maes, val_emi_maes,
        train_exc_mres, train_emi_mres,
        val_exc_mres, val_emi_mres
    )

    final_metrics = evaluate_mtl_model(model, val_loader, config.device, scaler_exc, scaler_emi, return_preds=True)
    plot_predictions(
        exc_preds=final_metrics['exc_preds'],
        exc_trues_std=final_metrics['exc_trues_std'],
        emi_preds=final_metrics['emi_preds'],
        emi_trues_std=final_metrics['emi_trues_std'],
        scaler_exc=scaler_exc,
        scaler_emi=scaler_emi
    )

    # 保存结果
    best_model, _ = create_mtl_model(config)
    best_model.load_state_dict(torch.load(model_save_path, map_location=config.device))
    best_model.eval()
    save_val_pred_results(val_loader, best_model, config, scaler_exc, scaler_emi)
    save_train_pred_results(train_loader, best_model, config, scaler_exc, scaler_emi)

    print(f"\n训练完成！最优模型保存至：{model_save_path}")
    print(f"最佳吸收R²: {max(val_exc_r2s):.4f} | 最佳发射R²: {max(val_emi_r2s):.4f}")
    return best_model


def main():
    config = Config()
    file_path = r"D:\桌面\第一篇论文准备工作\所有的代码\全部数据.xlsx"
    model_save_path = "best_mtl_model_optimized.pth"  # 优化后模型保存路径

    print(f"===== 多任务模型初始化 =====")
    print(f"设备：{'GPU' if config.device.type == 'cuda' else 'CPU'}")
    print(
        f"训练配置：损失函数={config.loss_type}，任务权重={config.task_weights}，学习率={config.lr}，周期={config.epochs}")

    try:
        train_loader, val_loader, original_df, scaler_exc, scaler_emi = prepare_data(config, file_path)
    except Exception as e:
        print(f"数据准备失败：{str(e)}")
        return

    try:
        if scaler_exc is not None and scaler_emi is not None:
            joblib.dump(scaler_exc, config.scaler_exc_path)
            joblib.dump(scaler_emi, config.scaler_emi_path)
            print(f"标准化器已保存至：{config.scaler_exc_path} 和 {config.scaler_emi_path}")
        else:
            print("警告：未创建标准化器，可能是因为没有有效样本")
    except Exception as e:
        print(f"保存标准化器失败：{str(e)}")

    try:
        mtl_model = train_mtl_model(
            train_loader, val_loader, config, model_save_path,
            scaler_exc, scaler_emi
        )
    except Exception as e:
        print(f"模型训练失败：{str(e)}")
        return

    final_metrics = evaluate_mtl_model(mtl_model, val_loader, config.device, scaler_exc, scaler_emi)
    print("\n===== 最终评估结果 =====")
    print(f"吸收波长：RMSE={final_metrics['exc_rmse']:.4f}, MAE={final_metrics['exc_mae']:.4f}, "
          f"MSE={final_metrics['exc_mse']:.4f}, MRE={final_metrics['exc_mre']:.4f}, R²={final_metrics['exc_r2']:.4f}")
    print(f"发射波长：RMSE={final_metrics['emi_rmse']:.4f}, MAE={final_metrics['emi_mae']:.4f}, "
          f"MSE={final_metrics['emi_mse']:.4f}, MRE={final_metrics['emi_mre']:.4f}, R²={final_metrics['emi_r2']:.4f}")
    print(f"\n模型保存路径：{model_save_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"程序运行失败：{str(e)}")