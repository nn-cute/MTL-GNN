import torch
import numpy as np
import seaborn as sns
import pandas as pd
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score, precision_score
import matplotlib.pyplot as plt
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from data import load_and_preprocess_data
from classification import create_classification_model


class Config:
    batch_size = 8
    epochs = 200
    weight_decay = 5e-5
    hidden_channels = 128
    edge_channels = 6  # 边特征维度（新增）
    global_feat_dim = 8
    dropout = 0.3
    in_channels = 20
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lr_step_size = 60
    lr_gamma = 0.5
    patience = 50
    lr = 5e-4
    result_excel_path = "val_classification_results.xlsx"
    model_save_path = "best_classification_model.pth"


def create_cls_model(config):
    """创建分类模型（传入边特征维度）"""
    model = create_classification_model(
        in_channels=config.in_channels,
        hidden_channels=config.hidden_channels,
        edge_channels=config.edge_channels,  # 新增
        global_feat_dim=config.global_feat_dim,
        dropout=config.dropout
    ).to(config.device)
    criterion = torch.nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    return model, criterion, optimizer


def train_cls_model(train_loader, val_loader, config):
    print(f"\n===== 开始二分类模型训练 =====")
    print(f"配置：设备={config.device.type} | 学习率={config.lr} | 边特征维度={config.edge_channels}")

    model, criterion, optimizer = create_cls_model(config)
    scheduler = StepLR(optimizer, step_size=config.lr_step_size, gamma=config.lr_gamma)
    best_val_f1 = 0.0
    best_val_auc = 0.0
    best_val_precision = 0.0
    best_val_acc = 0.0
    no_improve = 0

    train_losses = []
    val_accs, val_f1s, val_aucs, val_precisions = [], [], [], []

    for epoch in range(1, config.epochs + 1):
        # 训练阶段
        model.train()
        total_loss = 0.0
        total_samples = 0

        for batch in train_loader:
            batch = batch.to(config.device)
            optimizer.zero_grad()

            outputs = model(batch)
            logits = outputs['logits']
            true = batch.class_label.float().unsqueeze(1)

            loss = criterion(logits, true)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch.num_graphs
            total_samples += batch.num_graphs

        avg_train_loss = total_loss / total_samples if total_samples > 0 else 0.0
        train_losses.append(avg_train_loss)

        # 验证阶段
        val_metrics = evaluate_cls_model(model, val_loader, config.device)
        val_accs.append(val_metrics['acc'])
        val_f1s.append(val_metrics['f1'])
        val_aucs.append(val_metrics['auc'])
        val_precisions.append(val_metrics['precision'])

        # 更新最佳指标
        current_f1 = val_metrics['f1']
        current_auc = val_metrics['auc']
        current_precision = val_metrics['precision']
        current_acc = val_metrics['acc']

        if current_f1 > best_val_f1:
            best_val_f1 = current_f1
            best_val_auc = current_auc
            best_val_precision = current_precision
            best_val_acc = current_acc
            torch.save(model.state_dict(), config.model_save_path)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= config.patience:
                print(f"\n早停触发：Epoch {epoch:03d}，连续{config.patience}轮F1无提升")
                break

        # 日志打印
        scheduler.step()
        if epoch % 5 == 0 or epoch == 1:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch [{epoch:03d}/{config.epochs}] | LR: {current_lr:.6f} | "
                  f"训练损失: {avg_train_loss:.4f} | "
                  f"验证准确率: {val_metrics['acc']:.3f} | "
                  f"验证F1: {val_metrics['f1']:.3f} | "
                  f"验证AUC: {val_metrics['auc']:.3f} | "
                  f"验证Precision: {val_metrics['precision']:.3f}")

    # 训练后分析
    plot_cls_curves(train_losses, val_accs, val_f1s, val_aucs, val_precisions)
    best_model, _, _ = create_cls_model(config)
    best_model.load_state_dict(torch.load(config.model_save_path, map_location=config.device))
    best_model.eval()
    save_cls_results(val_loader, best_model, config.device, config.result_excel_path)

    print(f"\n训练完成！最优模型保存至：{config.model_save_path}")
    print(f"最佳验证F1分数: {best_val_f1:.4f} | 最佳验证准确率: {best_val_acc:.4f}")
    print(f"最佳验证AUC: {best_val_auc:.4f} | 最佳验证Precision: {best_val_precision:.4f}")
    return best_model


def evaluate_cls_model(model, loader, device):
    """评估分类模型"""
    model.eval()
    all_logits = []
    all_preds = []
    all_trues = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            outputs = model(batch)
            logits = outputs['logits'].cpu().numpy()
            preds = outputs['prediction'].cpu().numpy()
            trues = batch.class_label.cpu().numpy()

            all_logits.extend(logits.flatten())
            all_preds.extend(preds.flatten())
            all_trues.extend(trues.flatten())

    all_logits = np.array(all_logits)
    all_preds = np.array(all_preds)
    all_trues = np.array(all_trues)

    acc = accuracy_score(all_trues, all_preds)
    f1 = f1_score(all_trues, all_preds, zero_division=0)
    precision = precision_score(all_trues, all_preds, zero_division=0)
    auc = roc_auc_score(all_trues, all_logits) if len(np.unique(all_trues)) == 2 else 0.5

    return {
        'acc': acc,
        'f1': f1,
        'auc': auc,
        'precision': precision,
        'logits': all_logits,
        'preds': all_preds,
        'trues': all_trues
    }


def save_cls_results(loader, model, device, save_path):
    """保存分类结果"""
    model.eval()
    results = []
    sample_idx = 0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            outputs = model(batch)
            logits = outputs['logits'].cpu().numpy()
            preds = outputs['prediction'].cpu().numpy()
            trues = batch.class_label.cpu().numpy()

            smiles = batch.smiles
            solvent_smiles = batch.solvent_smiles
            ph = batch.ph.cpu().numpy()

            for i in range(len(preds)):
                results.append({
                    '验证集样本索引': sample_idx,
                    '分子SMILES': smiles[i],
                    '溶剂SMILES': solvent_smiles[i],
                    'pH值': ph[i],
                    '真实标签': int(trues[i]),
                    '预测标签': int(preds[i]),
                    '有波长概率': round(logits[i][0], 4),
                    '预测是否正确': '是' if trues[i] == preds[i] else '否'
                })
                sample_idx += 1

    df = pd.DataFrame(results)
    try:
        df.to_excel(save_path, index=False)
        print(f"\n✅ 分类结果已保存至：{save_path}")
    except Exception as e:
        print(f"❌ 保存分类结果失败：{str(e)}")


def plot_cls_curves(train_losses, val_accs, val_f1s, val_aucs, val_precisions):
    """绘制分类模型训练曲线"""
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False
    epochs = range(1, len(train_losses) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('二分类模型训练曲线', fontsize=16, y=0.98)

    axes[0, 0].plot(epochs, train_losses, color='#2E86AB', linewidth=2, label='训练损失')
    axes[0, 0].set_xlabel('训练轮次')
    axes[0, 0].set_ylabel('BCELoss损失值')
    axes[0, 0].set_title('训练损失变化')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(epochs, val_accs, color='#C73E1D', linewidth=2, label='验证准确率')
    axes[0, 1].set_xlabel('训练轮次')
    axes[0, 1].set_ylabel('准确率')
    axes[0, 1].set_title('验证准确率变化')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim(0.5, 1.0)

    axes[1, 0].plot(epochs, val_f1s, color='#FF5722', linewidth=2, label='验证F1分数')
    axes[1, 0].plot(epochs, val_precisions, color='#9C27B0', linewidth=2, label='验证Precision', linestyle='--')
    axes[1, 0].set_xlabel('训练轮次')
    axes[1, 0].set_ylabel('分数')
    axes[1, 0].set_title('验证F1和Precision变化')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_ylim(0, 1.0)

    axes[1, 1].plot(epochs, val_aucs, color='#4CAF50', linewidth=2, label='验证AUC')
    axes[1, 1].set_xlabel('训练轮次')
    axes[1, 1].set_ylabel('AUC值')
    axes[1, 1].set_title('验证AUC变化')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_ylim(0.5, 1.0)

    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    plt.show()


def plot_confusion_matrix(trues, preds):
    """绘制混淆矩阵"""
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
    cm = confusion_matrix(trues, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['预测无波长（0）', '预测有波长（1）'],
                yticklabels=['真实无波长（0）', '真实有波长（1）'])
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('分类模型混淆矩阵')
    plt.tight_layout()
    plt.show()


def prepare_cls_data(config, file_path):
    """准备分类任务数据"""
    print("===== 分类任务数据准备阶段 =====")
    try:
        graph_data_list, original_df, _, _ = load_and_preprocess_data(
            file_path=file_path,
            for_prediction=False,
            augment=False
        )
        print(f"数据加载完成：共{len(graph_data_list)}个图样本")
    except Exception as e:
        raise ValueError(f"数据加载失败：{str(e)}")

    # 查看类别分布
    class_labels = np.array([data.class_label.item() for data in graph_data_list])
    class_counts = pd.Series(class_labels).value_counts()
    print(f"\n类别分布：")
    print(f"有波长样本（class=1）：{class_counts.get(1, 0)} 个（{class_counts.get(1, 0) / len(graph_data_list):.1%}）")
    print(f"无波长样本（class=0）：{class_counts.get(0, 0)} 个（{class_counts.get(0, 0) / len(graph_data_list):.1%}）")

    # 分层划分训练/验证集
    train_data, val_data = train_test_split(
        graph_data_list, test_size=0.2, random_state=42, stratify=class_labels
    )
    print(f"划分完成：训练集{len(train_data)}个 | 验证集{len(val_data)}个")

    # 创建DataLoader
    train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_data, batch_size=config.batch_size, shuffle=False, drop_last=False)

    # 验证数据维度
    batch_sample = next(iter(train_loader))
    print(f"\nDataLoader维度验证：")
    print(f"节点特征：{batch_sample.x.shape}（预期：[total_atoms, 20]）")
    print(f"边特征：{batch_sample.edge_attr.shape}（预期：[total_edges, 6]）")  # 新增验证
    print(f"全局特征：{batch_sample.global_feat.shape}（预期：[batch_size, 8]）")
    print(f"类别标签：{batch_sample.class_label.shape}（预期：[batch_size]）")

    return train_loader, val_loader


# def main():
#     config = Config()
#     file_path = r"D:\桌面\第一篇论文准备工作\所有的代码\全部数据.xlsx"
#
#     print(f"===== 二分类模型初始化 =====")
#     print(f"设备：{'GPU' if config.device.type == 'cuda' else 'CPU'}")
#
#     # 准备分类数据
#     try:
#         train_loader, val_loader = prepare_cls_data(config, file_path)
#     except Exception as e:
#         print(f"数据准备失败：{str(e)}")
#         return
#
#     # 训练分类模型
#     try:
#         best_cls_model = train_cls_model(train_loader, val_loader, config)
#     except Exception as e:
#         print(f"模型训练失败：{str(e)}")
#         return
#
#     # 最终评估+绘制混淆矩阵
#     final_metrics = evaluate_cls_model(best_cls_model, val_loader, config.device)
#     print("\n===== 最终评估结果 =====")
#     print(f"准确率：{final_metrics['acc']:.4f}")
#     print(f"F1分数：{final_metrics['f1']:.4f}")
#     print(f"AUC值：{final_metrics['auc']:.4f}")
#     print(f"Precision：{final_metrics['precision']:.4f}")
#     plot_confusion_matrix(final_metrics['trues'], final_metrics['preds'])
def main():
    config = Config()
    file_path = r"D:\桌面\第一篇论文准备工作\所有的代码\全部数据.xlsx"

    # 1. 载入全部数据
    print("===== 开始五折交叉验证数据准备 =====")
    graph_data_list, _, _, _ = load_and_preprocess_data(file_path=file_path)

    # 提取标签用于分层抽样
    labels = np.array([data.class_label.item() for data in graph_data_list])

    # 2. 初始化五折交叉验证
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    all_fold_metrics = []  # 记录每一折的最终表现

    for fold, (train_idx, val_idx) in enumerate(skf.split(graph_data_list, labels)):
        print(f"\n\n{'=' * 20} 第 {fold + 1} 折 (Fold {fold + 1}) {'=' * 20}")

        # 划分本折数据
        train_data = [graph_data_list[i] for i in train_idx]
        val_data = [graph_data_list[i] for i in val_idx]

        train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=config.batch_size, shuffle=False)

        # 更新本折模型保存路径，避免覆盖
        config.model_save_path = f"best_model_fold_{fold + 1}.pth"

        # 3. 训练本折模型
        best_model = train_cls_model(train_loader, val_loader, config)

        # 4. 评估本折最优模型
        metrics = evaluate_cls_model(best_model, val_loader, config.device)
        all_fold_metrics.append(metrics)

        print(f"第 {fold + 1} 折结果: Acc={metrics['acc']:.4f}, F1={metrics['f1']:.4f}, AUC={metrics['auc']:.4f}")

    # 5. 计算并打印五折平均指标
    print_final_cv_summary(all_fold_metrics)


def print_final_cv_summary(metrics_list):
    """计算并汇总五折实验的平均值和标准差"""
    accs = [m['acc'] for m in metrics_list]
    f1s = [m['f1'] for m in metrics_list]
    aucs = [m['auc'] for m in metrics_list]
    precs = [m['precision'] for m in metrics_list]

    print(f"\n\n{'#' * 20} 五折交叉验证最终汇总 {'#' * 20}")
    print(f"准确率 (Accuracy):  {np.mean(accs):.4f} ± {np.std(accs):.4f}")
    print(f"F1分数 (F1-score):  {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
    print(f"AUC值 (ROC-AUC):    {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    print(f"精确率 (Precision): {np.mean(precs):.4f} ± {np.std(precs):.4f}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"程序运行失败：{str(e)}")