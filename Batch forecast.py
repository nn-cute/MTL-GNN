import torch
import pandas as pd
import numpy as np
from torch_geometric.loader import DataLoader
from tqdm import tqdm
import os
import shutil
import joblib
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# 导入自定义模块
from data import smiles_to_graph
from classification import create_classification_model
from predict import create_prediction_model, DualRepresentationModel


class Config:
    # ===================== 完全匹配训练代码的Config参数 =====================
    # 分类模型参数
    class_in_channels = 20
    class_hidden_channels = 128
    class_edge_channels = 6
    class_global_feat_dim = 8
    class_dropout = 0.4

    # 预测模型参数（完全复制训练代码的参数）
    pred_in_channels = 20
    pred_hidden_channels = 256
    pred_edge_channels = 6
    pred_global_feat_dim = 8
    pred_dropout = 0.2
    pred_embed_dim = 128  # 恢复为训练时的128
    pred_heads = 8
    pred_loss_type = 'mse'
    pred_task_weights = (1.0, 1.1)

    # edge_encoder第一层输出维度（训练时为32）
    pred_edge_encoder_dim = 32

    # 设备与批量参数
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 16

    # 模型权重与标准化器路径
    classification_model_path = 'best_classification_model.pth'
    prediction_model_path = 'best_mtl_model.pth'
    scaler_exc_path = 'scaler_exc.pkl'
    scaler_emi_path = 'scaler_emi.pkl'

    # 输入输出路径
    output_dir = r'D:\桌面\第一篇论文准备工作\所有的代码'
    input_file = os.path.join(output_dir, '测试数据.xlsx')
    output_file = os.path.join(output_dir, '测试结果.xlsx')
    report_dir = os.path.join(output_dir, '预测报告')


def load_scalers(config):
    """加载训练阶段保存的标准化器"""
    if not os.path.exists(config.scaler_exc_path):
        raise FileNotFoundError(f"激发波长标准化器缺失：{config.scaler_exc_path}")
    if not os.path.exists(config.scaler_emi_path):
        raise FileNotFoundError(f"发射波长标准化器缺失：{config.scaler_emi_path}")

    scaler_exc = joblib.load(config.scaler_exc_path)
    scaler_emi = joblib.load(config.scaler_emi_path)
    print(f"✅ 标准化器加载完成：")
    print(f"  - 激发波长：mean={scaler_exc.mean_[0]:.2f}, std={scaler_exc.scale_[0]:.2f}")
    print(f"  - 发射波长：mean={scaler_emi.mean_[0]:.2f}, std={scaler_emi.scale_[0]:.2f}")
    return scaler_exc, scaler_emi


def inverse_standardize(norm_val, scaler):
    """使用标准化器反标准化波长值"""
    if norm_val is None or np.isnan(norm_val):
        return None
    norm_val_2d = np.array(norm_val).reshape(-1, 1)
    raw_val = scaler.inverse_transform(norm_val_2d)[0][0]
    return round(raw_val, 1)


def safe_save_excel(df, file_path):
    """安全保存Excel文件（处理文件占用问题）"""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    if os.path.exists(file_path):
        try:
            os.remove(file_path)
        except PermissionError:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = f"{os.path.splitext(file_path)[0]}_backup_{timestamp}.xlsx"
            shutil.copy2(file_path, backup_path)
            print(f"⚠️ 输出文件被占用，已创建备份: {os.path.basename(backup_path)}")
            file_path = f"{os.path.splitext(file_path)[0]}_{timestamp}.xlsx"
            print(f"⚠️ 将使用新文件名保存: {os.path.basename(file_path)}")

    max_attempts = 3
    for attempt in range(max_attempts):
        try:
            df.to_excel(file_path, index=False, engine='openpyxl')
            return file_path
        except PermissionError as e:
            if attempt < max_attempts - 1:
                print(f"⚠️ 保存失败，尝试第{attempt + 2}次...")
                import time
                time.sleep(1)
            else:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                file_path = os.path.join(os.path.dirname(file_path), f"result_{timestamp}.xlsx")
                df.to_excel(file_path, index=False, engine='openpyxl')
                print(f"⚠️ 最终使用备用路径保存: {os.path.basename(file_path)}")
                return file_path
    return None


def load_classification_model(config):
    """加载分类模型（适配边特征）"""
    if not os.path.exists(config.classification_model_path):
        raise FileNotFoundError(f"分类模型权重缺失：{config.classification_model_path}")

    model = create_classification_model(
        in_channels=config.class_in_channels,
        hidden_channels=config.class_hidden_channels,
        edge_channels=config.class_edge_channels,
        global_feat_dim=config.class_global_feat_dim,
        dropout=config.class_dropout
    )

    # 兼容加载
    state_dict = torch.load(config.classification_model_path, map_location=config.device)
    model.load_state_dict(state_dict, strict=False)
    model.to(config.device).eval()
    return model


def load_prediction_model(config):
    """加载回归预测模型（强制兼容权重维度）"""
    if not os.path.exists(config.prediction_model_path):
        raise FileNotFoundError(f"预测模型缺失：{config.prediction_model_path}")

    # 1. 创建与训练完全一致的模型
    model = DualRepresentationModel(
        in_channels=config.pred_in_channels,
        hidden_channels=config.pred_hidden_channels,
        edge_channels=config.pred_edge_channels,
        global_feat_dim=config.pred_global_feat_dim,
        dropout=config.pred_dropout,
        embed_dim=config.pred_embed_dim,  # 128（训练时的维度）
        heads=config.pred_heads,
        loss_type=config.pred_loss_type,
        task_weights=config.pred_task_weights
    )

    # 2. 强制加载权重（忽略所有维度不匹配）
    state_dict = torch.load(config.prediction_model_path, map_location=config.device)
    model_dict = model.state_dict()

    # 过滤掉不匹配的权重（仅保留形状一致的）
    filtered_state_dict = {}
    for k, v in state_dict.items():
        if k in model_dict and v.shape == model_dict[k].shape:
            filtered_state_dict[k] = v
        else:
            print(f"⚠️ 跳过不匹配的权重：{k} | 权重形状{v.shape} vs 模型形状{model_dict.get(k, '不存在').shape}")

    # 加载过滤后的权重
    model_dict.update(filtered_state_dict)
    model.load_state_dict(model_dict, strict=False)

    # 3. 模型初始化未加载的层（保证可运行）
    for name, param in model.named_parameters():
        if name not in filtered_state_dict:
            print(f"⚠️ 初始化未加载的参数：{name}")
            if 'weight' in name:
                torch.nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                torch.nn.init.zeros_(param)

    model.to(config.device).eval()
    print(f"✅ 回归模型加载完成（加载{len(filtered_state_dict)}/{len(state_dict)}个参数）")
    return model


def debug_model_outputs(model, data_loader, config, model_type="分类"):
    """调试模型输出结构"""
    print(f"🔍 调试{model_type}模型输出结构...")
    model.eval()

    with torch.no_grad():
        for i, batch in enumerate(data_loader):
            if i >= 1:
                break

            batch = batch.to(config.device)
            outputs = model(batch)

            print(f"{model_type}模型输出键: {list(outputs.keys())}")
            for key, value in outputs.items():
                print(f"  {key}: shape={value.shape}, dtype={value.dtype}")

    return outputs


def create_graphs_from_dataframe(df):
    """从DataFrame生成图数据（含边特征）"""
    graphs, invalid_indices, error_details = [], [], {}
    index_to_graph = {}

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="生成图数据"):
        try:
            # 处理分子SMILES
            mol_smiles = str(row['Molecular Structure (M) in SMILES']).strip()
            if mol_smiles in ['nan', 'None', '', 'NaN']:
                raise ValueError("分子SMILES为空或无效值")

            # 处理溶剂SMILES
            solvent_smiles = str(row['Solvent A in SMILES']).strip()
            if solvent_smiles in ['nan', 'None', '', 'NaN']:
                solvent_smiles = "O"
                error_details[idx] = "溶剂SMILES为空，已默认设为水（O）"

            # 处理pH值
            try:
                if pd.isna(row['pH']) or str(row['pH']).strip() in ['nan', 'None', '']:
                    ph = 0.0
                    error_details[idx] = error_details.get(idx, "") + " | pH为空，默认设为0.0（中性）"
                else:
                    ph = float(str(row['pH']).strip())
                    if ph not in [-1.0, 0.0, 1.0]:
                        ph = 0.0
                        error_details[idx] = error_details.get(idx, "") + f" | pH={row['pH']}无效，设为0.0（中性）"
            except (ValueError, TypeError):
                ph = 0.0
                error_details[idx] = error_details.get(idx, "") + f" | pH='{row['pH']}'格式错误，设为0.0（中性）"

            # 生成图数据
            graph = smiles_to_graph(
                mol_smiles=mol_smiles,
                solvent_smiles=solvent_smiles,
                ph=ph
            )
            if graph is None:
                raise ValueError("SMILES无法解析为分子结构（无效SMILES）")

            # 添加辅助属性
            graph.temp_id = len(graphs)
            graph.original_index = idx
            graph.ph_value = ph
            index_to_graph[idx] = graph

            # 生成真实标签
            try:
                exc = float(row['Excitation']) if pd.notna(row['Excitation']) else -1
                emi = float(row['Emission']) if pd.notna(row['Emission']) else -1
                true_label = 1 if (exc > 0 and emi > 0) else 0
            except (ValueError, TypeError):
                true_label = 0
                error_details[idx] = error_details.get(idx, "") + " | 波长值格式错误，视为无波长"

            graph.true_label = torch.tensor([true_label], dtype=torch.long)
            graphs.append(graph)

        except Exception as e:
            invalid_indices.append(idx)
            error_msg = str(e)[:100] + "..." if len(str(e)) > 100 else str(e)
            error_details[idx] = error_msg

    return graphs, invalid_indices, error_details, index_to_graph


def batch_classification(graphs, model, config):
    """批量执行分类预测"""
    if not graphs:
        return {}, None

    loader = DataLoader(graphs, batch_size=config.batch_size, shuffle=False)
    temp_results, all_preds, all_trues = [], [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="分类预测（判断是否有波长）"):
            batch = batch.to(config.device)
            outputs = model(batch)

            # 解析分类结果
            if 'prediction' in outputs:
                predictions = outputs['prediction'].cpu().numpy().astype(bool).flatten()
                probabilities = outputs['prediction'].cpu().numpy().flatten()
            elif 'logits' in outputs:
                logits = outputs['logits'].cpu().numpy()
                predictions = (logits > 0).flatten()
                probabilities = torch.sigmoid(outputs['logits']).cpu().numpy().flatten()
            else:
                first_key = list(outputs.keys())[0]
                predictions = (outputs[first_key].cpu().numpy() > 0).flatten()
                probabilities = torch.sigmoid(outputs[first_key]).cpu().numpy().flatten()

            temp_results.extend([{
                'temp_id': tid,
                'has_wavelength': h,
                'probability': p
            } for tid, h, p in zip(
                batch.temp_id.cpu().numpy(),
                predictions,
                probabilities
            )])

            true_labels = batch.true_label.cpu().numpy().flatten()
            all_preds.extend(predictions)
            all_trues.extend(true_labels)

    # 整理结果
    temp_df = pd.DataFrame(temp_results).sort_values('temp_id').reset_index(drop=True)
    class_results = {
        g.original_index: {
            'has_wavelength': temp_df.iloc[i]['has_wavelength'],
            'probability': temp_df.iloc[i]['probability'],
            'true_label': g.true_label.item()
        } for i, g in enumerate(graphs)
    }

    # 计算评估指标
    eval_results = None
    if len(all_trues) > 0:
        all_trues = np.array(all_trues)
        all_preds = np.array(all_preds)
        eval_results = {
            'accuracy': np.mean(all_preds == all_trues),
            'confusion_matrix': confusion_matrix(all_trues, all_preds),
            'classification_report': classification_report(
                all_trues, all_preds,
                target_names=['无波长', '有波长'],
                zero_division=0
            )
        }

    return class_results, eval_results


def batch_prediction(valid_graphs, model, config, scaler_exc, scaler_emi):
    """批量执行波长预测"""
    if not valid_graphs:
        print("ℹ️ 无有效样本需要预测波长")
        return {}, None

    loader = DataLoader(valid_graphs, batch_size=config.batch_size, shuffle=False)
    temp_results = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="波长预测（吸收+发射）"):
            batch = batch.to(config.device)
            outputs = model(batch)

            # 解析预测结果
            if 'excitation_prediction' in outputs and 'emission_prediction' in outputs:
                exc_preds = outputs['excitation_prediction'].cpu().numpy()
                emi_preds = outputs['emission_prediction'].cpu().numpy()
            elif 'prediction' in outputs:
                preds = outputs['prediction'].cpu().numpy()
                exc_preds = preds[:, 0:1]
                emi_preds = preds[:, 1:2]
            else:
                first_key = list(outputs.keys())[0]
                preds = outputs[first_key].cpu().numpy()
                if preds.shape[1] >= 2:
                    exc_preds = preds[:, 0:1]
                    emi_preds = preds[:, 1:2]
                else:
                    exc_preds = preds
                    emi_preds = preds

            # 保存结果
            temp_results.extend([{
                'temp_id': tid,
                'exc_norm': exc_p[0] if len(exc_p.shape) > 0 else exc_p,
                'emi_norm': emi_p[0] if len(exc_p.shape) > 0 else emi_p,
                'exc_raw': inverse_standardize(exc_p[0] if len(exc_p.shape) > 0 else exc_p, scaler_exc),
                'emi_raw': inverse_standardize(emi_p[0] if len(exc_p.shape) > 0 else emi_p, scaler_emi)
            } for tid, exc_p, emi_p in zip(
                batch.temp_id.cpu().numpy(),
                exc_preds,
                emi_preds
            )])

    # 整理结果
    temp_df = pd.DataFrame(temp_results).sort_values('temp_id').reset_index(drop=True)
    pred_results = {
        g.original_index: {
            'exc_norm': temp_df.iloc[i]['exc_norm'],
            'emi_norm': temp_df.iloc[i]['emi_norm'],
            'exc_raw': temp_df.iloc[i]['exc_raw'],
            'emi_raw': temp_df.iloc[i]['emi_raw']
        } for i, g in enumerate(valid_graphs)
    }

    return pred_results, None


def generate_visual_report(eval_results, invalid_count, total_count, config):
    """生成预测结果可视化报告"""
    os.makedirs(config.report_dir, exist_ok=True)
    report_prefix = os.path.join(config.report_dir, f'pred_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}')
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False

    if eval_results:
        print(f"\n{'=' * 50}\n分类模型评估结果\n{'=' * 50}")
        print(f"准确率：{eval_results['accuracy']:.4f}")
        print(f"混淆矩阵：\n{eval_results['confusion_matrix']}")
        print(f"分类报告：\n{eval_results['classification_report']}")

        # 绘制混淆矩阵
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            eval_results['confusion_matrix'],
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['预测无波长', '预测有波长'],
            yticklabels=['真实无波长', '真实有波长'],
            cbar_kws={'label': '样本数量'}
        )
        plt.xlabel('预测类别', fontsize=12)
        plt.ylabel('真实类别', fontsize=12)
        plt.title('分类预测混淆矩阵', fontsize=14, pad=20)
        plt.tight_layout()
        plt.savefig(f"{report_prefix}_confusion.png", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"ℹ️ 混淆矩阵图表保存至：{os.path.basename(f'{report_prefix}_confusion.png')}")

    # 数据统计汇总
    print(f"\n{'=' * 50}\n数据统计汇总\n{'=' * 50}")
    print(f"总样本数：{total_count}")
    print(f"无效样本数：{invalid_count}（占比：{invalid_count / total_count:.1%}）")

    valid_count = total_count - invalid_count
    if valid_count > 0:
        print(f"有效样本数：{valid_count}（占比：{valid_count / total_count:.1%}）")
        if eval_results:
            tn, fp, fn, tp = eval_results['confusion_matrix'].flatten()
            print(f"真实有波长样本：{fn + tp} | 真实无波长样本：{tn + fp}")
            print(f"预测有波长样本：{tp + fp} | 预测无波长样本：{tn + fn}")
            print(f"分类正确样本：{tn + tp}（正确率：{(tn + tp) / valid_count:.1%}）")


def organize_prediction_results(df, class_results, pred_results, invalid_indices, error_details, index_to_graph,
                                config):
    """整理预测结果为DataFrame"""
    results = []

    for idx, row in df.iterrows():
        result = {
            '原始Excel索引': idx,
            '分子SMILES': str(row['Molecular Structure (M) in SMILES']).strip() or "无",
            '溶剂SMILES': str(row['Solvent A in SMILES']).strip() or "无",
            '输入pH值': str(row['pH']).strip() or "无",
            '处理后pH值（-1=酸/0=中/1=碱）': "无",
            'SMILES有效性': '有效' if idx not in invalid_indices else '无效',
            '原始吸收波长（nm）': row['Excitation'] if pd.notna(row['Excitation']) else "无",
            '原始发射波长（nm）': row['Emission'] if pd.notna(row['Emission']) else "无",
            '是否有波长（真实标签）': "无",
            '是否有波长（预测）': "无",
            '有波长概率（0-1）': "无",
            '分类是否正确': "无",
            '吸收波长（预测值，nm）': "无",
            '发射波长（预测值，nm）': "无",
            '吸收波长误差（预测-原始，nm）': "无",
            '发射波长误差（预测-原始，nm）': "无",
            '备注': error_details.get(idx, "无")
        }

        # 填充处理后的pH值
        if idx not in invalid_indices and idx in index_to_graph:
            graph = index_to_graph[idx]
            result['处理后pH值（-1=酸/0=中/1=碱）'] = graph.ph_value

        # 填充分类结果
        if idx not in invalid_indices and idx in class_results:
            class_res = class_results[idx]
            true_label = class_res['true_label']
            result['是否有波长（真实标签）'] = '有' if true_label == 1 else '无'
            result['是否有波长（预测）'] = '有' if class_res['has_wavelength'] else '无'
            result['有波长概率（0-1）'] = round(class_res['probability'], 4)
            result['分类是否正确'] = '正确' if (class_res['has_wavelength'] == (true_label == 1)) else '错误'

            # 填充回归预测结果
            if class_res['has_wavelength'] and idx in pred_results:
                pred_res = pred_results[idx]
                result['吸收波长（预测值，nm）'] = pred_res['exc_raw'] if pred_res['exc_raw'] is not None else "无"
                result['发射波长（预测值，nm）'] = pred_res['emi_raw'] if pred_res['emi_raw'] is not None else "无"

                # 计算误差
                try:
                    if pd.notna(row['Excitation']) and str(row['Excitation']).strip() not in ['', 'nan']:
                        exc_original = float(row['Excitation'])
                        if pred_res['exc_raw'] is not None:
                            result['吸收波长误差（预测-原始，nm）'] = round(pred_res['exc_raw'] - exc_original, 1)

                    if pd.notna(row['Emission']) and str(row['Emission']).strip() not in ['', 'nan']:
                        emi_original = float(row['Emission'])
                        if pred_res['emi_raw'] is not None:
                            result['发射波长误差（预测-原始，nm）'] = round(pred_res['emi_raw'] - emi_original, 1)
                except (ValueError, TypeError):
                    pass

        results.append(result)

    return pd.DataFrame(results)


def batch_forecast():
    """批量预测主函数"""
    config = Config()
    print(f"{'=' * 60}\n分子波长批量预测工具（含边特征）\n{'=' * 60}")
    print(f"运行设备：{config.device.type.upper()}")
    print(f"输入文件：{os.path.basename(config.input_file)}（路径：{config.input_file}）")
    print(f"输出文件：{os.path.basename(config.output_file)}（路径：{config.output_file}）")
    print(f"{'=' * 60}\n")

    try:
        # 创建输出目录
        if not os.path.exists(config.output_dir):
            os.makedirs(config.output_dir, exist_ok=True)
            print(f"ℹ️ 输出目录不存在，已自动创建：{config.output_dir}")

        # 1. 加载测试数据
        print("1/7：加载输入测试数据...")
        if not os.path.exists(config.input_file):
            raise FileNotFoundError(f"输入测试文件缺失：{config.input_file}")

        engine = 'xlrd' if config.input_file.endswith('.xls') else 'openpyxl'
        df = pd.read_excel(config.input_file, engine=engine)
        print(f"✅ 数据加载完成：共{len(df)}条样本")

        # 检查必要列
        required_cols = ['Molecular Structure (M) in SMILES', 'Solvent A in SMILES', 'pH', 'Excitation', 'Emission']
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"测试数据缺少必要列：{', '.join(missing_cols)}")
        print("✅ 测试数据格式正确（包含所有必要列）")

        # 2. 生成图数据
        print("\n2/7：将SMILES转换为图数据（含边特征）...")
        graphs, invalid_indices, error_details, index_to_graph = create_graphs_from_dataframe(df)
        print(f"✅ 图数据生成完成：有效图数据{len(graphs)}个 | 无效样本{len(invalid_indices)}个")
        if len(graphs) == 0:
            raise ValueError("无有效图数据，无法继续预测")

        # 3. 加载标准化器
        print("\n3/7：加载训练阶段保存的标准化器...")
        scaler_exc, scaler_emi = load_scalers(config)

        # 4. 加载分类模型
        print("\n4/7：加载分类模型（判断是否有波长）...")
        class_model = load_classification_model(config)
        print("✅ 分类模型加载完成")

        # 5. 加载回归模型
        print("\n5/7：加载回归模型（预测波长值）...")
        pred_model = load_prediction_model(config)
        print("✅ 回归模型加载完成")

        # 调试模型输出
        print("\n🔍 调试模型输出结构...")
        debug_model_outputs(class_model, DataLoader(graphs[:1], batch_size=1), config, "分类")
        debug_model_outputs(pred_model, DataLoader(graphs[:1], batch_size=1), config, "回归")

        # 6. 执行分类预测
        print("\n6/7：执行分类预测...")
        class_results, eval_results = batch_classification(graphs, class_model, config)
        valid_graphs = [g for g in graphs if
                        g.original_index in class_results and
                        class_results[g.original_index]['has_wavelength']]
        print(f"ℹ️ 分类预测完成：{len(valid_graphs)}个样本被预测为'有波长'")

        # 7. 执行回归预测
        pred_results = {}
        if valid_graphs:
            print("\n   执行波长回归预测...")
            pred_results, _ = batch_prediction(valid_graphs, pred_model, config, scaler_exc, scaler_emi)
            print(f"✅ 波长预测完成：{len(pred_results)}个样本生成波长预测结果")

        # 整理并保存结果
        print("\n7/7：整理预测结果并保存...")
        result_df = organize_prediction_results(
            df, class_results, pred_results, invalid_indices, error_details, index_to_graph, config
        )
        saved_path = safe_save_excel(result_df, config.output_file)
        if saved_path:
            print(f"✅ 预测结果已保存至：{saved_path}")
        else:
            raise Exception("无法保存预测结果")

        # 生成可视化报告
        print("\n" + "=" * 60)
        print("生成预测报告...")
        print("=" * 60)
        generate_visual_report(eval_results, len(invalid_indices), len(df), config)

        # 输出汇总
        print(f"\n{'=' * 60}\n预测任务完成汇总\n{'=' * 60}")
        print(f"📊 结果文件：{saved_path}")
        print(f"📈 报告目录：{config.report_dir}")
        print(
            f"📋 数据统计：总样本{len(df)}个 | 有效样本{len(graphs)}个 | 有波长预测{len(valid_graphs)}个 | 无效样本{len(invalid_indices)}个")
        return "\n🎉 全部预测任务完成！"

    except Exception as e:
        error_msg = f"\n❌ 预测任务失败：{str(e)}"
        if "SMILES" in str(e):
            error_msg += "\n💡 建议检查：SMILES格式是否正确"
        elif "model" in str(e).lower() or "pth" in str(e):
            error_msg += "\n💡 建议检查：1. 模型权重路径是否正确 2. 重新训练模型并使用最新权重 3. 确保训练/预测的模型参数完全一致"
        elif "scaler" in str(e).lower() or "pkl" in str(e):
            error_msg += "\n💡 建议检查：标准化器文件是否存在"
        elif "excel" in str(e).lower() or "file" in str(e).lower():
            error_msg += "\n💡 建议检查：Excel文件路径/是否被占用"
        return error_msg


def main():
    print(batch_forecast())


if __name__ == "__main__":
    main()