import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.rdmolops import GetAdjacencyMatrix
import warnings
from sklearn.preprocessing import StandardScaler

# 忽略RDKit警告
warnings.filterwarnings("ignore", category=UserWarning, module="rdkit")
warnings.filterwarnings("ignore", category=DeprecationWarning)


def augment_smiles(smiles, num_augment=2):
    """SMILES数据增强（仅预测模型训练用）"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [smiles]

    augment_smiles_list = []
    for _ in range(num_augment):
        # 随机打乱原子顺序
        shuffled_smiles = AllChem.MolToSmiles(mol, doRandom=True)
        # 加氢/去氢
        mol_h = Chem.AddHs(mol)
        shuffled_h_smiles = AllChem.MolToSmiles(mol_h, doRandom=True)
        augment_smiles_list.extend([shuffled_smiles, shuffled_h_smiles])

    # 去重+保留原始SMILES
    augment_smiles_list = list(set(augment_smiles_list + [smiles]))
    return augment_smiles_list[:num_augment + 1]


def get_atom_features(atom):
    """提取原子特征（维度=20，针对荧光分子吸收/发射波长预测优化）"""
    # 1. 元素类型（独热编码：9维）
    element = atom.GetSymbol()
    elem_features = [
        1 if element == 'C' else 0,
        1 if element == 'N' else 0,
        1 if element == 'O' else 0,
        1 if element == 'S' else 0,
        1 if element == 'F' else 0,
        1 if element == 'Cl' else 0,
        1 if element == 'Br' else 0,
        1 if element == 'I' else 0,
        1 if element not in ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I'] else 0
    ]

    # 2. 基础原子属性（8维）
    atom_features = [
        atom.GetAtomicNum() / 100,  # 归一化原子序数
        atom.GetDegree(),  # 连接键数量（影响分子结构）
        atom.GetImplicitValence(),  # 隐含价电子数
        atom.GetFormalCharge(),  # 形式电荷（影响电子云分布）
        atom.GetNumRadicalElectrons(),  # 自由基电子数（影响稳定性）
        1 if atom.GetIsAromatic() else 0,  # 芳香环标记（强共轭特征）
        1 if atom.IsInRing() else 0,  # 环标记（分子刚性）
        len(atom.GetNeighbors())  # 相邻原子数（局部结构密度）
    ]

    # 荧光相关特征
    # π电子数（归一化）：参与共轭的电子数，与共轭强度直接相关
    pi_electrons = 0.0
    if atom.GetIsAromatic():
        pi_electrons = 1.0
    else:
        for bond in atom.GetBonds():
            bond_order = bond.GetBondTypeAsDouble()
            if bond_order == 2.0:  # 双键
                pi_electrons += 0.5  # 每个双键由两个原子共享，各占0.5
            elif bond_order == 3.0:  # 三键
                pi_electrons += 1.0  # 每个三键由两个原子共享，各占1.0
    pi_electrons = min(pi_electrons, 2.0)  # 上限2.0，避免极端值
    pi_electrons_norm = pi_electrons / 2.0  # 归一化到0-1

    # 共轭链位置：是否在最长共轭链上
    in_conj_chain = 0.0
    if atom.GetIsAromatic():
        in_conj_chain = 1.0
    else:
        for bond in atom.GetBonds():
            bond_order = bond.GetBondTypeAsDouble()
            if bond_order >= 2.0:  # 双键或三键
                in_conj_chain = 1.0
                break

    # 相对轨道能级（归一化）
    orbital_energy = {
        'H': 0.8, 'C': 0.6, 'N': 0.4, 'O': 0.3,
        'S': 0.5, 'F': 0.2, 'Cl': 0.4, 'Br': 0.5, 'I': 0.6
    }.get(element, 0.5)  # 未知元素设为中间值

    # 组合所有特征（总维度=9+8+3=20）
    fluo_features = [pi_electrons_norm, in_conj_chain, orbital_energy]

    return np.array(elem_features + atom_features + fluo_features, dtype=np.float32)


def get_bond_features(bond):
    """提取边（化学键）特征（维度=6，针对荧光特性优化）"""
    # 1. 键类型（独热编码：4维）
    bond_type = bond.GetBondType()
    bond_type_feat = [
        1 if bond_type == Chem.rdchem.BondType.SINGLE else 0,
        1 if bond_type == Chem.rdchem.BondType.DOUBLE else 0,
        1 if bond_type == Chem.rdchem.BondType.TRIPLE else 0,
        1 if bond_type == Chem.rdchem.BondType.AROMATIC else 0
    ]

    # 2. 键的共轭特性（1维）
    is_conjugated = 1.0 if bond.GetIsConjugated() else 0.0

    # 3. 键是否在环中（1维）
    is_in_ring = 1.0 if bond.IsInRing() else 0.0

    # 总维度=4+1+1=6
    return np.array(bond_type_feat + [is_conjugated, is_in_ring], dtype=np.float32)


def get_global_features(mol, solvent_mol, ph):
    """提取全局特征（维度=8，适配pH自定义编码：-1/0/1）"""
    # 分子描述符（4维）
    mol_desc = [
        Descriptors.MolWt(mol) / 500,  # 分子量（归一化）
        Descriptors.NumHDonors(mol),  # 氢键供体数
        Descriptors.NumHAcceptors(mol),  # 氢键受体数
        1 if Descriptors.RingCount(mol) > 0 else 0  # 含环标记
    ]

    # 溶剂描述符（3维）
    solvent_desc = [
        Descriptors.MolWt(solvent_mol) / 200,  # 溶剂分子量（归一化）
        Descriptors.NumHDonors(solvent_mol),  # 溶剂氢键供体数
        Descriptors.NumHAcceptors(solvent_mol)  # 溶剂氢键受体数
    ]

    # pH自定义编码归一化（-1→0，0→0.5，1→1.0）
    ph_norm = (ph + 1) / 2

    # 返回1D numpy数组（shape: (8,)）
    return np.array(mol_desc + solvent_desc + [ph_norm], dtype=np.float32)


def smiles_to_graph(mol_smiles, solvent_smiles="O", ph=0.0):
    """生成图数据（含边特征）"""
    # 解析SMILES
    mol = Chem.MolFromSmiles(mol_smiles)
    solvent_mol = Chem.MolFromSmiles(solvent_smiles)
    if mol is None or solvent_mol is None:
        print(f"警告：无效SMILES（分子：{mol_smiles} | 溶剂：{solvent_smiles}）")
        return None

    # 1. 节点特征（shape: [num_atoms, 20]）
    atom_features = [get_atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(np.array(atom_features), dtype=torch.float)  # 2D张量：[N, 20]

    # 2. 边索引与边特征（shape: [2, num_edges] 和 [num_edges, 6]）
    edges = []
    edge_features = []
    for bond in mol.GetBonds():
        # 获取边的两个原子索引
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        edges.append((u, v))
        edges.append((v, u))  # 无向图，添加反向边

        # 提取边特征（双向边共享同一特征）
        bond_feat = get_bond_features(bond)
        edge_features.append(bond_feat)
        edge_features.append(bond_feat)

    if edges:
        edge_index = torch.tensor(np.array(edges).T, dtype=torch.long)  # [2, E]
        edge_attr = torch.tensor(np.array(edge_features), dtype=torch.float)  # [E, 6]
    else:
        # 无键的分子（如单原子）
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 6), dtype=torch.float)

    # 3. 全局特征（shape: [1, 8]）
    global_feat = get_global_features(mol, solvent_mol, ph)
    global_feat = torch.tensor(global_feat, dtype=torch.float).unsqueeze(0)  # [1, 8]

    # 4. 图级属性
    return Data(
        x=x,  # 节点特征：[N, 20]
        edge_index=edge_index,  # 边索引：[2, E]
        edge_attr=edge_attr,  # 边特征：[E, 6]（新增）
        global_feat=global_feat,  # 全局特征：[1, 8]
        smiles=mol_smiles,
        solvent_smiles=solvent_smiles,
        ph=ph
    )


def load_and_preprocess_data(file_path, for_prediction=False, augment=False):
    """加载预处理数据（适配边特征）"""
    # 1. 读取数据
    try:
        df = pd.read_excel(file_path)
        print(f"原始数据读取成功，共 {len(df)} 行")
    except Exception as e:
        raise ValueError(f"读取数据失败：{str(e)}")

    # 2. 必要列检查
    required_cols = [
        'Molecular Structure (M) in SMILES',
        'Solvent A in SMILES',
        'pH', 'Excitation', 'Emission'
    ]
    if not set(required_cols).issubset(df.columns):
        missing = [col for col in required_cols if col not in df.columns]
        raise ValueError(f"数据缺少必要列：{missing}")

    # 3. 分类标签定义
    df['class_label'] = df.apply(
        lambda row: 1 if (pd.notna(row['Excitation']) and float(row['Excitation']) > 0)
                         and (pd.notna(row['Emission']) and float(row['Emission']) > 0)
        else 0,
        axis=1
    )

    # 初始化标准化器
    scaler_exc = None
    scaler_emi = None

    # 4. 处理数据
    if for_prediction:
        # 预测任务：只使用有效样本（class_label == 1）
        working_df = df[df['class_label'] == 1].reset_index(drop=True)
        print(f"预测任务：使用 {len(working_df)} 个有效样本")

        # 回归标签标准化
        if len(working_df) > 0:
            scaler_exc = StandardScaler()
            scaler_emi = StandardScaler()
            working_df['Excitation'] = working_df['Excitation'].fillna(working_df['Excitation'].mean())
            working_df['Emission'] = working_df['Emission'].fillna(working_df['Emission'].mean())
            working_df['Excitation_std'] = scaler_exc.fit_transform(working_df[['Excitation']])
            working_df['Emission_std'] = scaler_emi.fit_transform(working_df[['Emission']])
    else:
        # 分类任务：使用所有样本
        working_df = df
        print(f"分类任务：使用所有 {len(working_df)} 个样本")

    # 5. 打印类别分布
    class_counts = working_df['class_label'].value_counts()
    print("\n数据类别分布：")
    print(f"有效样本（class=1）：{class_counts.get(1, 0)} 个（{class_counts.get(1, 0) / len(working_df):.1%}）")
    print(f"无波长样本（class=0）：{class_counts.get(0, 0)} 个（{class_counts.get(0, 0) / len(working_df):.1%}）")

    # 6. 生成图数据（含边特征）
    graph_data_list = []
    invalid_smiles_count = 0

    for idx, row in working_df.iterrows():
        try:
            # 处理pH
            try:
                ph = float(row['pH']) if pd.notna(row['pH']) and str(row['pH']).strip() not in ['nan', ''] else 0.0
                if ph not in [-1.0, 0.0, 1.0]:
                    ph = 0.0
                    print(f"警告：样本{idx}pH值不是预期编码（-1/0/1），已设为0.0")
            except ValueError:
                ph = 0.0
                print(f"警告：样本{idx}pH值格式错误，已设为0.0")

            # 创建图数据（含边特征）
            graph = smiles_to_graph(
                mol_smiles=row['Molecular Structure (M) in SMILES'],
                solvent_smiles=row['Solvent A in SMILES'],
                ph=ph
            )
            if graph is None:
                invalid_smiles_count += 1
                continue

            # 分类标签
            graph.class_label = torch.tensor([row['class_label']], dtype=torch.long)

            # 回归标签
            if for_prediction and row['class_label'] == 1:
                graph.y = torch.tensor([
                    [row['Excitation_std'], row['Emission_std']]
                ], dtype=torch.float)

            graph_data_list.append(graph)

        except Exception as e:
            print(f"处理第 {idx} 行数据时出错: {e}")
            invalid_smiles_count += 1
            continue

    print(f"\n图数据生成完成：")
    print(f"有效图数据：{len(graph_data_list)} 个")
    print(f"无效SMILES：{invalid_smiles_count} 个")

    # 7. 数据增强
    augmented_graphs = []
    if for_prediction and augment:
        print("\n开始数据增强...")
        for graph in graph_data_list:
            if graph.class_label.item() == 1:
                augmented_smiles = augment_smiles(graph.smiles, num_augment=2)
                for smiles in augmented_smiles:
                    if smiles == graph.smiles:
                        continue
                    aug_graph = smiles_to_graph(
                        mol_smiles=smiles,
                        solvent_smiles=graph.solvent_smiles,
                        ph=graph.ph
                    )
                    if aug_graph is not None:
                        aug_graph.class_label = graph.class_label
                        aug_graph.y = graph.y
                        augmented_graphs.append(aug_graph)

        graph_data_list += augmented_graphs
        print(f"数据增强完成：新增{len(augmented_graphs)}个样本，总计{len(graph_data_list)}个")

    # 验证维度
    if graph_data_list:
        sample = graph_data_list[0]
        print(f"\n数据维度验证：")
        print(f"节点特征维度：{sample.x.shape}（预期：[N, 20]）")
        print(f"边索引维度：{sample.edge_index.shape}（预期：[2, E]）")
        print(f"边特征维度：{sample.edge_attr.shape}（预期：[E, 6]）")  # 新增验证
        print(f"全局特征维度：{sample.global_feat.shape}（预期：[1, 8]）")
        print(f"分类标签：{sample.class_label.item()}")
        if hasattr(sample, 'y') and sample.y is not None:
            print(f"回归标签维度：{sample.y.shape}（预期：[1, 2]）")

    return graph_data_list, df, scaler_exc, scaler_emi