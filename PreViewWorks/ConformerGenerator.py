from rdkit import Chem
from rdkit.Chem import AllChem
import pandas as pd
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import time
import re

# 1. 选择并读取 CSV 数据
BASE_DIR = Path(__file__).resolve().parent
root = tk.Tk()
root.withdraw()
try:
    file_paths = filedialog.askopenfilenames(
        title="选择 CSV 文件",
        initialdir=BASE_DIR,
        filetypes=[("CSV 文件", "*.csv")],
    )
finally:
    root.destroy()

if not file_paths:
    raise SystemExit("未选择 CSV 文件，已取消。")

dataframes = []
for file_path in file_paths:
    data = pd.read_csv(file_path, encoding='utf-8-sig')
    smiles_columns = [column for column in ('std_smi', '标准SMILES', '标准Canonical SMILES')
                      if column in data.columns]
    if '英文名' not in data.columns or len(smiles_columns) != 1:
        raise ValueError(f"{file_path} 必须包含英文名列和一个标准 SMILES 列")
    data.rename(columns={smiles_columns[0]: 'std_smi'}, inplace=True)
    dataframes.append(data)
df = pd.concat(dataframes, ignore_index=True)


mol_list = []

print(f"--- 成功读取数据，共 {len(df)} 个分子，开始生成 3D 构象 ---")

# 2. 遍历 DataFrame 的每一行
for index, row in df.iterrows():
    # 提取英文名（用来做文件名）和 SMILES（优先用 std_smi，如果没有就用 origin_smi）
    name = row['英文名']
    smiles = row['std_smi'] 
    
    # 清理文件名中的特殊字符和空格
    safe_name = re.sub(r'[^a-zA-Z0-9_]', '_', str(name))
    
    print(f"\n正在处理 [{index+1}/{len(df)}]: {name} ...")
    
    # 3. 解析 SMILES
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        print(f"失败：{name} 的 SMILES 语法错误！")
        continue # 跳过当前分子，继续下一个
    
    # 4. 加氢
    mol = Chem.AddHs(mol)
    
    # 5. 生成 3D 构象 (ETKDGv3)
    start_time = time.time()
    embed_status = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    
    if embed_status != 0:
        print(f"失败：{name} 无法生成 3D 构象（嵌入失败）！")
        continue
        
    # 6. 力场优化 (MMFF94)
    # 建议把迭代次数拉高一点，不然像大环分子很容易未收敛
    ff_status = AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    
    cost_time = time.time() - start_time
    
    # 7. 判定并保存
    if ff_status == -1:
        print(f"失败：{name} 力场优化失败！耗时 {cost_time:.2f}s")
    else:
        # 不管是否完美收敛，都保存文件
        filename = f"{safe_name}.mol"
        Chem.MolToMolFile(mol, filename)
        
        # 把生成好的 mol 对象存进列表里（后续计算特征用）
        mol_list.append(mol)
        
        if ff_status == 1:
            print(f"成功但未完全收敛: {name} - 已保存 {filename} - 耗时 {cost_time:.2f}s")
        else:
            print(f"完美收敛: {name} - 已保存 {filename} - 耗时 {cost_time:.2f}s")

print(f"\n--- 处理完成！共成功生成 {len(mol_list)} 个分子的 3D 构象 ---")