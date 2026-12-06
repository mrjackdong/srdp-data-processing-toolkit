from rdkit import Chem
from rdkit.Chem import AllChem
import pandas as pd
from pathlib import Path
import time
import re
import tkinter as tk
from tkinter import filedialog

# 1. 读取数据
BASE_DIR = Path(__file__).resolve().parent
root = tk.Tk()
root.withdraw()
try:
    selected_files = filedialog.askopenfilenames(
        title="选择要导入的 CSV 文件",
        filetypes=[("CSV 文件", "*.csv")],
    )
finally:
    root.destroy()

if not selected_files:
    raise SystemExit("未选择输入文件，程序已退出。")

dataframes = []
for file_path in selected_files:
    part_df = pd.read_csv(file_path, encoding='utf-8-sig')
    part_df.rename(
        columns={
            '标准SMILES': 'std_smi',
            '标准Canonical SMILES': 'std_smi',
        },
        inplace=True,
    )
    if 'std_smi' not in part_df.columns:
        raise ValueError(f"文件 {file_path} 缺少 std_smi 列")
    if part_df.columns.tolist().count('std_smi') > 1:
        raise ValueError(f"文件 {file_path} 包含多个标准 SMILES 列")
    dataframes.append(part_df)

df = pd.concat(dataframes, ignore_index=True)
print(f"--- 数据合并成功，共 {len(df)} 行 ---")

# 2. 提取分子指纹
fingerprints = []
valid_indices = []

for index, row in df.iterrows():
    smiles = row.get('std_smi') 
    name = row.get('英文名', f"分子_{index}") # 如果没名字就自动编号
    
    # 跳过空值
    if pd.isna(smiles) or str(smiles).lower() == 'nan':
        continue
        
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print(f"解析失败: {name}")
        continue
        
    # 提取 ECFP4 指纹 (2048位)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    fingerprints.append(list(fp))
    valid_indices.append(index)

# 3. 组装并导出 CSV
# 只保留成功提取的数据
df_valid = df.loc[valid_indices].copy()
fp_df = pd.DataFrame(fingerprints)
fp_df.columns = [f'fp_{i}' for i in range(2048)]

# 把名字、SMILES 和 2048维指纹拼在一起
result_df = pd.concat([df_valid[['英文名', 'std_smi']].reset_index(drop=True), fp_df], axis=1)

# 保存文件 (同样保存到脚本所在文件夹)
output_file = BASE_DIR / "2D_Morgan_Fingerprints.csv"
result_df.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"\n成功！共提取 {len(result_df)} 个分子的指纹，已保存至 {output_file}")