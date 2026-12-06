"""Calculate all atom-centered bond angles in one or more MOL files.

Usage:
    python CalculateAngel.py [mol-file-or-directory] [-o output-directory]

When no input is supplied, all MOL files beside this script are processed.
Each molecule is written to its own named CSV in the output directory.
"""

import argparse
import csv
from itertools import combinations
from pathlib import Path

# RDKit 用于读取 MOL 分子及坐标，并依据原子索引计算三维键角。
from rdkit import Chem
from rdkit.Chem import rdMolTransforms


# 脚本所在目录作为默认输入目录。
SCRIPT_DIR = Path(__file__).resolve().parent
# CSV 列名保持固定，便于生成统一格式的结果文件。
FIELDNAMES = [
    "分子文件",
    "中心原子序号",
    "中心原子元素",
    "邻接原子1序号",
    "邻接原子1元素",
    "邻接原子2序号",
    "邻接原子2元素",
    "键角（度）",
]


def mol_files_from(input_path):
    """Return MOL files from a file path or a directory."""
    input_path = input_path.expanduser().resolve()
    if input_path.is_file():
        # 单文件输入时只接受 MOL 格式，避免误读其他分子文件。
        if input_path.suffix.lower() != ".mol":
            raise ValueError("输入文件必须是 .mol 文件：{}".format(input_path))
        return [input_path]
    if input_path.is_dir():
        # 对目录中的文件按路径排序，使批量处理顺序稳定且可复现。
        return sorted(
            path for path in input_path.glob("*") if path.is_file() and path.suffix.lower() == ".mol"
        )
    raise FileNotFoundError("找不到输入路径：{}".format(input_path))


def calculate_mol_angles(mol_path):
    """Return one row for every pair of bonded neighbors around each atom."""
    # removeHs=False 保留 MOL 文件中的氢原子，使其也参与键角统计。
    mol = Chem.MolFromMolFile(str(mol_path), removeHs=False)
    if mol is None:
        raise ValueError("无法解析 MOL 文件：{}".format(mol_path))
    if mol.GetNumConformers() == 0:
        raise ValueError("MOL 文件缺少原子坐标，无法计算键角：{}".format(mol_path))

    # 键角计算基于 MOL 文件中的首个三维构象。
    conformer = mol.GetConformer()
    rows = []
    for center in mol.GetAtoms():
        # 获取中心原子的直接邻接原子；只有成键原子才参与键角计算。
        neighbors = list(center.GetNeighbors())
        # combinations 会从邻接原子中两两组合，不重复且不考虑配对顺序。
        for atom1, atom2 in combinations(neighbors, 2):
            # RDKit 计算的是 atom1-center-atom2 构成的夹角，单位为度。
            angle = rdMolTransforms.GetAngleDeg(
                conformer, atom1.GetIdx(), center.GetIdx(), atom2.GetIdx()
            )
            rows.append(
                {
                    # RDKit 的原子索引从 0 开始；CSV 中转换为更常用的从 1 开始编号。
                    "分子文件": mol_path.name,
                    "中心原子序号": center.GetIdx() + 1,
                    "中心原子元素": center.GetSymbol(),
                    "邻接原子1序号": atom1.GetIdx() + 1,
                    "邻接原子1元素": atom1.GetSymbol(),
                    "邻接原子2序号": atom2.GetIdx() + 1,
                    "邻接原子2元素": atom2.GetSymbol(),
                    # 保留四位小数，减少浮点数精度噪声。
                    "键角（度）": round(angle, 4),
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description="读取 MOL 文件并导出各原子的键角到 CSV。")
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=SCRIPT_DIR,
        # 未传入输入路径时，默认处理脚本所在目录下的 MOL 文件。
        help="一个 .mol 文件或包含 .mol 文件的目录（默认：脚本所在目录）",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="CSV 输出目录（默认：输入文件所在目录的 BondAngles 文件夹）",
    )
    args = parser.parse_args()

    mol_paths = mol_files_from(args.input)
    if not mol_paths:
        parser.error("输入目录中没有 .mol 文件：{}".format(args.input))

    # 未指定输出目录时，统一输出到输入文件所在目录的 BondAngles 子目录。
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else (mol_paths[0].parent / "BondAngles").resolve()
    )

    # 先完成全部分子的计算，再集中写入 CSV，便于区分计算异常。
    results = []
    for mol_path in mol_paths:
        results.append((mol_path, calculate_mol_angles(mol_path)))

    # 创建输出目录，并使用带 BOM 的 UTF-8 编码，以兼容中文表头的 Excel 读取。
    output_dir.mkdir(parents=True, exist_ok=True)
    total_angles = 0
    for mol_path, rows in results:
        # 按分子文件名生成独立 CSV，避免不同分子的结果互相覆盖。
        output_path = output_dir / "{}_bond_angles.csv".format(mol_path.stem)
        with output_path.open("w", newline="", encoding="utf-8-sig") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        total_angles += len(rows)
        print("已导出 {} 个键角：{}".format(len(rows), output_path))

    print("共处理 {} 个 MOL 文件，导出 {} 个键角。".format(
        len(mol_paths), total_angles
    ))


if __name__ == "__main__":
    main()