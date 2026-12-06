r"""Interactive OpenGL viewer for 3D MOL files.

Install the viewer dependencies into the project's Conda environment with:
    conda install --prefix "E:\CodesAndProjects\VsProjects\RecogChem_" -c conda-forge pyqt=6 pyopengl

Run with a file path, or start without arguments to choose a MOL file:
    python MoleculeViewer3D.py [molecule.mol]
"""

import argparse
import math
import os
import sys
from itertools import combinations
from pathlib import Path


def prepare_windows_dll_path():
    """Make Conda-provided Qt/OpenGL DLLs visible before importing Qt."""
    if sys.platform != "win32":
        return

    conda_prefix = Path(sys.prefix)
    dll_dirs = (
        conda_prefix / "Library" / "bin",
        conda_prefix / "Library" / "lib" / "qt6" / "bin",
    )

    path_entries = os.environ.get("PATH", "").split(";")
    for dll_dir in reversed(dll_dirs):
        if dll_dir.is_dir():
            directory = str(dll_dir)
            os.add_dll_directory(directory)
            if directory not in path_entries:
                path_entries.insert(0, directory)

    os.environ["PATH"] = ";".join(path_entries)


prepare_windows_dll_path()

from OpenGL.GL import (
    GL_COLOR_BUFFER_BIT,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_MODELVIEW,
    GL_MODELVIEW_MATRIX,
    GL_PROJECTION,
    GL_PROJECTION_MATRIX,
    GL_VIEWPORT,
    glClear,
    glClearColor,
    glColor3f,
    glEnable,
    glGetDoublev,
    glGetIntegerv,
    glLoadIdentity,
    glMatrixMode,
    glPopMatrix,
    glPushMatrix,
    glRotatef,
    glTranslatef,
    glViewport,
)
from OpenGL.GLU import gluCylinder, gluNewQuadric, gluPerspective, gluProject, gluSphere
from PyQt6.QtCore import QPoint, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QPainter, QSurfaceFormat
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from rdkit import Chem
from rdkit.Chem import rdMolTransforms


# 元素颜色表：绘制球体时根据原子符号选择常见的化学元素配色。
ELEMENT_COLORS = {
    "H": (0.90, 0.92, 0.96),
    "C": (0.35, 0.38, 0.43),
    "N": (0.20, 0.38, 0.95),
    "O": (0.92, 0.16, 0.16),
    "F": (0.25, 0.78, 0.30),
    "P": (1.00, 0.48, 0.10),
    "S": (0.95, 0.80, 0.12),
    "Cl": (0.20, 0.75, 0.24),
    "Br": (0.58, 0.20, 0.12),
    "I": (0.48, 0.20, 0.64),
}
# 不同元素使用不同半径，使分子结构更接近常见的球棍模型比例。
ATOM_RADII = {"H": 0.20, "C": 0.34, "N": 0.33, "O": 0.32, "S": 0.39, "P": 0.39}
# 深色背景和高亮色分别用于默认场景及选中的原子或化学键。
BACKGROUND_COLOR = (0.055, 0.075, 0.11)
HIGHLIGHT_COLOR = (1.0, 0.72, 0.12)


def load_molecule(mol_path):
    """Read a MOL file that contains atom coordinates."""
    # 统一解析路径，避免相对路径和用户主目录路径带来的歧义。
    mol_path = Path(mol_path).expanduser().resolve()
    if not mol_path.is_file():
        raise FileNotFoundError("找不到 MOL 文件：{}".format(mol_path))
    if mol_path.suffix.lower() != ".mol":
        raise ValueError("输入文件必须是 .mol 文件：{}".format(mol_path))

    # 保留氢原子，确保屏幕显示和键角计算包含 MOL 中的全部原子。
    mol = Chem.MolFromMolFile(str(mol_path), removeHs=False)
    if mol is None:
        raise ValueError("RDKit 无法解析 MOL 文件：{}".format(mol_path))
    if mol.GetNumConformers() == 0:
        raise ValueError("MOL 文件没有原子坐标：{}".format(mol_path))
    return mol, mol_path


def atom_angle_text(mol, atom_index):
    """Format all angles for which the selected atom is the vertex."""
    atom = mol.GetAtomWithIdx(atom_index)
    # 中心原子的直接相邻原子来自 RDKit 的成键关系。
    neighbors = list(atom.GetNeighbors())
    title = "原子 {}（{}），邻接原子数：{}".format(
        atom_index + 1, atom.GetSymbol(), len(neighbors)
    )
    if len(neighbors) < 2:
        return title + "\n该原子少于两个相邻原子，没有可显示的键角。"

    conformer = mol.GetConformer()
    lines = [title, "以该原子为顶点的键角："]
    # 每两个邻接原子组成一组，以当前原子为夹角顶点。
    for atom1, atom2 in combinations(neighbors, 2):
        # GetAngleDeg 接收起点、顶点、终点三个原子的索引。
        angle = rdMolTransforms.GetAngleDeg(
            conformer, atom1.GetIdx(), atom_index, atom2.GetIdx()
        )
        lines.append(
            "原子 {} - {} - 原子 {}：{:.2f}°".format(
                atom1.GetIdx() + 1, atom_index + 1, atom2.GetIdx() + 1, angle
            )
        )
    return "\n".join(lines)


def bond_length_text(mol, bond_index):
    """Format the selected bond's endpoints, type, and length."""
    bond = mol.GetBondWithIdx(bond_index)
    atom1 = bond.GetBeginAtom()
    atom2 = bond.GetEndAtom()
    # 键长直接根据构象中两个端点原子的三维坐标计算。
    length = rdMolTransforms.GetBondLength(
        mol.GetConformer(), atom1.GetIdx(), atom2.GetIdx()
    )
    return (
        "键：原子 {}（{}）- 原子 {}（{}）\n键级：{}\n键长：{:.4f} Å".format(
            atom1.GetIdx() + 1,
            atom1.GetSymbol(),
            atom2.GetIdx() + 1,
            atom2.GetSymbol(),
            bond.GetBondType().name,
            length,
        )
    )


class MoleculeView(QOpenGLWidget):
    def __init__(self, selection_callback, parent=None):
        super().__init__(parent)
        # 选择回调用于把选中的原子键角或化学键键长显示到右侧面板。
        self.selection_callback = selection_callback
        self.mol = None
        self.mol_path = None
        self.positions = []
        self.center = (0.0, 0.0, 0.0)
        self.distance = 20.0
        self.rotation_x = 20.0
        self.rotation_y = -30.0
        self.selected_atom = None
        self.selected_bond = None
        self.quadric = None
        self.atom_screen_positions = {}
        self.bond_screen_positions = {}
        self._drag_origin = None
        self._drag_last = None
        self._dragged = False
        self.setMinimumSize(640, 480)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_molecule(self, mol, mol_path):
        self.mol = mol
        self.mol_path = mol_path
        conformer = mol.GetConformer()
        # 缓存所有原子的三维坐标，并在后续旋转、绘制和拾取中复用。
        self.positions = [
            tuple(float(value) for value in conformer.GetAtomPosition(i))
            for i in range(mol.GetNumAtoms())
        ]
        # 分子几何中心用于将模型平移到观察坐标系的中心。
        self.center = tuple(
            sum(position[axis] for position in self.positions) / len(self.positions)
            for axis in range(3)
        )
        # 根据最远原子到几何中心的距离自动估算合适的观察距离。
        max_radius = max(
            math.sqrt(sum((position[axis] - self.center[axis]) ** 2 for axis in range(3)))
            for position in self.positions
        )
        self.distance = max(8.0, max_radius * 3.0)
        self.selected_atom = None
        self.selected_bond = None
        self.update()

    def initializeGL(self):
        # 初始化时设置深色背景、深度测试和 OpenGL 二次曲面绘制器。
        glClearColor(*BACKGROUND_COLOR, 1.0)
        glEnable(GL_DEPTH_TEST)
        self.quadric = gluNewQuadric()

    def resizeGL(self, width, height):
        # 确保控件高度至少为 1，并同步设置视口和透视投影。
        height = max(height, 1)
        glViewport(0, 0, width, height)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(38.0, width / float(height), 0.1, max(self.distance * 8.0, 500.0))
        glMatrixMode(GL_MODELVIEW)

    def paintGL(self):
        # 清除上一帧的颜色和深度缓冲区。
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        # 模型视图变换依次为：平移到相机前方、绕 X/Y轴旋转、移到分子中心。
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glTranslatef(0.0, 0.0, -self.distance)
        glRotatef(self.rotation_x, 1.0, 0.0, 0.0)
        glRotatef(self.rotation_y, 0.0, 1.0, 0.0)
        glTranslatef(-self.center[0], -self.center[1], -self.center[2])

        self.atom_screen_positions = {}
        self.bond_screen_positions = {}
        if self.mol is None or self.quadric is None:
            return

        # 先绘制化学键，再绘制原子球，使原子球覆盖键的端点。
        for bond in self.mol.GetBonds():
            self._draw_bond(bond)
        for atom in self.mol.GetAtoms():
            self._draw_atom(atom)

        model_view = glGetDoublev(GL_MODELVIEW_MATRIX)
        projection = glGetDoublev(GL_PROJECTION_MATRIX)
        viewport = glGetIntegerv(GL_VIEWPORT)
        pixel_ratio = self.devicePixelRatioF()
        # 将三维原子坐标投影到二维屏幕，以支持鼠标拾取和原子编号标注。
        for atom in self.mol.GetAtoms():
            x, y, depth = gluProject(
                *self.positions[atom.GetIdx()], model_view, projection, viewport
            )
            if 0.0 <= depth <= 1.0:
                screen_point = QPoint(round(x / pixel_ratio), round((viewport[3] - y) / pixel_ratio))
                self.atom_screen_positions[atom.GetIdx()] = (screen_point, depth)

        for bond in self.mol.GetBonds():
            start = self.atom_screen_positions.get(bond.GetBeginAtomIdx())
            end = self.atom_screen_positions.get(bond.GetEndAtomIdx())
            if start and end:
                # 保存端点屏幕坐标，鼠标点击化学键时可用线段距离判断。
                self.bond_screen_positions[bond.GetIdx()] = (start[0], end[0])

        # 使用 Qt 画笔叠加绘制原子序号；氢原子不显示编号以减少视觉拥挤。
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        painter.setFont(QFont("Segoe UI", 8))
        painter.setPen(QColor(225, 233, 245))
        for atom in self.mol.GetAtoms():
            if atom.GetAtomicNum() == 1:
                continue
            screen_point, _ = self.atom_screen_positions.get(
                atom.GetIdx(), (None, None)
            )
            if screen_point is not None:
                painter.drawText(screen_point + QPoint(5, -4), str(atom.GetIdx() + 1))
        painter.end()

    def _draw_atom(self, atom):
        atom_index = atom.GetIdx()
        x, y, z = self.positions[atom_index]
        # 选中原子使用橙色高亮，否则按元素符号使用预设颜色。
        color = HIGHLIGHT_COLOR if atom_index == self.selected_atom else ELEMENT_COLORS.get(
            atom.GetSymbol(), (0.68, 0.70, 0.74)
        )
        radius = ATOM_RADII.get(atom.GetSymbol(), 0.34)
        glPushMatrix()
        glTranslatef(x, y, z)
        glColor3f(*color)
        gluSphere(self.quadric, radius, 16, 12)
        glPopMatrix()

    def _draw_bond(self, bond):
        atom1_index = bond.GetBeginAtomIdx()
        atom2_index = bond.GetEndAtomIdx()
        start = self.positions[atom1_index]
        end = self.positions[atom2_index]
        direction = tuple(end[i] - start[i] for i in range(3))
        length = math.sqrt(sum(value * value for value in direction))
        if length == 0:
            return
        # 单位化方向向量，并寻找一个垂直于化学键方向的偏移方向。
        direction = tuple(value / length for value in direction)
        perpendicular = (
            direction[1],
            -direction[0],
            0.0,
        )
        perpendicular_length = math.sqrt(sum(value * value for value in perpendicular))
        if perpendicular_length < 1e-6:
            perpendicular = (0.0, direction[2], -direction[1])
            perpendicular_length = math.sqrt(sum(value * value for value in perpendicular))
        perpendicular = tuple(value / perpendicular_length for value in perpendicular)

        bond_type = bond.GetBondType().name
        order = 2 if bond_type == "AROMATIC" else int(round(bond.GetBondTypeAsDouble()))
        # 双键和三键沿垂直方向偏移多条圆柱体；单键只绘制一条。
        if order == 2:
            offsets = (-0.10, 0.10)
        elif order >= 3:
            offsets = (-0.17, 0.0, 0.17)
        else:
            offsets = (0.0,)

        selected = self.selected_bond == bond.GetIdx()
        glColor3f(*(HIGHLIGHT_COLOR if selected else (0.67, 0.70, 0.76)))
        for offset in offsets:
            glPushMatrix()
            # 偏移圆柱中心，使多重键的各条键能够并排显示。
            glTranslatef(
                start[0] + perpendicular[0] * offset,
                start[1] + perpendicular[1] * offset,
                start[2] + perpendicular[2] * offset,
            )
            # 将默认沿 Z 轴的圆柱旋转到化学键的实际三维方向。
            angle = math.degrees(math.acos(max(-1.0, min(1.0, direction[2]))))
            rotation_axis = (-direction[1], direction[0], 0.0)
            axis_length = math.sqrt(sum(value * value for value in rotation_axis))
            if axis_length < 1e-6:
                if direction[2] < 0:
                    glRotatef(180.0, 1.0, 0.0, 0.0)
            else:
                glRotatef(
                    angle,
                    rotation_axis[0] / axis_length,
                    rotation_axis[1] / axis_length,
                    rotation_axis[2] / axis_length,
                )
            gluCylinder(self.quadric, 0.085, 0.085, length, 10, 1)
            glPopMatrix()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            # 记录拖动起点，用于区分旋转拖动和单击拾取。
            self._drag_origin = event.position().toPoint()
            self._drag_last = self._drag_origin
            self._dragged = False
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_last is not None and event.buttons() & Qt.MouseButton.LeftButton:
            point = event.position().toPoint()
            delta = point - self._drag_last
            if delta.manhattanLength() > 0:
                # 将鼠标位移转换为绕 X/Y 轴的旋转角度。
                self.rotation_y += delta.x() * 0.6
                self.rotation_x += delta.y() * 0.6
                self._drag_last = point
                # 位移超过阈值时视为拖动，不触发原子或化学键选择。
                if (point - self._drag_origin).manhattanLength() > 4:
                    self._dragged = True
                self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            # 若没有发生拖动，则把鼠标位置传给拾取逻辑。
            if not self._dragged and self._drag_origin is not None:
                self._pick(event.position().toPoint())
            self._drag_origin = None
            self._drag_last = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        # 滚轮向上时拉近模型，向下时拉远模型，并限制缩放范围。
        factor = 0.88 if event.angleDelta().y() > 0 else 1.14
        self.distance = min(max(self.distance * factor, 2.0), 2000.0)
        self.update()

    @staticmethod
    def _point_to_segment_distance(point, start, end):
        # 计算点到屏幕线段的最短距离，用于判断鼠标是否点中化学键。
        px, py = point.x(), point.y()
        sx, sy = start.x(), start.y()
        dx, dy = end.x() - sx, end.y() - sy
        length_squared = dx * dx + dy * dy
        if length_squared == 0:
            return math.hypot(px - sx, py - sy)
        fraction = max(
            0.0, min(1.0, ((px - sx) * dx + (py - sy) * dy) / length_squared)
        )
        return math.hypot(px - (sx + fraction * dx), py - (sy + fraction * dy))

    def _pick(self, point):
        if self.mol is None:
            return
        # 优先检查原子：原子距离鼠标超过 16 像素时不参与选择。
        nearby_atoms = [
            (math.hypot(point.x() - screen.x(), point.y() - screen.y()), depth, index)
            for index, (screen, depth) in self.atom_screen_positions.items()
            if math.hypot(point.x() - screen.x(), point.y() - screen.y()) <= 16
        ]
        if nearby_atoms:
            # 若多个原子重叠，选择距离鼠标最近的原子。
            _, _, atom_index = min(nearby_atoms)
            self.selected_atom = atom_index
            self.selected_bond = None
            self.selection_callback(atom_angle_text(self.mol, atom_index))
            self.update()
            return

        # 原子未命中时再检查化学键，并按鼠标到线段的距离排序。
        nearby_bonds = [
            (self._point_to_segment_distance(point, start, end), bond_index)
            for bond_index, (start, end) in self.bond_screen_positions.items()
        ]
        nearby_bonds = [item for item in nearby_bonds if item[0] <= 9]
        if nearby_bonds:
            _, bond_index = min(nearby_bonds)
            self.selected_atom = None
            self.selected_bond = bond_index
            self.selection_callback(bond_length_text(self.mol, bond_index))
            self.update()


class MoleculeViewerWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Molecule 3D Viewer")
        self.resize(1120, 760)
        # 主窗口采用左右结构：左侧为 3D 视图，右侧为操作和信息面板。
        root = QWidget()
        layout = QHBoxLayout(root)
        self.view = MoleculeView(self.show_selection)
        layout.addWidget(self.view, 1)

        panel = QWidget()
        panel.setFixedWidth(300)
        panel_layout = QVBoxLayout(panel)
        open_button = QPushButton("打开 MOL 文件")
        open_button.clicked.connect(self.open_file)
        panel_layout.addWidget(open_button)

        self.name_label = QLabel("尚未加载分子")
        self.name_label.setWordWrap(True)
        self.name_label.setStyleSheet("font-size: 15px; font-weight: bold;")
        panel_layout.addWidget(self.name_label)

        self.details_label = QLabel(
            "使用鼠标左键拖动旋转，滚轮缩放。\n\n"
            "点击原子查看以该原子为顶点的所有键角；\n"
            "点击键查看两端原子间的键长。\n\n"
            "原子旁的数字是 MOL 文件中的原子序号。"
        )
        self.details_label.setWordWrap(True)
        self.details_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.details_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.details_label.setStyleSheet(
            "padding: 10px; background: #101927; border-radius: 6px;"
        )
        panel_layout.addWidget(self.details_label, 1)
        layout.addWidget(panel)
        self.setCentralWidget(root)
        self.statusBar().showMessage("就绪")

    def open_file(self, file_path=None):
        if not file_path:
            # 未从命令行传入文件时，弹出系统文件选择对话框。
            file_path, _ = QFileDialog.getOpenFileName(
                self, "选择 MOL 文件", "", "MOL 文件 (*.mol)"
            )
        if not file_path:
            return
        try:
            mol, resolved_path = load_molecule(file_path)
        except (OSError, ValueError) as error:
            # 读取或格式校验失败时，以消息框提示用户。
            QMessageBox.critical(self, "无法打开分子", str(error))
            return

        self.view.set_molecule(mol, resolved_path)
        self.name_label.setText(resolved_path.name)
        # 分子加载后刷新文件名、原子数、键数及使用说明。
        self.details_label.setText(
            "原子数：{}\n键数：{}\n\n"
            "左键拖动旋转，滚轮缩放。\n"
            "点击原子查看键角；点击键查看键长。".format(
                mol.GetNumAtoms(), mol.GetNumBonds()
            )
        )
        self.statusBar().showMessage(str(resolved_path))

    def show_selection(self, text):
        # 将 MoleculeView 的点击结果更新到右侧详情面板。
        self.details_label.setText(text)


def main():
    parser = argparse.ArgumentParser(description="使用 OpenGL 查看 MOL 分子并测量键角和键长。")
    parser.add_argument("mol_file", nargs="?", help="要打开的 .mol 文件（可省略后从窗口选择）")
    args = parser.parse_args()

    # 使用兼容性 OpenGL 配置，保证固定管线绘制代码能够正常运行。
    surface_format = QSurfaceFormat()
    surface_format.setVersion(2, 1)
    surface_format.setProfile(QSurfaceFormat.OpenGLContextProfile.CompatibilityProfile)
    QSurfaceFormat.setDefaultFormat(surface_format)

    app = QApplication(sys.argv[:1])
    window = MoleculeViewerWindow()
    window.show()
    # 窗口创建完成后再异步打开文件，避免启动时界面尚未就绪。
    if args.mol_file:
        QTimer.singleShot(0, lambda: window.open_file(args.mol_file))
    else:
        QTimer.singleShot(0, window.open_file)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
