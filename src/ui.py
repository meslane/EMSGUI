"""Desktop shell: model tree, 3D view, properties, and S-parameter plots."""

# PySide6 exposes Qt classes from extension modules that pylint cannot inspect.
# pylint: disable=no-name-in-module

import os
import re
import tempfile

import numpy as np
import pyvista as pv
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkCellPicker

from model import (
    DISPLAY_KINDS,
    GEOM_FUNCS,
    SOLID_KINDS,
    LumpedElement,
    Material,
    Port,
    Solid,
    blank_project,
    check_arc,
    check_lumped,
    each_solid,
    eval_geom,
    load_project,
    ny_name,
    pec_material,
    project_from_dict,
    project_to_dict,
    resolve_geometry,
    save_project,
    set_geom,
    unique_name,
)
from openems_bridge import (
    msl_ends,
    axis_limits,
    network_checks,
    remaining_mesh,
    save_touchstone,
    simulate,
    solid_arc_mesh,
    solid_cylinder_mesh,
    validate,
)

PROP_TIPS = {
    "name": "Name shown in the project tree.",
    "kind": "Primitive shape: box, cylinder, sphere, or arc.",
    "epsilon": "Relative permittivity.",
    "mue": "Relative permeability.",
    "kappa": "Electric conductivity in siemens per metre.",
    "sigma": "Magnetic conductivity, an openEMS loss term.",
    "color": "Display color in the 3D view. Click to open the color wheel.",
    "transparency": "Display transparency from 0 (opaque) to 1 (invisible).",
    "display": "How solids with this material are drawn: solid or wireframe.",
    "material": "Material assigned to this solid.",
    "origin": (
        "Origin in millimetres, a design variable, or an expression "
        "with + - * / and sin, cos, tan, deg2rad, or rad2deg. "
        "Trig inputs are radians. Boxes, ports, and lumped elements "
        "use the start corner, spheres and arcs the center, "
        "cylinders the base."
    ),
    "size": (
        "Extent from the origin along this axis, in millimetres, a "
        "design variable, or an expression. A size of 0 makes a sheet."
    ),
    "radius": (
        "Sphere or arc centerline radius in millimetres, a design "
        "variable, or an expression. Must be greater than 0."
    ),
    "axis": (
        "Axis: x, y, or z. A cylinder uses this as its length. "
        "An arc uses this as its plane normal."
    ),
    "width": (
        "Arc width in millimetres, a design variable, or an expression. "
        "Must be greater than 0 and less than twice the radius."
    ),
    "start_angle": (
        "Arc start angle in degrees, a design variable, or an expression. "
        "0 follows the cyclic in-plane axis: y for an x-normal arc, z for y, "
        "and x for z. Use rad2deg to convert from radians."
    ),
    "sweep": (
        "Arc sweep in degrees, a design variable, or an expression, "
        "from -360 to 360 and not zero. Use rad2deg to convert from radians."
    ),
    "thickness": (
        "Arc extrusion along the normal, in millimetres, a design variable, "
        "or an expression. 0 makes a sheet."
    ),
    "diameter": (
        "Cylinder diameter in millimetres, a design variable, or an "
        "expression. Must be greater than 0."
    ),
    "height": (
        "Cylinder length along its axis, in millimetres, a design "
        "variable, or an expression. May be negative."
    ),
    "priority": "Overlap priority. Where solids overlap, the higher priority wins.",
    "number": "Port index used in S-parameter names such as S11.",
    "prop_dir": "Propagation direction of the microstrip, for example x or -x.",
    "exc_dir": "Excitation direction of the port, usually the substrate normal.",
    "feed_shift_scale": (
        "Feed shift as a multiple of mesh_res, applied while a port is excited."
    ),
    "meas_shift": (
        "Distance from the port start to the measurement plane, in millimetres."
    ),
    "feed_r": "Feed resistance in ohms. Microstrip ports need a finite value such as 50.",
    "show_prop_arrow": "Show the orange propagation arrow for this port in the 3D view.",
    "show_exc_arrows": "Show the green excitation arrows for this port in the 3D view.",
    "ny": "openEMS current direction of the lumped element: x, y, or z.",
    "R": "Lumped resistance in ohms. Use 0 to omit the resistor.",
    "C": "Lumped capacitance in farads. Use 0 to omit the capacitor.",
    "L": "Lumped inductance in henries. Use 0 to omit the inductor.",
    "caps": (
        "Add PEC end plates so the lumped element contacts nearby metal. "
        "openEMS enables this by default."
    ),
    "LEtype": (
        "openEMS circuit type: 0 is parallel R, L, and C; "
        "1 is series R, L, and C."
    ),
    "spacing": "Distance between grid lines, in millimetres. Must be greater than 0.",
    "plane": "Coordinate plane: xy, xz, or yz.",
    "f0": "Center frequency of the Gaussian excitation, in hertz.",
    "fc": (
        "20 dB half-bandwidth of the Gaussian excitation, in hertz. "
        "The pulse covers about f0-fc to f0+fc."
    ),
    "mesh_res": (
        "Maximum mesh cell size, in drawing units (millimetres). "
        "Smaller values make a finer mesh."
    ),
    "nr_ts": (
        "Maximum number of FDTD timesteps. "
        "The run can stop earlier if end_criteria is reached."
    ),
    "end_criteria": (
        "Stop when leftover field energy has decayed to this level "
        "in dB relative to its peak, for example -20."
    ),
    "ref_impedance": (
        "Reference impedance in ohms used when converting port voltages "
        "to S-parameters."
    ),
    "type": "Boundary condition on this domain face: PEC, PMC, MUR, or PML_8.",
    "pad": (
        "Clearance from the geometry bounding box to this domain face, "
        "in millimetres."
    ),
}


def _prop_tip(label):
    """Return the hover text for one property field."""
    if label.endswith("_pad"):
        return PROP_TIPS["pad"]
    if len(label) > 2 and label[-2] == "_" and label[-1] in "xyz":
        label = label[:-2]
    return PROP_TIPS.get(label)

FACE_NAMES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
BC_TYPES = ("PEC", "PMC", "MUR", "PML_8")
GRID_PLANES = ("xy", "xz", "yz")
GRID_AXES = {"xy": (2, 0, 1), "xz": (1, 0, 2), "yz": (0, 1, 2)}
BC_COLORS = {"PEC": "#e0c36a", "PMC": "#c77dff", "MUR": "#7dcea0"}
JSON_FILTER = "EMSGUI project (*.json)"
PLOT_FORMATS = ("Magnitude (dB)", "Phase", "Smith chart")


def _smith_circle(axis, center, radius):
    """Draw the part of a Smith-chart circle that lies inside the unit circle."""
    theta = np.linspace(0.0, 2.0 * np.pi, 361)
    xs = center[0] + radius * np.cos(theta)
    ys = center[1] + radius * np.sin(theta)
    outside = xs * xs + ys * ys > 1.0001
    xs[outside] = np.nan
    ys[outside] = np.nan
    axis.plot(xs, ys, color="#bbbbbb", linewidth=0.7)


def _smith_grid(axis):
    """Draw a unit-circle Smith chart grid."""
    theta = np.linspace(0.0, 2.0 * np.pi, 361)
    axis.plot(np.cos(theta), np.sin(theta), color="#666666", linewidth=1.0)
    axis.axhline(0.0, color="#666666", linewidth=0.8)
    for resistance in (0.0, 0.5, 1.0, 2.0, 5.0):
        _smith_circle(
            axis, (resistance / (resistance + 1.0), 0.0), 1.0 / (resistance + 1.0)
        )
    for reactance in (0.5, 1.0, 2.0, 5.0):
        for sign in (1.0, -1.0):
            value = sign * reactance
            _smith_circle(axis, (1.0, 1.0 / value), 1.0 / abs(value))
    axis.set_aspect("equal")
    axis.set_xlabel("Re(S)")
    axis.set_ylabel("Im(S)")


def _cylinder_axis(start, stop):
    """Return the axis index of a cylinder, defaulting to z."""
    delta = [abs(stop[i] - start[i]) for i in range(3)]
    if max(delta) == 0:
        return 2
    return delta.index(max(delta))


def _port_axis(prop_dir):
    """Return the axis index for a port propagation direction."""
    text = str(prop_dir).strip().lower()
    if text and text[-1] in "xyz":
        return "xyz".index(text[-1])
    if text in ("0", "1", "2"):
        return int(text)
    return 0


def _port_frame(project, port):
    """Return solver-oriented port ends and the propagation and excitation axes."""
    try:
        start, stop = msl_ends(project, port)
    except ValueError:
        return None
    start = np.asarray(start, dtype=float)
    stop = np.asarray(stop, dtype=float)
    prop = _port_axis(port.prop_dir)
    exc = _port_axis(port.exc_dir)
    if prop == exc:
        return None
    return start, stop, prop, exc


def _edge_arrow(
    origin,
    axis,
    direction,
    length,
    tip_radius=0.07,
    tip_length=0.25,
    shaft_radius=0.03,
):
    """Return a thin arrow along one port-box edge."""
    if abs(length) < 1e-9 or direction == 0:
        return None
    vector = np.zeros(3)
    vector[axis] = direction
    return pv.Arrow(
        start=origin,
        direction=vector,
        scale=length,
        tip_length=tip_length,
        tip_radius=tip_radius,
        shaft_radius=shaft_radius,
    )


def _port_arrow(project, port):
    """Return a feed arrow from the oriented port start to the port stop."""
    frame = _port_frame(project, port)
    if frame is None:
        return None
    start, stop, prop, _exc = frame
    origin = 0.5 * (start + stop)
    origin[prop] = start[prop]
    span = float(stop[prop] - start[prop])
    return _edge_arrow(
        origin,
        prop,
        np.sign(span),
        abs(span),
        tip_radius=0.035,
        tip_length=0.125,
        shaft_radius=0.015,
    )


def _exc_arrows(project, port):
    """Return three excitation arrows on the oriented port start face."""
    frame = _port_frame(project, port)
    if frame is None:
        return []
    start, stop, prop, exc = frame
    width = 3 - prop - exc
    low = min(float(start[width]), float(stop[width]))
    high = max(float(start[width]), float(stop[width]))
    span = float(start[exc] - stop[exc])
    arrows = []
    for frac in (0.25, 0.5, 0.75):
        origin = 0.5 * (start + stop)
        origin[prop] = start[prop]
        origin[exc] = stop[exc]
        origin[width] = low + frac * (high - low)
        arrow = _edge_arrow(origin, exc, np.sign(span), abs(span))
        if arrow is not None:
            arrows.append(arrow)
    return arrows


def _display_box(start, stop):
    """Return a PyVista box, giving zero-thickness sheets a small display height."""
    low = np.minimum(start, stop).astype(float)
    high = np.maximum(start, stop).astype(float)
    size = high - low
    size[size < 0.05] = 0.05
    center = 0.5 * (low + high)
    return pv.Cube(
        center=center, x_length=size[0], y_length=size[1], z_length=size[2]
    )


def _view_mesh(solid):
    """Return the mesh drawn for a solid, including any stored cuts."""
    if solid.cuts:
        return remaining_mesh(solid)
    return _display_solid(solid)


def _display_solid(solid):
    """Return a PyVista mesh for a box, cylinder, sphere, or arc."""
    if solid.kind == "sphere":
        return pv.Sphere(radius=max(solid.radius, 0.05), center=solid.center)
    if solid.kind == "arc":
        return _display_arc(solid)
    if solid.kind == "cylinder":
        return solid_cylinder_mesh(solid)
    return _display_box(solid.start, solid.stop)


def _display_arc(solid):
    """Return a PyVista mesh for an arc, giving sheets a small display height."""
    height = solid.thickness
    if abs(height) < 0.05:
        height = 0.05 if height >= 0 else -0.05
    return solid_arc_mesh(solid, height)


def _boundary_face(low, high, index, div=8):
    """Return a wireframe grid for one domain face."""
    axis, side = divmod(index, 2)
    const = low[axis] if side == 0 else high[axis]
    free = [i for i in range(3) if i != axis]
    ua = np.linspace(low[free[0]], high[free[0]], div)
    ub = np.linspace(low[free[1]], high[free[1]], div)
    grid = np.zeros((div, div, 3))
    grid[..., axis] = const
    grid[..., free[0]] = ua[:, None]
    grid[..., free[1]] = ub[None, :]
    return pv.StructuredGrid(grid[..., 0], grid[..., 1], grid[..., 2])


def _bc_color(name):
    """Return a display color for a boundary-condition name."""
    if str(name).startswith("PML"):
        return "#5dade2"
    return BC_COLORS.get(name, "#d0d7e2")


def _grid_coords(low, high, spacing):
    """Return grid coordinates from low to high at the given spacing."""
    first = np.ceil((low - 1e-9) / spacing) * spacing
    if first > high:
        return np.array([])
    count = int(np.floor((high - first) / spacing + 1e-9)) + 1
    return first + spacing * np.arange(count)


def _world_point(renderer, x, y, depth):
    """Return the world point for one display coordinate."""
    renderer.SetDisplayPoint(float(x), float(y), float(depth))
    renderer.DisplayToWorld()
    world = renderer.GetWorldPoint()
    if world[3] == 0:
        return None
    return np.array(world[:3], dtype=float) / world[3]


def _plane_hit(near, far, axis):
    """Return the intersection of a view ray with a coordinate plane through 0."""
    delta = far[axis] - near[axis]
    if abs(delta) < 1e-12:
        return None
    fraction = -near[axis] / delta
    if fraction < 0.0:
        return None
    return near + fraction * (far - near)


def _clamp_hit(hit, camera, axis, max_dist):
    """Keep a plane hit within a finite distance of the camera."""
    offset = hit - camera
    dist = float(np.linalg.norm(offset))
    if dist <= max_dist or dist == 0.0:
        return hit
    clamped = camera + offset * (max_dist / dist)
    clamped[axis] = 0.0
    return clamped


def _viewport_border(width, height, count=16):
    """Return display points along the viewport border."""
    samples = []
    for i in range(count + 1):
        across = width * i / count
        up = height * i / count
        samples.extend(((across, 0.0), (across, height), (0.0, up), (width, up)))
    return samples


def _plane_hits(renderer, samples, axis, camera, max_dist):
    """Return clamped plane hits for the given display samples."""
    hits = []
    for x, y in samples:
        near = _world_point(renderer, x, y, 0.0)
        far = _world_point(renderer, x, y, 1.0)
        if near is None or far is None:
            continue
        hit = _plane_hit(near, far, axis)
        if hit is not None:
            hits.append(_clamp_hit(hit, camera, axis, max_dist))
    return hits


def _axis_point(axis_a, axis_b, value_a, value_b):
    """Return a point on a coordinate plane through the origin."""
    point = [0.0, 0.0, 0.0]
    point[axis_a] = value_a
    point[axis_b] = value_b
    return point


def _grid_mesh(plane, low, high, spacing):
    """Return a 2D line grid on one coordinate plane."""
    axis_a, axis_b = GRID_AXES[plane][1:]
    coords_a = _grid_coords(low[0], high[0], spacing)
    coords_b = _grid_coords(low[1], high[1], spacing)
    if not (len(coords_a) and len(coords_b)):
        return pv.PolyData()
    points = []
    lines = []
    for value in coords_a:
        index = len(points)
        points.append(_axis_point(axis_a, axis_b, value, coords_b[0]))
        points.append(_axis_point(axis_a, axis_b, value, coords_b[-1]))
        lines.extend((2, index, index + 1))
    for value in coords_b:
        index = len(points)
        points.append(_axis_point(axis_a, axis_b, coords_a[0], value))
        points.append(_axis_point(axis_a, axis_b, coords_a[-1], value))
        lines.extend((2, index, index + 1))
    mesh = pv.PolyData()
    mesh.points = np.array(points, dtype=float)
    mesh.lines = np.array(lines)
    return mesh


def _fdtd_slice(lines, plane, depth):
    """Return the mesh grid on one plane at the given depth."""
    const, axis_a, axis_b = GRID_AXES[plane]
    coords_a = lines["xyz"[axis_a]]
    coords_b = lines["xyz"[axis_b]]
    if len(coords_a) < 2 or len(coords_b) < 2:
        return pv.PolyData()
    points = []
    segs = []
    for value in coords_a:
        start = [0.0, 0.0, 0.0]
        stop = [0.0, 0.0, 0.0]
        start[const] = stop[const] = depth
        start[axis_a] = stop[axis_a] = value
        start[axis_b] = coords_b[0]
        stop[axis_b] = coords_b[-1]
        index = len(points)
        points.extend((start, stop))
        segs.extend((2, index, index + 1))
    for value in coords_b:
        start = [0.0, 0.0, 0.0]
        stop = [0.0, 0.0, 0.0]
        start[const] = stop[const] = depth
        start[axis_b] = stop[axis_b] = value
        start[axis_a] = coords_a[0]
        stop[axis_a] = coords_a[-1]
        index = len(points)
        points.extend((start, stop))
        segs.extend((2, index, index + 1))
    mesh = pv.PolyData()
    mesh.points = np.array(points, dtype=float)
    mesh.lines = np.array(segs)
    return mesh


def _clone_solid(solid, name):
    """Return a solid copy with independent lists and design-variable bindings."""
    return Solid(
        name,
        solid.material,
        list(solid.start),
        list(solid.stop),
        solid.priority,
        solid.kind,
        list(solid.center),
        solid.radius,
        solid.visible,
        dict(solid.params),
        width=solid.width,
        start_angle=solid.start_angle,
        sweep=solid.sweep,
        axis=solid.axis,
        thickness=solid.thickness,
        cuts=[_clone_solid(cut, cut.name) for cut in solid.cuts],
    )


def _clone_lumped(element, name):
    """Return a lumped-element copy with independent lists and bindings."""
    return LumpedElement(
        name,
        list(element.start),
        list(element.stop),
        element.ny,
        element.resistance,
        element.capacitance,
        element.inductance,
        element.caps,
        element.le_type,
        element.priority,
        element.visible,
        dict(element.params),
    )


def _lumped_arrow(element):
    """Return an arrow along ny through the lumped-element box."""
    start = np.asarray(element.start, dtype=float)
    stop = np.asarray(element.stop, dtype=float)
    try:
        axis = "xyz".index(ny_name(element.ny))
    except ValueError:
        return None
    origin = 0.5 * (start + stop)
    low = min(float(start[axis]), float(stop[axis]))
    high = max(float(start[axis]), float(stop[axis]))
    origin[axis] = low
    return _edge_arrow(
        origin,
        axis,
        1.0,
        high - low,
        tip_radius=0.035,
        tip_length=0.125,
        shaft_radius=0.015,
    )


def _clone_port(port, name, number):
    """Return a port copy with independent lists and design-variable bindings."""
    return Port(
        name,
        number,
        list(port.start),
        list(port.stop),
        port.prop_dir,
        port.exc_dir,
        port.excite,
        port.meas_shift,
        port.feed_r,
        port.priority,
        port.visible,
        dict(port.params),
        port.show_prop_arrow,
        port.show_exc_arrows,
    )


def _clone_material(material):
    """Return a material copy."""
    return Material(
        material.name,
        material.kind,
        material.epsilon,
        material.mue,
        material.kappa,
        material.sigma,
        material.color,
        material.transparency,
        material.display,
    )


def _material_value(text, name, minimum, strict=False):
    """Return a material constant, rejecting values below the minimum."""
    value = float(text)
    if strict and value <= minimum:
        raise ValueError(f"{name} must be > {minimum}")
    if not strict and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


class MaterialDialog(QDialog):
    """Collect the name and constants for a new material."""

    def __init__(self, parent, name, used):
        super().__init__(parent)
        self.used = used
        self.setWindowTitle("Add Material")
        self.form = QFormLayout(self)
        self.name = QLineEdit(name)
        self.mue = QLineEdit("1.0")
        self.epsilon = QLineEdit("1.0")
        self.kappa = QLineEdit("0.0")
        self.sigma = QLineEdit("0.0")
        self.form.addRow("name", self.name)
        self.form.addRow("mue", self.mue)
        self.form.addRow("epsilon", self.epsilon)
        self.form.addRow("kappa", self.kappa)
        self.form.addRow("sigma", self.sigma)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        self.form.addRow(buttons)

    def _accept(self):
        """Keep the dialog open until the entered material is valid."""
        try:
            self.material()
        except ValueError as exc:
            QMessageBox.warning(self, "Add Material", str(exc))
            return
        self.accept()

    def material(self):
        """Return the material entered in the dialog."""
        name = self.name.text().strip()
        if not name:
            raise ValueError("name must not be empty")
        if name in self.used:
            raise ValueError(f"{name} already exists")
        return Material(
            name,
            "material",
            _material_value(self.epsilon.text(), "epsilon", 0.0, True),
            _material_value(self.mue.text(), "mue", 0.0, True),
            _material_value(self.kappa.text(), "kappa", 0.0),
            _material_value(self.sigma.text(), "sigma", 0.0),
        )


class VariablesDialog(QDialog):
    """Edit named design variables and their numeric values."""

    def __init__(self, parent, variables):
        super().__init__(parent)
        self.setWindowTitle("Design Variables")
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Name", "Value"])
        for name, value in variables.items():
            self._add_row(name, value)
        add_button = QPushButton("Add")
        remove_button = QPushButton("Remove")
        add_button.clicked.connect(self._add_variable)
        remove_button.clicked.connect(self._remove_variable)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        row = QHBoxLayout()
        row.addWidget(add_button)
        row.addWidget(remove_button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.table)
        layout.addLayout(row)
        layout.addWidget(buttons)

    def _add_row(self, name, value):
        """Append one variable row to the table."""
        index = self.table.rowCount()
        self.table.insertRow(index)
        self.table.setItem(index, 0, QTableWidgetItem(str(name)))
        self.table.setItem(index, 1, QTableWidgetItem(str(value)))

    def _add_variable(self):
        """Add a blank variable row."""
        self._add_row("", 1.0)

    def _remove_variable(self):
        """Remove the selected variable row."""
        row = self.table.currentRow()
        if row >= 0:
            self.table.removeRow(row)

    def _accept(self):
        """Keep the dialog open until every variable is valid."""
        try:
            self.variables()
        except ValueError as exc:
            QMessageBox.warning(self, "Design Variables", str(exc))
            return
        self.accept()

    def variables(self):
        """Return the edited name-to-value map."""
        values = {}
        for row in range(self.table.rowCount()):
            name_item = self.table.item(row, 0)
            value_item = self.table.item(row, 1)
            name = name_item.text().strip() if name_item else ""
            text = value_item.text().strip() if value_item else ""
            if not name.isidentifier():
                raise ValueError(f"invalid variable name: {name or '(empty)'}")
            if name in values:
                raise ValueError(f"{name} already exists")
            values[name] = float(text)
        return values


class SubtractDialog(QDialog):
    """Choose which selected solids are blanks and which are tools."""

    def __init__(self, parent, selected):
        super().__init__(parent)
        self.selected = selected
        self.roles = []
        self.setWindowTitle("Subtract")
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Mark each solid as a blank or a tool. "
                "Tool volume is removed from each blank."
            )
        )
        form = QFormLayout()
        for index, (_solid_index, solid) in enumerate(selected):
            combo = QComboBox()
            combo.addItems(["Blank", "Tool"])
            combo.setCurrentText("Blank" if index == 0 else "Tool")
            form.addRow(solid.name, combo)
            self.roles.append(combo)
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _accept(self):
        """Keep the dialog open until at least one blank and one tool are marked."""
        try:
            self.parts()
        except ValueError as exc:
            QMessageBox.warning(self, "Subtract", str(exc))
            return
        self.accept()

    def parts(self):
        """Return the blank solids and tool solids chosen in the dialog."""
        blanks = []
        tools = []
        for (_index, solid), combo in zip(self.selected, self.roles):
            if combo.currentText() == "Blank":
                blanks.append(solid)
            else:
                tools.append(solid)
        if not blanks or not tools:
            raise ValueError("Mark at least one blank and one tool.")
        return blanks, tools


class SimWorker(QThread):
    """Run openEMS off the GUI thread."""

    logged = Signal(str)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, project, sim_path):
        super().__init__()
        self.project = project
        self.sim_path = sim_path

    def run(self):
        """Execute the simulation and emit the result or error text."""
        try:
            result = simulate(self.project, self.sim_path, self.logged.emit)
            self.succeeded.emit(result)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):  # pylint: disable=too-many-instance-attributes
    """Main EMSGUI window."""

    def __init__(self):
        super().__init__()
        self.resize(1280, 800)
        self.project = blank_project()
        self.worker = None
        self.fields = {}
        self.result = None
        self.path = None
        self.dirty = False
        self._updating = False
        self._camera_ready = False
        self._fit_view = True
        self._pick_items = {}
        self._press_pos = None
        self._grid_busy = False
        self._clipboard = None
        self._undo_stack = []
        self._redo_stack = []
        self._history_tip = project_to_dict(self.project)
        self._history_lock = False
        self._mesh = None
        self._mesh_visible = False
        self._mesh_plane = "xy"
        self._build_ui()
        self._fill_tree()
        self._refresh_view()
        self._update_title()

    def _build_menus(self):
        """Create the File, Simulation, and Modeler menus."""
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu("File")
        file_menu.addAction("New", self._new)
        file_menu.addAction("Open", self._open)
        file_menu.addAction("Save", self._save)
        file_menu.addAction("Save As", self._save_as)
        file_menu.addAction("Save Results", self._save_results)

        sim_menu = menu_bar.addMenu("Simulation")
        self.validate_action = sim_menu.addAction("Validate", self._validate)
        self.run_action = sim_menu.addAction("Run simulation", self._run)

        model_menu = menu_bar.addMenu("Modeler")
        model_menu.addAction("Add Box", self._add_box)
        model_menu.addAction("Add Cylinder", self._add_cylinder)
        model_menu.addAction("Add Sphere", self._add_sphere)
        model_menu.addAction("Add Arc", self._add_arc)
        model_menu.addAction("Add MSL Port", self._add_port)
        model_menu.addAction("Add Lumped Element", self._add_lumped)
        model_menu.addAction("Add Material", self._add_material)
        model_menu.addAction("Design Variables", self._edit_variables)
        model_menu.addSeparator()
        copy_action = model_menu.addAction("Copy", self._copy)
        copy_action.setShortcut(QKeySequence.StandardKey.Copy)
        paste_action = model_menu.addAction("Paste", self._paste)
        paste_action.setShortcut(QKeySequence.StandardKey.Paste)
        undo_action = model_menu.addAction("Undo", self._undo)
        undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        redo_action = model_menu.addAction("Redo", self._redo)
        redo_action.setShortcut(QKeySequence.StandardKey.Redo)
        model_menu.addAction("Duplicate", self._duplicate)
        model_menu.addAction("Delete", self._delete)
        model_menu.addSeparator()
        model_menu.addAction("Unite", self._unite)
        model_menu.addAction("Subtract", self._subtract)
        model_menu.addSeparator()
        model_menu.addAction("Hide", self._hide)
        model_menu.addAction("Show", self._show)
        model_menu.setMinimumWidth(
            model_menu.fontMetrics().horizontalAdvance("Design Variables") + 64)

    def _build_ui(self):
        """Create the menu bar, model tab, and plot tab."""
        self._build_menus()

        self.tree = QTreeWidget()
        self.tree.setHeaderLabel("Project")
        self.tree.setSelectionMode(QTreeWidget.SelectionMode.ExtendedSelection)
        self.tree.currentItemChanged.connect(self._on_select)
        self.tree.itemSelectionChanged.connect(self._on_tree_selection)
        self.tree.itemChanged.connect(self._on_tree_item)

        self.plotter = QtInteractor(self)
        self.plotter.set_background("white")
        self.plotter.iren.add_observer("LeftButtonPressEvent", self._view_press)
        self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._view_release)
        self.plotter.iren.add_observer("InteractionEvent", self._on_camera_move)
        self.plotter.iren.add_observer("EndInteractionEvent", self._on_camera_move)
        self.plotter.iren.add_observer("MouseWheelForwardEvent", self._on_camera_move)
        self.plotter.iren.add_observer("MouseWheelBackwardEvent", self._on_camera_move)
        self.plotter.iren.add_observer("ConfigureEvent", self._on_camera_move)

        self.prop_box = QWidget()
        self.prop_form = QFormLayout(self.prop_box)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.figure = Figure(figsize=(5, 3), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.traces = QListWidget()
        self.traces.itemChanged.connect(self._redraw_plot)
        self.plot_format = QComboBox()
        self.plot_format.addItems(PLOT_FORMATS)
        self.plot_format.currentTextChanged.connect(self._redraw_plot)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._model_page(), "Model")
        self.tabs.addTab(self._plot_page(), "Plots")
        self.tabs.currentChanged.connect(self._on_tab)

        wrap = QWidget()
        layout = QVBoxLayout(wrap)
        layout.addWidget(self.tabs)
        self.setCentralWidget(wrap)
        self.setStyleSheet(
            "QMainWindow, QWidget { background: #2b313c; color: #e8edf4; }"
            "QTreeWidget, QPlainTextEdit, QLineEdit, QListWidget, QComboBox {"
            " background: #1e2430; color: #e8edf4; }"
            "QMenuBar, QMenu { background: #1e2430; color: #e8edf4; }"
            "QMenu::item { padding: 4px 28px; }"
            "QMenuBar::item:selected, QMenu::item:selected {"
            " background: #3d6f8f; }"
            "QTabBar::tab { background: #1e2430; padding: 6px 14px; }"
            "QTabBar::tab:selected { background: #3d6f8f; }"
        )

    def _model_page(self):
        """Build the tree, viewport, properties, and log page."""
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel("Model"))
        left_layout.addWidget(self.tree)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("Properties"))
        right_layout.addWidget(self.prop_box)
        right_layout.addStretch()

        center = QSplitter(Qt.Orientation.Horizontal)
        center.addWidget(left)
        center.addWidget(self.plotter.interactor)
        center.addWidget(right)
        center.setStretchFactor(1, 1)
        center.setSizes([220, 760, 280])

        model = QSplitter(Qt.Orientation.Vertical)
        model.addWidget(center)
        model.addWidget(self.log)
        model.setSizes([620, 160])
        return model

    def _plot_page(self):
        """Build the trace picker and S-parameter plot page."""
        plot_side = QWidget()
        plot_side_layout = QVBoxLayout(plot_side)
        plot_side_layout.addWidget(QLabel("Format"))
        plot_side_layout.addWidget(self.plot_format)
        plot_side_layout.addWidget(QLabel("Traces"))
        plot_side_layout.addWidget(self.traces)
        plots = QSplitter(Qt.Orientation.Horizontal)
        plots.addWidget(plot_side)
        plots.addWidget(self.canvas)
        plots.setSizes([220, 980])
        return plots

    def _update_title(self):
        """Show the current file name and unsaved-change mark."""
        name = os.path.basename(self.path) if self.path else "untitled"
        mark = "*" if self.dirty else ""
        self.setWindowTitle(f"EMSGUI - {name}{mark}")

    def _mark_dirty(self):
        """Record that the project has unsaved edits."""
        self.dirty = True
        self._update_title()
        self._commit_history()

    def _commit_history(self):
        """Push the previous project snapshot when the model actually changed."""
        if self._history_lock:
            return
        snapshot = project_to_dict(self.project)
        if snapshot == self._history_tip:
            return
        self._undo_stack.append(self._history_tip)
        if len(self._undo_stack) > 100:
            self._undo_stack.pop(0)
        self._history_tip = snapshot
        self._redo_stack.clear()

    def _reset_history(self):
        """Clear undo and redo after a new or opened project."""
        self._undo_stack = []
        self._redo_stack = []
        self._history_tip = project_to_dict(self.project)

    def _restore_history(self, snapshot):
        """Replace the project with one undo or redo snapshot."""
        self._history_lock = True
        try:
            self.project = project_from_dict(snapshot)
            resolve_geometry(self.project)
            self.dirty = True
            self._fill_tree()
            self._clear_form()
            self._refresh_view()
            self._update_title()
        finally:
            self._history_lock = False

    def _undo(self):
        """Undo the latest modeler operation, or the focused field edit."""
        edit = self._focused_edit()
        if isinstance(edit, QLineEdit):
            edit.undo()
            return
        self._apply_fields()
        if not self._undo_stack:
            return
        self._redo_stack.append(self._history_tip)
        self._history_tip = self._undo_stack.pop()
        self._restore_history(self._history_tip)
        self.log.appendPlainText("Undo.")

    def _redo(self):
        """Redo the latest undone modeler operation, or the focused field edit."""
        edit = self._focused_edit()
        if isinstance(edit, QLineEdit):
            edit.redo()
            return
        if not self._redo_stack:
            return
        self._undo_stack.append(self._history_tip)
        self._history_tip = self._redo_stack.pop()
        self._restore_history(self._history_tip)
        self.log.appendPlainText("Redo.")

    def _check_item(self, item, visible):
        """Make a tree item checkable and set its visibility box."""
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        state = Qt.CheckState.Checked if visible else Qt.CheckState.Unchecked
        item.setCheckState(0, state)

    def _check_group(self, item, flags):
        """Set a group checkbox from the visibility of its children."""
        self._check_item(item, all(flags) if flags else True)
        if flags and any(flags) and not all(flags):
            item.setCheckState(0, Qt.CheckState.PartiallyChecked)

    def _fill_tree(self):
        """Rebuild the project tree from the current model."""
        self._updating = True
        try:
            self._rebuild_tree()
        finally:
            self._updating = False

    def _make_item(self, name, data=None, visible=None):
        """Return a tree item with optional stored data and visibility."""
        item = QTreeWidgetItem([name])
        if data is not None:
            item.setData(0, Qt.ItemDataRole.UserRole, data)
        if visible is not None:
            self._check_item(item, visible)
        return item

    def _object_group(self, title, objects, kind):
        """Return a tree group of named objects, with visibility checks."""
        group = QTreeWidgetItem([title])
        check = kind != "material"
        for i, obj in enumerate(objects):
            item = self._make_item(
                obj.name, (kind, i), obj.visible if check else None
            )
            if kind == "solid":
                for j, cut in enumerate(obj.cuts):
                    item.addChild(self._make_item(cut.name, ("cut", i, j)))
            group.addChild(item)
        if check:
            self._check_group(group, [obj.visible for obj in objects])
        return group

    def _bound_group(self):
        """Return the boundary-face tree group."""
        bounds = self._make_item("Boundaries", ("boundaries", 0))
        faces = self.project.sim.face_visible
        for i, name in enumerate(FACE_NAMES):
            label = f"{name} ({self.project.sim.boundaries[i]})"
            bounds.addChild(self._make_item(label, ("boundary", i), faces[i]))
        self._check_group(bounds, faces)
        return bounds

    def _rebuild_tree(self):
        """Fill tree items for the current project."""
        self.tree.clear()
        root = QTreeWidgetItem(["Project"])
        root.addChildren(
            [
                self._object_group("Materials", self.project.materials, "material"),
                self._object_group("Solids", self.project.solids, "solid"),
                self._object_group("Ports", self.project.ports, "port"),
                self._object_group("Lumped", self.project.lumped, "lumped"),
                self._bound_group(),
                self._make_item("Axes", ("axes", 0), self.project.axes_visible),
                self._make_item("Grid", ("grid", 0), self.project.grid_visible),
                self._make_item("Mesh", ("mesh", 0), self._mesh_visible),
                self._make_item("Simulation", ("sim", 0)),
                self._make_item("Results", ("results", 0)),
            ]
        )
        self.tree.addTopLevelItem(root)
        self.tree.expandAll()

    def _find_data(self, item, data):
        """Return the descendant whose stored data matches, if any."""
        if item.data(0, Qt.ItemDataRole.UserRole) == data:
            return item
        for row in range(item.childCount()):
            found = self._find_data(item.child(row), data)
            if found is not None:
                return found
        return None

    def _tree_item(self, kind, index):
        """Return the tree item stored for one kind and index."""
        root = self.tree.topLevelItem(0)
        if root is None:
            return None
        return self._find_data(root, (kind, index))

    def _select_item(self, kind, index, additive=False):
        """Select a tree item by stored kind and index."""
        item = self._tree_item(kind, index)
        if item is None:
            return
        if additive:
            self._toggle_item(item)
            return
        self._activate_item(item)

    def _activate_item(self, item):
        """Make one tree item the exclusive current selection."""
        same = self.tree.currentItem() is item
        self.tree.clearSelection()
        item.setSelected(True)
        self.tree.setCurrentItem(item)
        if same:
            self._refresh_view()

    def _toggle_item(self, item):
        """Add or remove one tree item from the current selection."""
        selected = item.isSelected()
        item.setSelected(not selected)
        if selected:
            if self.tree.currentItem() is item:
                remaining = self.tree.selectedItems()
                self.tree.setCurrentItem(remaining[0] if remaining else None)
            return
        self.tree.setCurrentItem(item)

    def _ctrl_down(self):
        """Return True if the control key is held."""
        return bool(
            QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier
        )

    def _clear_form(self):
        """Remove all property editor rows."""
        while self.prop_form.rowCount():
            self.prop_form.removeRow(0)
        self.fields = {}

    def _set_tip(self, widget, label):
        """Attach a hover tooltip to a property row."""
        tip = _prop_tip(label)
        if not tip:
            return
        widget.setToolTip(tip)
        row_label = self.prop_form.labelForField(widget)
        if row_label is not None:
            row_label.setToolTip(tip)

    def _add_field(self, label, value, readonly=False):
        """Add one editable property field."""
        edit = QLineEdit(str(value))
        edit.setReadOnly(readonly)
        if not readonly:
            edit.editingFinished.connect(self._apply_fields)
        self.prop_form.addRow(label, edit)
        self.fields[label] = edit
        self._set_tip(edit, label)

    def _add_choice(self, label, value, choices, editable=True, enabled=True):
        """Add a drop-down property field."""
        combo = QComboBox()
        combo.setEditable(editable)
        combo.addItems([str(choice) for choice in choices])
        combo.setCurrentText(str(value))
        combo.setEnabled(enabled)
        if enabled:
            combo.currentTextChanged.connect(self._apply_fields)
        self.prop_form.addRow(label, combo)
        self.fields[label] = combo
        self._set_tip(combo, label)

    def _add_check(self, label, checked):
        """Add one checkbox property field."""
        box = QCheckBox()
        box.setChecked(checked)
        box.toggled.connect(self._apply_fields)
        self.prop_form.addRow(label, box)
        self.fields[label] = box
        self._set_tip(box, label)

    def _on_select(self, current, _previous):
        """Show properties for the selected tree item and refresh the view."""
        self._updating = True
        try:
            self._clear_form()
            if current is None:
                self._refresh_view()
                return
            data = current.data(0, Qt.ItemDataRole.UserRole)
            if not data:
                self._refresh_view()
                return
            self._show_item(data)
            self._refresh_view()
        finally:
            self._updating = False

    def _on_tree_selection(self):
        """Refresh the 3D view when the tree selection changes."""
        if not self._updating:
            self._refresh_view()

    def _show_item(self, data):
        """Fill the property form for one tree item."""
        kind, index = data[0], data[1]
        if kind == "material":
            self._show_material(self.project.materials[index])
        elif kind == "solid":
            self._show_solid(self.project.solids[index])
        elif kind == "cut":
            self._show_solid(self.project.solids[index].cuts[data[2]], cut=True)
        elif kind == "port":
            port = self.project.ports[index]
            self._add_field("name", port.name)
            self._add_field("number", port.number)
            self._add_rect_fields(port, port.start, port.stop)
            self._add_field("prop_dir", port.prop_dir)
            self._add_field("exc_dir", port.exc_dir)
            self._add_field("meas_shift", port.meas_shift)
            self._add_field("feed_r", port.feed_r)
            self._add_check("show_prop_arrow", port.show_prop_arrow)
            self._add_check("show_exc_arrows", port.show_exc_arrows)
        elif kind == "lumped":
            self._show_lumped(self.project.lumped[index])
        elif kind == "boundaries":
            for i, name in enumerate(FACE_NAMES):
                self._add_field(f"{name}_pad", self.project.sim.pads[i])
        elif kind == "boundary":
            self._add_choice("type", self.project.sim.boundaries[index], BC_TYPES)
            self._add_field("pad", self.project.sim.pads[index])
        elif kind == "grid":
            self._add_field("spacing", self.project.grid_spacing)
            self._add_choice("plane", self.project.grid_plane, GRID_PLANES, editable=False)
        elif kind == "mesh":
            self._show_mesh()
        elif kind == "sim":
            sim = self.project.sim
            self._add_field("f0", sim.f0)
            self._add_field("fc", sim.fc)
            self._add_field("mesh_res", sim.mesh_res)
            self._add_field("feed_shift_scale", sim.feed_shift_scale)
            self._add_field("nr_ts", sim.nr_ts)
            self._add_field("end_criteria", sim.end_criteria)
            self._add_field("ref_impedance", sim.ref_impedance)
        elif kind == "results":
            self.tabs.setCurrentIndex(1)

    def _show_lumped(self, element):
        """Fill the property form for one lumped element."""
        self._add_field("name", element.name)
        self._add_rect_fields(element, element.start, element.stop)
        self._add_choice("ny", element.ny, ("x", "y", "z"), editable=False)
        self._add_field("R", element.resistance)
        self._add_field("C", element.capacitance)
        self._add_field("L", element.inductance)
        self._add_check("caps", element.caps)
        self._add_choice("LEtype", element.le_type, ("0", "1"), editable=False)

    def _show_material(self, material):
        """Fill the property form for one material."""
        locked = material.kind == "PEC"
        self._add_field("name", material.name, locked)
        if not locked:
            self._add_field("mue", material.mue)
            self._add_field("epsilon", material.epsilon)
            self._add_field("kappa", material.kappa)
            self._add_field("sigma", material.sigma)
        self._add_color(material.color)
        self._add_field("transparency", material.transparency)
        self._add_choice("display", material.display, DISPLAY_KINDS, editable=False)

    def _add_color(self, value):
        """Add a color button that opens the color picker."""
        button = QPushButton()
        self._set_color_button(button, value)
        button.clicked.connect(self._pick_color)
        self.prop_form.addRow("color", button)
        self.fields["color"] = button
        self._set_tip(button, "color")

    def _set_color_button(self, button, value):
        """Show a hex color on the color button."""
        color = QColor(value)
        name = color.name() if color.isValid() else str(value)
        ink = "#111111" if color.isValid() and color.lightness() > 140 else "#e8edf4"
        button.setText(name)
        button.setStyleSheet(f"background: {name}; color: {ink};")

    def _pick_color(self):
        """Open the color wheel and apply the chosen material color."""
        button = self.fields["color"]
        chosen = QColorDialog.getColor(
            QColor(button.text()),
            self,
            "Color",
            QColorDialog.ColorDialogOption.DontUseNativeDialog,
        )
        if not chosen.isValid():
            return
        self._set_color_button(button, chosen.name())
        self._apply_fields()

    def _show_solid(self, solid, cut=False):
        """Fill the property form for one solid or stored cut."""
        names = [material.name for material in self.project.materials]
        self._add_field("name", solid.name)
        self._add_choice("kind", solid.kind, SOLID_KINDS, editable=False)
        self._add_choice("material", solid.material, names, editable=False)
        if solid.kind == "sphere":
            self._add_xyz(solid, "origin", solid.center)
            self._add_field("radius", solid.params.get("radius", solid.radius))
        elif solid.kind == "cylinder":
            self._add_cylinder_fields(solid)
        elif solid.kind == "arc":
            self._add_arc_fields(solid)
        else:
            self._add_rect_fields(solid, solid.start, solid.stop)
        if not cut:
            self._add_field("priority", solid.priority)

    def _add_rect_fields(self, obj, start, stop):
        """Add origin and size fields for a rectangular box."""
        self._add_xyz(obj, "origin", start)
        self._add_xyz(obj, "size", [stop[i] - start[i] for i in range(3)])

    def _add_cylinder_fields(self, solid):
        """Add origin, axis, diameter, and height fields for a cylinder."""
        axis = _cylinder_axis(solid.start, solid.stop)
        self._add_xyz(solid, "origin", solid.start)
        self._add_choice("axis", "xyz"[axis], ("x", "y", "z"), editable=False)
        self._add_field("diameter", solid.params.get("diameter", 2 * solid.radius))
        height = solid.stop[axis] - solid.start[axis]
        self._add_field("height", solid.params.get("height", height))

    def _add_arc_fields(self, solid):
        """Add origin, axis, radius, width, angles, and thickness for an arc."""
        self._add_xyz(solid, "origin", solid.center)
        axis = solid.axis if solid.axis in "xyz" else "z"
        self._add_choice("axis", axis, ("x", "y", "z"), editable=False)
        self._add_field("radius", solid.params.get("radius", solid.radius))
        self._add_field("width", solid.params.get("width", solid.width))
        self._add_field("start_angle", solid.params.get("start_angle", solid.start_angle))
        self._add_field("sweep", solid.params.get("sweep", solid.sweep))
        self._add_field("thickness", solid.params.get("thickness", solid.thickness))

    def _add_xyz(self, obj, prefix, values):
        """Add x/y/z fields for one coordinate triple."""
        for axis, value in zip("xyz", values):
            key = f"{prefix}_{axis}"
            self._add_field(key, obj.params.get(key, value))

    def _text(self, label):
        """Return the current text of a property field."""
        widget = self.fields[label]
        if isinstance(widget, QComboBox):
            return widget.currentText().strip()
        return widget.text().strip()

    def _xyz(self, obj, prefix):
        """Return one coordinate triple from the property form."""
        texts = [self._text(f"{prefix}_{axis}") for axis in "xyz"]
        values = [eval_geom(text, self.project.variables) for text in texts]
        for axis, text in zip("xyz", texts):
            set_geom(obj, f"{prefix}_{axis}", text, self.project.variables)
        return values

    def _pad(self, label):
        """Return a non-negative padding value from a property field."""
        pad = float(self._text(label))
        if pad < 0:
            raise ValueError("pad must be >= 0")
        return pad

    def _apply_fields(self):
        """Write property editor values back into the project."""
        if self._updating:
            return
        current = self.tree.currentItem()
        if current is None:
            return
        data = current.data(0, Qt.ItemDataRole.UserRole)
        if not data or not self.fields:
            return
        kind = data[0]
        try:
            rebuild = self._write_fields(data, current)
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid value", str(exc))
            if kind in ("material", "solid", "port", "cut", "lumped"):
                self._on_select(current, None)
            return
        if kind != "mesh":
            self._mark_dirty()
        if rebuild:
            self._on_select(current, None)
            return
        self._refresh_view()

    def _write_fields(self, data, current):
        """Apply the property form to the selected object."""
        kind, index = data[0], data[1]
        if kind == "material":
            return self._apply_material(index, current)
        if kind == "solid":
            return self._apply_solid(index, current)
        if kind == "cut":
            return self._apply_cut(index, data[2], current)
        if kind == "port":
            self._apply_port(index, current)
        elif kind == "lumped":
            self._apply_lumped(index, current)
        elif kind == "mesh":
            self._apply_mesh()
        else:
            self._apply_setup(kind, index, current)
        return False

    def _apply_material(self, index, current):
        """Write material property values back into the project."""
        material = self.project.materials[index]
        color = self._text("color")
        if not QColor(color).isValid():
            raise ValueError("color must be a valid color, for example #c4a35a")
        transparency = float(self._text("transparency"))
        if transparency < 0 or transparency > 1:
            raise ValueError("transparency must be between 0 and 1")
        display = self._text("display")
        if display not in DISPLAY_KINDS:
            raise ValueError("display must be solid or wireframe")
        if material.kind == "PEC":
            material.color = color
            material.transparency = transparency
            material.display = display
            return False
        old = material.name
        name = self._text("name")
        if not name:
            raise ValueError("name must not be empty")
        if name == "PEC":
            raise ValueError("PEC is reserved for the built-in conductor")
        names = [item.name for item in self.project.materials]
        if name != old and name in names:
            raise ValueError(f"{name} already exists")
        mue = _material_value(self._text("mue"), "mue", 0.0, True)
        epsilon = _material_value(self._text("epsilon"), "epsilon", 0.0, True)
        kappa = _material_value(self._text("kappa"), "kappa", 0.0)
        sigma = _material_value(self._text("sigma"), "sigma", 0.0)
        material.name = name
        material.mue = mue
        material.epsilon = epsilon
        material.kappa = kappa
        material.sigma = sigma
        material.color = color
        material.transparency = transparency
        material.display = display
        if material.name != old:
            for solid in self.project.solids:
                for item in each_solid(solid):
                    if item.material == old:
                        item.material = material.name
        current.setText(0, material.name)
        return False

    def _apply_solid(self, index, current):
        """Write solid property values back into the project."""
        solid = self.project.solids[index]
        saved = _clone_solid(solid, solid.name)
        try:
            rebuild = self._apply_solid_obj(solid, current)
            if solid.cuts:
                remaining_mesh(solid)
            return rebuild
        except ValueError:
            self.project.solids[index] = saved
            current.setText(0, saved.name)
            raise

    def _apply_cut(self, solid_index, cut_index, current):
        """Write cut property values and keep the parent boolean valid."""
        solid = self.project.solids[solid_index]
        cut = solid.cuts[cut_index]
        saved = _clone_solid(cut, cut.name)
        try:
            rebuild = self._apply_solid_obj(cut, current)
            remaining_mesh(solid)
            current.setText(0, cut.name)
            return rebuild
        except ValueError:
            solid.cuts[cut_index] = saved
            current.setText(0, saved.name)
            raise

    def _apply_solid_obj(self, solid, current):
        """Write property values into one solid or cut."""
        kind = self._text("kind")
        if kind not in SOLID_KINDS:
            raise ValueError("kind must be box, cylinder, sphere, or arc")
        material = self._text("material")
        if material not in [item.name for item in self.project.materials]:
            raise ValueError("unknown material")
        solid.name = self._text("name")
        solid.material = material
        if "priority" in self.fields:
            solid.priority = int(self._text("priority"))
        current.setText(0, solid.name)
        if kind != solid.kind:
            solid.kind = kind
            if kind == "arc":
                self._seed_arc(solid)
            return True
        if kind == "sphere":
            solid.center = self._xyz(solid, "origin")
            solid.radius = set_geom(
                solid, "radius", self._text("radius"), self.project.variables
            )
        elif kind == "cylinder":
            self._apply_cylinder(solid)
        elif kind == "arc":
            self._apply_arc(solid)
        else:
            solid.start, solid.stop = self._rect_from_fields(solid)
        if kind in ("cylinder", "sphere") and solid.radius <= 0:
            raise ValueError("radius must be > 0")
        if kind == "arc":
            check_arc(solid)
        return False

    def _rect_from_fields(self, obj):
        """Return box start/stop from origin and size fields."""
        origin = self._xyz(obj, "origin")
        size = self._xyz(obj, "size")
        return origin, [origin[i] + size[i] for i in range(3)]

    def _apply_cylinder(self, solid):
        """Write cylinder origin, axis, diameter, and height into the solid."""
        axis_name = self._text("axis")
        if axis_name not in "xyz":
            raise ValueError("axis must be x, y, or z")
        diameter = set_geom(
            solid, "diameter", self._text("diameter"), self.project.variables
        )
        height = set_geom(
            solid, "height", self._text("height"), self.project.variables
        )
        if diameter <= 0:
            raise ValueError("diameter must be > 0")
        if height == 0:
            raise ValueError("height must be nonzero")
        origin = self._xyz(solid, "origin")
        axis = "xyz".index(axis_name)
        solid.start = origin
        solid.stop = list(origin)
        solid.stop[axis] = origin[axis] + height
        solid.radius = diameter / 2

    def _seed_arc(self, solid):
        """Fill usable arc defaults when a solid is changed to an arc."""
        if solid.axis not in "xyz":
            solid.axis = "z"
        if solid.width <= 0:
            solid.width = 1.0
        if solid.radius <= 0.5 * solid.width:
            solid.radius = solid.width
        if solid.sweep == 0 or abs(solid.sweep) > 360:
            solid.sweep = 90.0

    def _apply_arc(self, solid):
        """Write arc origin, axis, radius, width, angles, and thickness."""
        axis_name = self._text("axis")
        if axis_name not in "xyz":
            raise ValueError("axis must be x, y, or z")
        solid.axis = axis_name
        solid.center = self._xyz(solid, "origin")
        solid.radius = set_geom(
            solid, "radius", self._text("radius"), self.project.variables
        )
        solid.width = set_geom(
            solid, "width", self._text("width"), self.project.variables
        )
        solid.start_angle = set_geom(
            solid, "start_angle", self._text("start_angle"), self.project.variables
        )
        solid.sweep = set_geom(
            solid, "sweep", self._text("sweep"), self.project.variables
        )
        solid.thickness = set_geom(
            solid, "thickness", self._text("thickness"), self.project.variables
        )

    def _apply_port(self, index, current):
        """Write port property values back into the project."""
        port = self.project.ports[index]
        port.name = self._text("name")
        port.number = int(self._text("number"))
        port.start, port.stop = self._rect_from_fields(port)
        port.prop_dir = self._text("prop_dir")
        port.exc_dir = self._text("exc_dir")
        port.meas_shift = float(self._text("meas_shift"))
        port.feed_r = float(self._text("feed_r"))
        port.show_prop_arrow = self.fields["show_prop_arrow"].isChecked()
        port.show_exc_arrows = self.fields["show_exc_arrows"].isChecked()
        current.setText(0, port.name)

    def _apply_lumped(self, index, current):
        """Write lumped-element property values back into the project."""
        element = self.project.lumped[index]
        saved = _clone_lumped(element, element.name)
        try:
            name = self._text("name")
            if not name:
                raise ValueError("name must not be empty")
            names = [
                item.name
                for i, item in enumerate(self.project.lumped)
                if i != index
            ]
            names.extend(material.name for material in self.project.materials)
            names.extend(port.name for port in self.project.ports)
            if name in names:
                raise ValueError(f"{name} already exists")
            element.name = name
            element.start, element.stop = self._rect_from_fields(element)
            element.ny = ny_name(self._text("ny"))
            element.resistance = float(self._text("R"))
            element.capacitance = float(self._text("C"))
            element.inductance = float(self._text("L"))
            element.caps = self.fields["caps"].isChecked()
            element.le_type = int(self._text("LEtype"))
            check_lumped(element)
            current.setText(0, element.name)
        except ValueError:
            self.project.lumped[index] = saved
            current.setText(0, saved.name)
            raise

    def _apply_setup(self, kind, index, current):
        """Write boundary or simulation property values back into the project."""
        if kind == "boundaries":
            self.project.sim.pads = [self._pad(f"{name}_pad") for name in FACE_NAMES]
        elif kind == "boundary":
            self.project.sim.boundaries[index] = self._text("type")
            self.project.sim.pads[index] = self._pad("pad")
            current.setText(
                0, f"{FACE_NAMES[index]} ({self.project.sim.boundaries[index]})"
            )
        elif kind == "grid":
            spacing = float(self._text("spacing"))
            if spacing <= 0:
                raise ValueError("spacing must be > 0")
            self.project.grid_spacing = spacing
            plane = self._text("plane")
            if plane not in GRID_PLANES:
                raise ValueError("plane must be xy, xz, or yz")
            self.project.grid_plane = plane
        elif kind == "sim":
            sim = self.project.sim
            sim.f0 = float(self._text("f0"))
            sim.fc = float(self._text("fc"))
            sim.mesh_res = float(self._text("mesh_res"))
            scale = float(self._text("feed_shift_scale"))
            if scale < 0:
                raise ValueError("feed_shift_scale must be >= 0")
            sim.feed_shift_scale = scale
            sim.nr_ts = int(float(self._text("nr_ts")))
            criteria = float(self._text("end_criteria"))
            if criteria >= 0:
                raise ValueError("end_criteria must be < 0 dB")
            sim.end_criteria = criteria
            sim.ref_impedance = float(self._text("ref_impedance"))

    def _selected_kind(self, kind, objects):
        """Return selected objects of one kind, including the current item."""
        found = []
        seen = set()
        items = list(self.tree.selectedItems())
        current = self.tree.currentItem()
        if current is not None and current not in items:
            items.append(current)
        for item in items:
            data = item.data(0, Qt.ItemDataRole.UserRole)
            if data and data[0] == kind and data[1] not in seen:
                seen.add(data[1])
                found.append((data[1], objects[data[1]]))
        found.sort(key=lambda pair: pair[0])
        return found

    def _selected_solids(self):
        """Return selected solids as (index, solid) pairs in tree order."""
        return self._selected_kind("solid", self.project.solids)

    def _selected_ports(self):
        """Return selected ports as (index, port) pairs in tree order."""
        return self._selected_kind("port", self.project.ports)

    def _selected_lumped(self):
        """Return selected lumped elements as (index, element) pairs."""
        return self._selected_kind("lumped", self.project.lumped)

    def _default_material(self):
        """Return the first material name, creating PEC if the list is empty."""
        if not self.project.materials:
            self.project.materials.append(pec_material())
        return self.project.materials[0].name

    def _material_named(self, name):
        """Return the named material, or a default display material."""
        for material in self.project.materials:
            if material.name == name:
                return material
        return Material(name, "material")

    def _add_solid(self, kind):
        """Append a new solid of the given kind and select it."""
        self._apply_fields()
        prefix = kind.capitalize()
        name = unique_name([solid.name for solid in self.project.solids], prefix)
        material = self._default_material()
        if kind == "sphere":
            solid = Solid(
                name, material, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0, kind,
                [0.0, 0.0, 0.0], 0.5,
            )
        elif kind == "cylinder":
            solid = Solid(
                name, material, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0, kind,
                [0.0, 0.0, 0.0], 0.5,
            )
        elif kind == "arc":
            solid = Solid(
                name, material, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0, kind,
                [0.0, 0.0, 0.0], 5.0, width=1.0,
            )
        else:
            solid = Solid(name, material, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 0, kind)
        self.project.solids.append(solid)
        self._mark_dirty()
        self._fill_tree()
        self._select_item("solid", len(self.project.solids) - 1)
        self.log.appendPlainText(f"Added {solid.name}.")

    def _add_box(self):
        """Add a default box solid."""
        self._add_solid("box")

    def _add_cylinder(self):
        """Add a default cylinder solid."""
        self._add_solid("cylinder")

    def _add_sphere(self):
        """Add a default sphere solid."""
        self._add_solid("sphere")

    def _add_arc(self):
        """Add a default arc solid."""
        self._add_solid("arc")

    def _add_port(self):
        """Add a default microstrip port and select it."""
        self._apply_fields()
        name = unique_name([port.name for port in self.project.ports], "Port")
        numbers = [port.number for port in self.project.ports]
        number = max(numbers) + 1 if numbers else 1
        port = Port(
            name,
            number,
            [0.0, -1.7, 1.524],
            [10.0, 1.7, 0.0],
            meas_shift=4.0,
        )
        self.project.ports.append(port)
        self._mark_dirty()
        self._fill_tree()
        self._select_item("port", len(self.project.ports) - 1)
        self.log.appendPlainText(f"Added {port.name}.")

    def _add_lumped(self):
        """Add a default openEMS lumped element and select it."""
        self._apply_fields()
        used = [element.name for element in self.project.lumped]
        used.extend(material.name for material in self.project.materials)
        used.extend(port.name for port in self.project.ports)
        name = unique_name(used, "Lumped")
        element = LumpedElement(name, [0.0, -0.5, 0.0], [1.0, 0.5, 0.0])
        self.project.lumped.append(element)
        self._mark_dirty()
        self._fill_tree()
        self._select_item("lumped", len(self.project.lumped) - 1)
        self.log.appendPlainText(f"Added {element.name}.")

    def _add_material(self):
        """Add a material from the creation dialog and select it."""
        self._apply_fields()
        used = [material.name for material in self.project.materials]
        name = unique_name(used, "Material")
        dialog = MaterialDialog(self, name, used)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        material = dialog.material()
        self.project.materials.append(material)
        self._mark_dirty()
        self._fill_tree()
        self._select_item("material", len(self.project.materials) - 1)
        self.log.appendPlainText(f"Added material {material.name}.")

    def _edit_variables(self):
        """Open the design-variable window and refresh bound geometry."""
        self._apply_fields()
        dialog = VariablesDialog(self, self.project.variables)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            variables = dialog.variables()
            previous = self.project.variables
            self.project.variables = variables
            try:
                resolve_geometry(self.project)
                for solid in self.project.solids:
                    for item in each_solid(solid):
                        if item.kind in ("cylinder", "sphere") and item.radius <= 0:
                            raise ValueError("radius must be > 0")
                        if item.kind == "arc":
                            check_arc(item)
                    if solid.cuts:
                        remaining_mesh(solid)
                for element in self.project.lumped:
                    check_lumped(element)
            except ValueError:
                self.project.variables = previous
                resolve_geometry(self.project)
                raise
        except ValueError as exc:
            QMessageBox.warning(self, "Design Variables", str(exc))
            return
        self._mark_dirty()
        current = self.tree.currentItem()
        if current is not None:
            self._on_select(current, None)
        else:
            self._refresh_view()
        self.log.appendPlainText("Updated design variables.")

    def _duplicate(self):
        """Copy the selected solid under a new unique name."""
        self._apply_fields()
        selected = self._selected_solids()
        if len(selected) != 1:
            QMessageBox.warning(self, "Duplicate", "Select one solid to duplicate.")
            return
        solid = selected[0][1]
        name = unique_name(
            [item.name for item in self.project.solids], f"{solid.name}_copy"
        )
        self.project.solids.append(_clone_solid(solid, name))
        self._mark_dirty()
        self._fill_tree()
        self._select_item("solid", len(self.project.solids) - 1)
        self.log.appendPlainText(f"Duplicated {solid.name} as {name}.")

    def _focused_edit(self):
        """Return the focused text editor, if any."""
        widget = QApplication.focusWidget()
        if isinstance(widget, (QLineEdit, QPlainTextEdit)):
            return widget
        return None

    def _copy(self):
        """Copy selected solids, ports, and lumped elements with their bindings."""
        self._apply_fields()
        solids = [
            _clone_solid(solid, solid.name) for _index, solid in self._selected_solids()
        ]
        ports = [
            _clone_port(port, port.name, port.number)
            for _index, port in self._selected_ports()
        ]
        lumped = [
            _clone_lumped(element, element.name)
            for _index, element in self._selected_lumped()
        ]
        if not solids and not ports and not lumped:
            edit = self._focused_edit()
            if edit is not None:
                edit.copy()
                return
            QMessageBox.warning(
                self,
                "Copy",
                "Select one or more solids, ports, or lumped elements to copy.",
            )
            return
        used = {
            item.material
            for solid in solids
            for item in each_solid(solid)
        }
        materials = [
            _clone_material(material)
            for material in self.project.materials
            if material.name in used
        ]
        self._clipboard = {
            "solids": solids,
            "ports": ports,
            "lumped": lumped,
            "materials": materials,
            "variables": dict(self.project.variables),
        }
        self.log.appendPlainText(
            f"Copied {len(solids)} solid(s), {len(ports)} port(s), "
            f"and {len(lumped)} lumped element(s)."
        )

    def _restore_clip_vars(self, objects):
        """Add missing design variables used by copied geometry."""
        needed = set()
        items = []
        for obj in objects:
            if hasattr(obj, "cuts"):
                items.extend(each_solid(obj))
            else:
                items.append(obj)
        for obj in items:
            for text in obj.params.values():
                needed.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(text)))
        needed.difference_update(GEOM_FUNCS)
        for name in needed:
            if (
                name not in self.project.variables
                and name in self._clipboard["variables"]
            ):
                self.project.variables[name] = self._clipboard["variables"][name]

    def _paste_solids(self):
        """Paste clipboard solids under unique names."""
        used = [solid.name for solid in self.project.solids]
        pasted = []
        for solid in self._clipboard["solids"]:
            name = unique_name(used, solid.name)
            used.append(name)
            pasted.append(_clone_solid(solid, name))
        self.project.solids.extend(pasted)
        return pasted

    def _paste_ports(self):
        """Paste clipboard ports under unique names and numbers."""
        used = [port.name for port in self.project.ports]
        numbers = {port.number for port in self.project.ports}
        pasted = []
        for port in self._clipboard.get("ports", []):
            name = unique_name(used, port.name)
            used.append(name)
            number = port.number
            if number in numbers:
                number = 1
                while number in numbers:
                    number += 1
            numbers.add(number)
            pasted.append(_clone_port(port, name, number))
        self.project.ports.extend(pasted)
        return pasted

    def _paste_lumped(self):
        """Paste clipboard lumped elements under unique names."""
        used = [element.name for element in self.project.lumped]
        used.extend(material.name for material in self.project.materials)
        used.extend(port.name for port in self.project.ports)
        pasted = []
        for element in self._clipboard.get("lumped", []):
            name = unique_name(used, element.name)
            used.append(name)
            pasted.append(_clone_lumped(element, name))
        self.project.lumped.extend(pasted)
        return pasted

    def _paste(self):
        """Paste copied solids, ports, and lumped elements."""
        if not self._clipboard:
            edit = self._focused_edit()
            if edit is not None:
                edit.paste()
                return
            QMessageBox.warning(
                self,
                "Paste",
                "Copy one or more solids, ports, or lumped elements first.",
            )
            return
        names = [material.name for material in self.project.materials]
        for material in self._clipboard["materials"]:
            if material.name not in names:
                self.project.materials.append(_clone_material(material))
                names.append(material.name)
        clip_ports = self._clipboard.get("ports", [])
        clip_lumped = self._clipboard.get("lumped", [])
        self._restore_clip_vars(
            self._clipboard["solids"] + clip_ports + clip_lumped
        )
        solids = self._paste_solids()
        ports = self._paste_ports()
        lumped = self._paste_lumped()
        resolve_geometry(self.project)
        self._mark_dirty()
        self._fill_tree()
        if lumped and not solids and not ports:
            self._select_item("lumped", len(self.project.lumped) - 1)
        elif ports and not solids:
            self._select_item("port", len(self.project.ports) - 1)
        elif solids:
            self._select_item("solid", len(self.project.solids) - 1)
        self.log.appendPlainText(
            f"Pasted {len(solids)} solid(s), {len(ports)} port(s), "
            f"and {len(lumped)} lumped element(s)."
        )

    def _selected_cuts(self):
        """Return selected cuts as (solid index, cut index) pairs."""
        found = []
        seen = set()
        items = list(self.tree.selectedItems())
        current = self.tree.currentItem()
        if current is not None and current not in items:
            items.append(current)
        for item in items:
            data = item.data(0, Qt.ItemDataRole.UserRole)
            if data and data[0] == "cut" and data[1:] not in seen:
                seen.add(data[1:])
                found.append((data[1], data[2]))
        found.sort()
        return found

    def _delete(self):
        """Delete the selected solids, cuts, port, lumped element, or material."""
        self._apply_fields()
        selected = self._selected_solids()
        cuts = self._selected_cuts()
        if selected or cuts:
            solid_ids = {index for index, _solid in selected}
            for solid_index, cut_index in reversed(cuts):
                if solid_index not in solid_ids:
                    del self.project.solids[solid_index].cuts[cut_index]
            for index, _solid in reversed(selected):
                del self.project.solids[index]
            self._mark_dirty()
            self._fill_tree()
            self._refresh_view()
            if selected:
                self.log.appendPlainText(f"Deleted {len(selected)} solid(s).")
            if cuts:
                kept = [pair for pair in cuts if pair[0] not in solid_ids]
                if kept:
                    self.log.appendPlainText(f"Deleted {len(kept)} cut(s).")
            return
        current = self.tree.currentItem()
        data = current.data(0, Qt.ItemDataRole.UserRole) if current else None
        if data and data[0] == "port":
            port = self.project.ports[data[1]]
            del self.project.ports[data[1]]
            self._mark_dirty()
            self._fill_tree()
            self._refresh_view()
            self.log.appendPlainText(f"Deleted {port.name}.")
            return
        if data and data[0] == "lumped":
            element = self.project.lumped[data[1]]
            del self.project.lumped[data[1]]
            self._mark_dirty()
            self._fill_tree()
            self._refresh_view()
            self.log.appendPlainText(f"Deleted {element.name}.")
            return
        if not data or data[0] != "material":
            QMessageBox.warning(
                self,
                "Delete",
                "Select a solid, cut, port, lumped element, or material to delete.",
            )
            return
        material = self.project.materials[data[1]]
        if material.kind == "PEC":
            QMessageBox.warning(self, "Delete", "PEC cannot be deleted.")
            return
        used = any(
            item.material == material.name
            for solid in self.project.solids
            for item in each_solid(solid)
        )
        if used:
            QMessageBox.warning(
                self, "Delete", f"{material.name} is still used by a solid."
            )
            return
        del self.project.materials[data[1]]
        self._mark_dirty()
        self._fill_tree()
        self._refresh_view()
        self.log.appendPlainText(f"Deleted material {material.name}.")

    def _unite(self):
        """Assign selected solids the first selected material."""
        self._apply_fields()
        selected = self._selected_solids()
        if len(selected) < 2:
            QMessageBox.warning(self, "Unite", "Select at least two solids to unite.")
            return
        material = selected[0][1].material
        for _index, solid in selected:
            solid.material = material
        self._mark_dirty()
        self._refresh_view()
        names = ", ".join(solid.name for _index, solid in selected)
        self.log.appendPlainText(f"United {names} as {material}.")

    def _subtract(self):
        """Store tool solids as cuts on each blank and remove the tools."""
        self._apply_fields()
        selected = self._selected_solids()
        if len(selected) < 2:
            QMessageBox.warning(
                self, "Subtract", "Select at least two solids to subtract."
            )
            return
        dialog = SubtractDialog(self, selected)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        blanks, tools = dialog.parts()
        try:
            for blank in blanks:
                trial = _clone_solid(blank, blank.name)
                trial.cuts.extend(_clone_solid(tool, tool.name) for tool in tools)
                remaining_mesh(trial)
        except ValueError as exc:
            QMessageBox.warning(self, "Subtract", str(exc))
            return
        for blank in blanks:
            blank.cuts.extend(_clone_solid(tool, tool.name) for tool in tools)
        tool_ids = {id(tool) for tool in tools}
        self.project.solids = [
            solid for solid in self.project.solids if id(solid) not in tool_ids
        ]
        self._mark_dirty()
        self._fill_tree()
        self._refresh_view()
        tool_names = ", ".join(solid.name for solid in tools)
        blank_names = ", ".join(solid.name for solid in blanks)
        self.log.appendPlainText(f"Subtracted {tool_names} from {blank_names}.")

    def _set_group_visible(self, title, visible):
        """Set visibility for every object in a named tree group."""
        groups = {
            "Solids": self.project.solids,
            "Ports": self.project.ports,
            "Lumped": self.project.lumped,
        }
        objects = groups.get(title)
        if objects is None:
            return False
        for obj in objects:
            obj.visible = visible
        return True

    def _set_item_visible(self, item, visible):
        """Write visibility for a solid, port, lumped, or boundary tree item."""
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if not data:
            return self._set_group_visible(item.text(0), visible)
        kind, index = data[0], data[1]
        objects = {
            "solid": self.project.solids,
            "port": self.project.ports,
            "lumped": self.project.lumped,
        }
        if kind in objects:
            objects[kind][index].visible = visible
        elif kind == "boundary":
            self.project.sim.face_visible[index] = visible
        elif kind == "boundaries":
            self.project.sim.face_visible = [visible] * 6
        elif kind == "axes":
            self.project.axes_visible = visible
        elif kind == "grid":
            self.project.grid_visible = visible
        elif kind == "mesh" and not (visible and self._mesh is None):
            self._mesh_visible = visible
        else:
            return False
        return True

    def _sync_checks(self):
        """Refresh tree checkboxes from the current visibility flags."""
        self._updating = True
        try:
            root = self.tree.topLevelItem(0)
            solids, ports = root.child(1), root.child(2)
            lumped, bounds = root.child(3), root.child(4)
            self._check_item(root.child(5), self.project.axes_visible)
            self._check_item(root.child(6), self.project.grid_visible)
            self._check_item(root.child(7), self._mesh_visible)
            for i, solid in enumerate(self.project.solids):
                self._check_item(solids.child(i), solid.visible)
            self._check_group(solids, [solid.visible for solid in self.project.solids])
            for i, port in enumerate(self.project.ports):
                self._check_item(ports.child(i), port.visible)
            self._check_group(ports, [port.visible for port in self.project.ports])
            for i, element in enumerate(self.project.lumped):
                self._check_item(lumped.child(i), element.visible)
            self._check_group(
                lumped, [element.visible for element in self.project.lumped]
            )
            faces = self.project.sim.face_visible
            for i, visible in enumerate(faces):
                self._check_item(bounds.child(i), visible)
            self._check_group(bounds, faces)
        finally:
            self._updating = False

    def _on_tree_item(self, item, _column):
        """Apply a tree checkbox change to the 3D view."""
        if self._updating:
            return
        checkable = item.flags() & Qt.ItemFlag.ItemIsUserCheckable
        if not checkable:
            return
        if item.checkState(0) == Qt.CheckState.PartiallyChecked:
            return
        visible = item.checkState(0) == Qt.CheckState.Checked
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if data and data[0] == "mesh" and visible and self._mesh is None:
            QMessageBox.information(
                self, "Mesh", "Validate or run a simulation to generate the mesh."
            )
            self._sync_checks()
            return
        if not self._set_item_visible(item, visible):
            return
        self._sync_checks()
        if not data or data[0] != "mesh":
            self._mark_dirty()
        self._refresh_view()

    def _set_selected_visible(self, visible):
        """Hide or show the selected solids, ports, lumped elements, and boundaries."""
        items = self.tree.selectedItems()
        changed = False
        for item in items:
            changed = self._set_item_visible(item, visible) or changed
        if not changed:
            QMessageBox.warning(
                self,
                "Visibility",
                "Select a solid, port, lumped element, boundary, axes, grid, or mesh.",
            )
            return
        self._sync_checks()
        mesh_only = all(
            (item.data(0, Qt.ItemDataRole.UserRole) or (None,))[0] == "mesh"
            for item in items
        )
        if not mesh_only:
            self._mark_dirty()
        self._refresh_view()

    def _hide(self):
        """Hide the selected model objects."""
        self._set_selected_visible(False)

    def _show(self):
        """Show the selected model objects."""
        self._set_selected_visible(True)

    def _refresh_view(self):
        """Redraw solids, ports, lumped elements, and boundary faces."""
        reset = self._fit_view or not self._camera_ready
        camera = None if reset else list(self.plotter.camera_position)
        current = self.tree.currentItem()
        data = current.data(0, Qt.ItemDataRole.UserRole) if current else None
        self.plotter.clear()
        self._pick_items = {}
        self._draw_solids()
        self._draw_ports()
        self._draw_lumped()
        self._draw_boundaries(data)
        if self._mesh_visible and self._mesh is not None:
            self._draw_mesh()
        if self.project.axes_visible:
            self._draw_axes()
        self.plotter.add_axes(color="#222222")
        if reset:
            self.plotter.reset_camera()
            self._camera_ready = True
            self._fit_view = False
        else:
            self.plotter.camera_position = camera
        if self.project.grid_visible:
            self._draw_grid()

    def _remember_actor(self, actor, kind, index):
        """Map a viewport actor back to its tree item."""
        self._pick_items[actor.GetAddressAsString("")] = (kind, index)

    def _draw_solids(self):
        """Draw visible solids and remember their actors."""
        selected = {index for index, _solid in self._selected_solids()}
        cuts = self._selected_cuts()
        selected.update(solid_index for solid_index, _cut_index in cuts)
        for i, solid in enumerate(self.project.solids):
            if not solid.visible:
                continue
            material = self._material_named(solid.material)
            opacity = 1.0 - material.transparency
            if i in selected:
                opacity = min(1.0, opacity + 0.25)
            try:
                mesh = _view_mesh(solid)
            except ValueError:
                mesh = _display_solid(solid)
            actor = self.plotter.add_mesh(
                mesh,
                color=material.color,
                opacity=opacity,
                style="wireframe" if material.display == "wireframe" else "surface",
                show_edges=True,
                reset_camera=False,
            )
            self._remember_actor(actor, "solid", i)
            if i in selected:
                self._draw_outline(mesh)
        for solid_index, cut_index in cuts:
            solid = self.project.solids[solid_index]
            if not solid.visible:
                continue
            cut = solid.cuts[cut_index]
            try:
                mesh = _view_mesh(cut)
            except ValueError:
                mesh = _display_solid(cut)
            self.plotter.add_mesh(
                mesh,
                color="#ff0000",
                style="wireframe",
                line_width=2,
                pickable=False,
                reset_camera=False,
            )

    def _draw_outline(self, mesh):
        """Draw a red wireframe outline around a selected geometric object."""
        self.plotter.add_mesh(
            mesh,
            color="#ff0000",
            style="wireframe",
            line_width=3,
            pickable=False,
            reset_camera=False,
        )

    def _draw_ports(self):
        """Draw visible ports with feed and excitation arrows."""
        selected = {index for index, _port in self._selected_ports()}
        for i, port in enumerate(self.project.ports):
            if not port.visible:
                continue
            mesh = _display_box(port.start, port.stop)
            actor = self.plotter.add_mesh(
                mesh,
                color="#4c8fe8",
                style="wireframe",
                line_width=4 if i in selected else 2,
                reset_camera=False,
            )
            self._remember_actor(actor, "port", i)
            if i in selected:
                self._draw_outline(mesh)
            if port.show_prop_arrow:
                self._draw_port_arrow(_port_arrow(self.project, port), "#d35400", i)
            if port.show_exc_arrows:
                for arrow in _exc_arrows(self.project, port):
                    self._draw_port_arrow(arrow, "#1a7f4b", i)

    def _draw_lumped(self):
        """Draw visible lumped elements with a direction arrow along ny."""
        selected = {index for index, _element in self._selected_lumped()}
        for i, element in enumerate(self.project.lumped):
            if not element.visible:
                continue
            mesh = _display_box(element.start, element.stop)
            actor = self.plotter.add_mesh(
                mesh,
                color="#9b59b6",
                style="wireframe",
                line_width=4 if i in selected else 2,
                reset_camera=False,
            )
            self._remember_actor(actor, "lumped", i)
            if i in selected:
                self._draw_outline(mesh)
            self._draw_lumped_arrow(_lumped_arrow(element), i)

    def _draw_lumped_arrow(self, arrow, index):
        """Draw one lumped-element arrow and make it select that element."""
        if arrow is None:
            return
        actor = self.plotter.add_mesh(arrow, color="#8e44ad", reset_camera=False)
        self._remember_actor(actor, "lumped", index)

    def _draw_port_arrow(self, arrow, color, index):
        """Draw one port arrow and make it select that port."""
        if arrow is None:
            return
        actor = self.plotter.add_mesh(arrow, color=color, reset_camera=False)
        self._remember_actor(actor, "port", index)

    def _draw_boundaries(self, data):
        """Draw visible boundary faces and remember their actors."""
        low, high = axis_limits(self.project)
        for i, name in enumerate(self.project.sim.boundaries):
            if not self.project.sim.face_visible[i]:
                continue
            selected = data in (("boundary", i), ("boundaries", 0))
            actor = self.plotter.add_mesh(
                _boundary_face(low, high, i),
                color="#111111" if data == ("boundary", i) else _bc_color(name),
                style="wireframe",
                line_width=3 if selected else 1.5,
                lighting=False,
                reset_camera=False,
            )
            self._remember_actor(actor, "boundary", i)

    def _mesh_axis_lines(self):
        """Return mesh lines along the current slice normal."""
        if self._mesh is None:
            return []
        axis = GRID_AXES[self._mesh_plane][0]
        return self._mesh["xyz"[axis]]

    def _store_mesh(self, mesh):
        """Keep a newly generated mesh and refresh the slice view."""
        self._mesh = mesh
        current = self.tree.currentItem()
        data = current.data(0, Qt.ItemDataRole.UserRole) if current else None
        if data and data[0] == "mesh":
            self._on_select(current, None)
        elif self._mesh_visible:
            self._refresh_view()

    def _show_mesh(self):
        """Fill the Mesh property form with the plane choice and a note."""
        self._add_choice("plane", self._mesh_plane, GRID_PLANES, editable=False)
        note = QLabel(
            "This mesh is rectilinear, so every slice of the selected "
            "plane shows the same line pattern."
        )
        note.setWordWrap(True)
        self.prop_form.addRow(note)

    def _apply_mesh(self):
        """Write the mesh slice plane from the property form."""
        plane = self._text("plane")
        if plane not in GRID_PLANES:
            raise ValueError("plane must be xy, xz, or yz")
        self._mesh_plane = plane
        if self._mesh is not None:
            self._mesh_visible = True
            self._sync_checks()

    def _draw_mesh(self):
        """Draw the generated mesh on the selected slice plane."""
        lines = self._mesh_axis_lines()
        if not lines:
            return
        depth = min(lines, key=abs)
        mesh = _fdtd_slice(self._mesh, self._mesh_plane, depth)
        if mesh.n_points == 0:
            return
        self.plotter.add_mesh(
            mesh,
            color="#4a5560",
            line_width=1,
            pickable=False,
            reset_camera=False,
        )

    def _draw_grid(self):
        """Draw the 2D grid so it fills the current view."""
        spacing = self.project.grid_spacing
        plane = self.project.grid_plane
        if spacing <= 0 or plane not in GRID_AXES:
            return
        low, high = self._visible_grid_bounds(plane)
        mesh = _grid_mesh(plane, low, high, spacing)
        if mesh.n_points == 0:
            return
        self.plotter.add_mesh(
            mesh,
            name="grid",
            color="#b0b0b0",
            line_width=1,
            pickable=False,
            reset_camera=False,
            render=False,
        )
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def _visible_grid_bounds(self, plane):
        """Return the grid-plane bounds that cover the current viewport."""
        const, axis_a, axis_b = GRID_AXES[plane]
        width, height = self.plotter.window_size
        if width < 2 or height < 2:
            return self._fallback_grid_bounds(axis_a, axis_b)
        camera = np.array(self.plotter.camera.position, dtype=float)
        reach = max(float(self.plotter.camera.distance) * 24.0, self.project.grid_spacing)
        hits = _plane_hits(
            self.plotter.renderer,
            _viewport_border(width, height),
            const,
            camera,
            reach,
        )
        if len(hits) < 2:
            return self._fallback_grid_bounds(axis_a, axis_b)
        lows = [min(hit[axis] for hit in hits) for axis in (axis_a, axis_b)]
        highs = [max(hit[axis] for hit in hits) for axis in (axis_a, axis_b)]
        pad = [max(highs[i] - lows[i], self.project.grid_spacing) * 0.05 for i in range(2)]
        return [lows[i] - pad[i] for i in range(2)], [highs[i] + pad[i] for i in range(2)]

    def _fallback_grid_bounds(self, axis_a, axis_b):
        """Return a grid extent around the camera focus when the plane is edge-on."""
        focal = np.array(self.plotter.camera.focal_point, dtype=float)
        radius = max(float(self.plotter.camera.distance), self.project.grid_spacing)
        low = [focal[axis_a] - radius, focal[axis_b] - radius]
        high = [focal[axis_a] + radius, focal[axis_b] + radius]
        return low, high

    def _on_camera_move(self, *_args):
        """Refresh the infinite grid after the camera moves."""
        if self._grid_busy or not self.project.grid_visible:
            return
        self._grid_busy = True
        try:
            self.plotter.remove_actor("grid", reset_camera=False, render=False)
            self._draw_grid()
        finally:
            self._grid_busy = False

    def _draw_axes(self):
        """Draw the x/y/z axis lines through the model domain."""
        low, high = axis_limits(self.project)
        colors = ("#c0392b", "#1e8449", "#2471a3")
        for axis, color in enumerate(colors):
            start = [0.0, 0.0, 0.0]
            stop = [0.0, 0.0, 0.0]
            start[axis] = min(float(low[axis]), 0.0)
            stop[axis] = max(float(high[axis]), 0.0)
            self.plotter.add_mesh(
                pv.Line(start, stop),
                color=color,
                line_width=3,
                pickable=False,
                reset_camera=False,
            )

    def _view_press(self, *_args):
        """Record the left-button press position in the 3D view."""
        self._press_pos = self.plotter.iren.get_event_position()

    def _view_release(self, *_args):
        """Select the clicked model object when the pointer barely moved."""
        start = self._press_pos
        self._press_pos = None
        if start is None:
            return
        pos = self.plotter.iren.get_event_position()
        if (pos[0] - start[0]) ** 2 + (pos[1] - start[1]) ** 2 > 25:
            return
        picker = vtkCellPicker()
        picker.SetTolerance(0.025)
        picker.Pick(pos[0], pos[1], 0, self.plotter.renderer)
        actor = picker.GetActor()
        item = None
        if actor is not None:
            item = self._pick_items.get(actor.GetAddressAsString(""))
        additive = self._ctrl_down()
        if item is None:
            if not additive:
                self._deselect()
            return
        self._select_item(*item, additive=additive)

    def _deselect(self):
        """Clear the selected object after a click outside the model."""
        if self.tree.currentItem() is None and not self.tree.selectedItems():
            return
        self._updating = True
        try:
            self.tree.clearSelection()
            self.tree.setCurrentItem(None)
            self._clear_form()
        finally:
            self._updating = False
        self._refresh_view()

    def _fill_plot_list(self):
        """Populate the plot-tab trace list from the latest result."""
        self.traces.blockSignals(True)
        self.traces.clear()
        if self.result:
            for name in self.result["s_db"]:
                item = QListWidgetItem(name)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked)
                self.traces.addItem(item)
        self.traces.blockSignals(False)

    def _checked_traces(self):
        """Return the names of traces selected on the Plots tab."""
        names = []
        for i in range(self.traces.count()):
            item = self.traces.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                names.append(item.text())
        return names

    def _redraw_plot(self):
        """Draw the checked S-parameter traces in the selected format."""
        self.figure.clear()
        axis = self.figure.add_subplot(111)
        plot_format = self.plot_format.currentText()
        if plot_format == "Smith chart":
            self._draw_smith(axis)
        else:
            self._draw_cartesian(axis, plot_format)
        self.canvas.draw()

    def _draw_cartesian(self, axis, plot_format):
        """Draw magnitude or phase versus frequency."""
        if self.result:
            freq = self.result["freq"] / 1e9
            for name in self._checked_traces():
                if plot_format == "Phase" and "s" in self.result:
                    values = np.unwrap(np.angle(self.result["s"][name])) * 180 / np.pi
                else:
                    values = self.result["s_db"][name]
                axis.plot(freq, values, label=name)
            if axis.lines:
                axis.legend()
        axis.set_xlabel("Frequency (GHz)")
        axis.set_ylabel("Phase (deg)" if plot_format == "Phase" else "Magnitude (dB)")
        axis.grid(True)

    def _draw_smith(self, axis):
        """Draw the checked traces on a Smith chart."""
        _smith_grid(axis)
        limit = 1.05
        if self.result and "s" in self.result:
            for name in self._checked_traces():
                values = self.result["s"][name]
                axis.plot(np.real(values), np.imag(values), label=name)
                limit = max(limit, float(np.max(np.abs(values))) + 0.05)
            if axis.lines:
                axis.legend()
        axis.set_xlim(-limit, limit)
        axis.set_ylim(-limit, limit)

    def _on_tab(self, index):
        """Redraw the 3D view when returning to the model tab."""
        if index == 0:
            self.plotter.render()

    def _confirm_discard(self):
        """Ask to save unsaved changes. Return False if the user cancels."""
        if not self.dirty:
            return True
        answer = QMessageBox.question(
            self,
            "Unsaved changes",
            "Save changes before continuing?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Cancel:
            return False
        if answer == QMessageBox.StandardButton.Save:
            return self._save()
        return True

    def _replace_project(self, project, path):
        """Show a newly created or loaded project."""
        self.project = project
        self.path = path
        self.dirty = False
        self.result = None
        self._mesh = None
        self._mesh_visible = False
        self._mesh_plane = "xy"
        self._reset_history()
        self._fit_view = True
        self._fill_tree()
        self._fill_plot_list()
        self._redraw_plot()
        if self.project.solids:
            self._select_item("solid", 0)
        else:
            self._refresh_view()
        self._update_title()

    def _new(self):
        """Start a new blank project."""
        if not self._confirm_discard():
            return
        self._replace_project(blank_project(), None)
        self.log.appendPlainText("New project.")

    def _open(self):
        """Load a project from a JSON file."""
        if not self._confirm_discard():
            return
        path, _filter = QFileDialog.getOpenFileName(
            self, "Open project", "", JSON_FILTER
        )
        if not path:
            return
        try:
            project = load_project(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.critical(self, "Open failed", str(exc))
            return
        self._replace_project(project, path)
        self.log.appendPlainText(f"Opened {path}.")

    def _save(self):
        """Save the project to the current path, or ask for a path."""
        self._apply_fields()
        if not self.path:
            return self._save_as()
        return self._write_project(self.path)

    def _save_as(self):
        """Save the project to a chosen JSON file."""
        self._apply_fields()
        path, _filter = QFileDialog.getSaveFileName(
            self, "Save project", self.path or "project.json", JSON_FILTER
        )
        if not path:
            return False
        if not path.lower().endswith(".json"):
            path += ".json"
        return self._write_project(path)

    def _write_project(self, path):
        """Write the current project and clear the dirty flag."""
        try:
            save_project(self.project, path)
        except OSError as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return False
        self.path = path
        self.dirty = False
        self._update_title()
        self.log.appendPlainText(f"Saved {path}.")
        return True

    def _save_results(self):
        """Save the latest S-parameters as a Touchstone file."""
        if not self.result or "s" not in self.result:
            QMessageBox.warning(
                self, "Save Results", "Run a simulation before saving results."
            )
            return
        count = len(self.project.ports)
        suffix = f".s{count}p"
        path, _filter = QFileDialog.getSaveFileName(
            self,
            "Save Touchstone results",
            f"results{suffix}",
            f"Touchstone (*{suffix})",
        )
        if not path:
            return
        if not path.lower().endswith(suffix):
            path += suffix
        try:
            save_touchstone(
                path, self.result, self.project.ports, self.project.sim.ref_impedance
            )
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.critical(self, "Save Results failed", str(exc))
            return
        self.log.appendPlainText(f"Saved Touchstone results to {path}.")

    def _validate(self):
        """Run openEMS preprocessing and report mesh, ports, and warnings."""
        if self.worker is not None and self.worker.isRunning():
            return
        self._apply_fields()
        sim_path = os.path.join(tempfile.gettempdir(), "emsgui_validate")
        self.validate_action.setEnabled(False)
        try:
            report, mesh = validate(self.project, sim_path)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self.log.appendPlainText(f"Validation failed: {exc}")
            QMessageBox.critical(self, "Validation failed", str(exc))
            return
        finally:
            self.validate_action.setEnabled(True)
        self._store_mesh(mesh)
        self.log.appendPlainText(report)
        self.log.appendPlainText("Generated mesh is available under Mesh.")
        QMessageBox.information(self, "Validation", report)

    def _run(self):
        """Start the FDTD job on a worker thread."""
        if self.worker is not None and self.worker.isRunning():
            return
        self._apply_fields()
        sim_path = os.path.join(tempfile.gettempdir(), "emsgui_msl")
        self.run_action.setEnabled(False)
        self.log.appendPlainText("Starting simulation...")
        self.worker = SimWorker(self.project, sim_path)
        self.worker.logged.connect(self.log.appendPlainText)
        self.worker.succeeded.connect(self._on_success)
        self.worker.failed.connect(self._on_fail)
        self.worker.start()

    def _on_success(self, result):
        """Store S-parameters, open the plot tab, and re-enable Run."""
        self.run_action.setEnabled(True)
        self.log.appendPlainText("Simulation finished.")
        self.result = result
        self._store_mesh(result.get("mesh"))
        self.log.appendPlainText("Generated mesh is available under Mesh.")
        try:
            self.log.appendPlainText(network_checks(self.project, result))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self.log.appendPlainText(f"Network checks failed: {exc}")
        self._fill_plot_list()
        self._redraw_plot()
        self.tabs.setCurrentIndex(1)

    def _on_fail(self, message):
        """Show a simulation error and re-enable Run."""
        self.run_action.setEnabled(True)
        self.log.appendPlainText(f"Simulation failed: {message}")
        QMessageBox.critical(self, "Simulation failed", message)

    def showEvent(self, event):  # pylint: disable=invalid-name
        """Rebuild the grid after the viewport receives its real size."""
        super().showEvent(event)
        QTimer.singleShot(0, self._on_camera_move)

    def closeEvent(self, event):  # pylint: disable=invalid-name
        """Prompt for unsaved changes, then close the VTK viewport."""
        if not self._confirm_discard():
            event.ignore()
            return
        self.plotter.close()
        super().closeEvent(event)


def run():
    """Create the Qt application and show the main window."""
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    app.exec()
