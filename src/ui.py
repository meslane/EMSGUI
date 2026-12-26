"""Desktop shell: model tree, 3D view, properties, and S-parameter results."""

# PySide6 exposes Qt classes from extension modules that pylint cannot inspect.
# pylint: disable=no-name-in-module

import os
import tempfile

import numpy as np
import pyvista as pv
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from model import default_microstrip
from openems_bridge import simulate

SOLID_COLORS = {
    "Ground": "#c4a35a",
    "Substrate": "#6aa84f",
    "Trace": "#d9822b",
}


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
        self.setWindowTitle("EMSGUI")
        self.resize(1280, 800)
        self.project = default_microstrip()
        self.worker = None
        self.fields = {}
        self._build_ui()
        self._fill_tree()
        self._refresh_view()
        self.tree.setCurrentItem(self.tree.topLevelItem(0).child(1).child(2))

    def _build_ui(self):
        """Create the toolbar, tree, viewport, properties, log, and plot."""
        run_btn = QPushButton("Run simulation")
        run_btn.clicked.connect(self._run)
        self.run_btn = run_btn

        self.tree = QTreeWidget()
        self.tree.setHeaderLabel("Project")
        self.tree.currentItemChanged.connect(self._on_select)

        self.plotter = QtInteractor(self)
        self.plotter.set_background("#1e2430")

        self.prop_box = QWidget()
        self.prop_form = QFormLayout(self.prop_box)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.figure = Figure(figsize=(5, 3), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)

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

        bottom = QSplitter(Qt.Orientation.Horizontal)
        bottom.addWidget(self.log)
        bottom.addWidget(self.canvas)
        bottom.setSizes([500, 700])

        root = QSplitter(Qt.Orientation.Vertical)
        root.addWidget(center)
        root.addWidget(bottom)
        root.setSizes([560, 220])

        wrap = QWidget()
        layout = QVBoxLayout(wrap)
        toolbar = QHBoxLayout()
        toolbar.addWidget(run_btn)
        toolbar.addStretch()
        layout.addLayout(toolbar)
        layout.addWidget(root)
        self.setCentralWidget(wrap)
        self.setStyleSheet(
            "QMainWindow, QWidget { background: #2b313c; color: #e8edf4; }"
            "QTreeWidget, QPlainTextEdit, QLineEdit { background: #1e2430; color: #e8edf4; }"
            "QPushButton { background: #3d6f8f; padding: 6px 12px; }"
        )

    def _fill_tree(self):
        """Rebuild the project tree from the current model."""
        self.tree.clear()
        root = QTreeWidgetItem(["Microstrip"])
        mats = QTreeWidgetItem(["Materials"])
        for i, material in enumerate(self.project.materials):
            item = QTreeWidgetItem([material.name])
            item.setData(0, Qt.ItemDataRole.UserRole, ("material", i))
            mats.addChild(item)
        solids = QTreeWidgetItem(["Solids"])
        for i, solid in enumerate(self.project.solids):
            item = QTreeWidgetItem([solid.name])
            item.setData(0, Qt.ItemDataRole.UserRole, ("solid", i))
            solids.addChild(item)
        ports = QTreeWidgetItem(["Ports"])
        for i, port in enumerate(self.project.ports):
            item = QTreeWidgetItem([port.name])
            item.setData(0, Qt.ItemDataRole.UserRole, ("port", i))
            ports.addChild(item)
        sim = QTreeWidgetItem(["Simulation"])
        sim.setData(0, Qt.ItemDataRole.UserRole, ("sim", 0))
        results = QTreeWidgetItem(["Results"])
        results.setData(0, Qt.ItemDataRole.UserRole, ("results", 0))
        root.addChildren([mats, solids, ports, sim, results])
        self.tree.addTopLevelItem(root)
        self.tree.expandAll()

    def _clear_form(self):
        """Remove all property editor rows."""
        while self.prop_form.rowCount():
            self.prop_form.removeRow(0)
        self.fields = {}

    def _add_field(self, label, value):
        """Add one editable property field."""
        edit = QLineEdit(str(value))
        edit.editingFinished.connect(self._apply_fields)
        self.prop_form.addRow(label, edit)
        self.fields[label] = edit

    def _on_select(self, current, _previous):
        """Show properties for the selected tree item and refresh the view."""
        self._clear_form()
        if current is None:
            return
        data = current.data(0, Qt.ItemDataRole.UserRole)
        if not data:
            self._refresh_view()
            return
        kind, index = data
        if kind == "material":
            material = self.project.materials[index]
            self._add_field("name", material.name)
            self._add_field("kind", material.kind)
            self._add_field("epsilon", material.epsilon)
        elif kind == "solid":
            solid = self.project.solids[index]
            self._add_field("name", solid.name)
            self._add_field("material", solid.material)
            self._add_box_fields(solid.start, solid.stop)
            self._add_field("priority", solid.priority)
        elif kind == "port":
            port = self.project.ports[index]
            self._add_field("name", port.name)
            self._add_field("number", port.number)
            self._add_field("metal", port.metal)
            self._add_box_fields(port.start, port.stop)
            self._add_field("prop_dir", port.prop_dir)
            self._add_field("exc_dir", port.exc_dir)
            self._add_field("excite", port.excite)
            self._add_field("feed_shift", port.feed_shift)
            self._add_field("meas_shift", port.meas_shift)
            self._add_field("feed_r", port.feed_r)
        elif kind == "sim":
            sim = self.project.sim
            self._add_field("f0", sim.f0)
            self._add_field("fc", sim.fc)
            self._add_field("mesh_res", sim.mesh_res)
            self._add_field("nr_ts", sim.nr_ts)
            self._add_field("end_criteria", sim.end_criteria)
            self._add_field("pad", sim.pad)
            self._add_field("ref_impedance", sim.ref_impedance)
            self._add_field("boundaries", ",".join(sim.boundaries))
        self._refresh_view()

    def _add_box_fields(self, start, stop):
        """Add start/stop coordinate fields."""
        for axis, value in zip("xyz", start):
            self._add_field(f"start_{axis}", value)
        for axis, value in zip("xyz", stop):
            self._add_field(f"stop_{axis}", value)

    def _text(self, label):
        """Return the current text of a property field."""
        return self.fields[label].text().strip()

    def _apply_fields(self):
        """Write property editor values back into the project."""
        current = self.tree.currentItem()
        if current is None:
            return
        data = current.data(0, Qt.ItemDataRole.UserRole)
        if not data or not self.fields:
            return
        kind, index = data
        try:
            if kind == "material":
                material = self.project.materials[index]
                material.name = self._text("name")
                material.kind = self._text("kind")
                material.epsilon = float(self._text("epsilon"))
            elif kind == "solid":
                solid = self.project.solids[index]
                solid.name = self._text("name")
                solid.material = self._text("material")
                solid.start = [float(self._text(f"start_{a}")) for a in "xyz"]
                solid.stop = [float(self._text(f"stop_{a}")) for a in "xyz"]
                solid.priority = int(self._text("priority"))
                current.setText(0, solid.name)
            elif kind == "port":
                port = self.project.ports[index]
                port.name = self._text("name")
                port.number = int(self._text("number"))
                port.metal = self._text("metal")
                port.start = [float(self._text(f"start_{a}")) for a in "xyz"]
                port.stop = [float(self._text(f"stop_{a}")) for a in "xyz"]
                port.prop_dir = self._text("prop_dir")
                port.exc_dir = self._text("exc_dir")
                port.excite = float(self._text("excite"))
                port.feed_shift = float(self._text("feed_shift"))
                port.meas_shift = float(self._text("meas_shift"))
                port.feed_r = float(self._text("feed_r"))
                current.setText(0, port.name)
            elif kind == "sim":
                sim = self.project.sim
                sim.f0 = float(self._text("f0"))
                sim.fc = float(self._text("fc"))
                sim.mesh_res = float(self._text("mesh_res"))
                sim.nr_ts = int(float(self._text("nr_ts")))
                sim.end_criteria = float(self._text("end_criteria"))
                sim.pad = float(self._text("pad"))
                sim.ref_impedance = float(self._text("ref_impedance"))
                sim.boundaries = [p.strip() for p in self._text("boundaries").split(",")]
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid value", str(exc))
            return
        self._refresh_view()

    def _refresh_view(self):
        """Redraw solids and ports in the 3D viewport."""
        current = self.tree.currentItem()
        data = current.data(0, Qt.ItemDataRole.UserRole) if current else None
        self.plotter.clear()
        for i, solid in enumerate(self.project.solids):
            opacity = 0.95 if data == ("solid", i) else 0.55
            color = SOLID_COLORS.get(solid.name, "#8ab4d4")
            self.plotter.add_mesh(
                _display_box(solid.start, solid.stop),
                color=color,
                opacity=opacity,
                show_edges=True,
            )
        for i, port in enumerate(self.project.ports):
            color = "#e85d4c" if port.excite else "#4c8fe8"
            width = 4 if data == ("port", i) else 2
            self.plotter.add_mesh(
                _display_box(port.start, port.stop),
                color=color,
                style="wireframe",
                line_width=width,
            )
        self.plotter.add_axes()
        self.plotter.reset_camera()

    def _run(self):
        """Start the FDTD job on a worker thread."""
        if self.worker is not None and self.worker.isRunning():
            return
        self._apply_fields()
        sim_path = os.path.join(tempfile.gettempdir(), "emsgui_msl")
        self.run_btn.setEnabled(False)
        self.log.appendPlainText("Starting simulation...")
        self.worker = SimWorker(self.project, sim_path)
        self.worker.logged.connect(self.log.appendPlainText)
        self.worker.succeeded.connect(self._on_success)
        self.worker.failed.connect(self._on_fail)
        self.worker.start()

    def _on_success(self, result):
        """Plot S-parameters and re-enable Run."""
        self.run_btn.setEnabled(True)
        self.log.appendPlainText("Simulation finished.")
        self.figure.clear()
        axis = self.figure.add_subplot(111)
        freq = result["freq"] / 1e9
        axis.plot(freq, result["s11_db"], label="S11")
        if "s21_db" in result:
            axis.plot(freq, result["s21_db"], label="S21")
        axis.set_xlabel("Frequency (GHz)")
        axis.set_ylabel("Magnitude (dB)")
        axis.grid(True)
        axis.legend()
        self.canvas.draw()

    def _on_fail(self, message):
        """Show a simulation error and re-enable Run."""
        self.run_btn.setEnabled(True)
        self.log.appendPlainText(f"Simulation failed: {message}")
        QMessageBox.critical(self, "Simulation failed", message)

    def closeEvent(self, event):  # pylint: disable=invalid-name
        """Close the VTK viewport with the window."""
        self.plotter.close()
        super().closeEvent(event)


def run():
    """Create the Qt application and show the main window."""
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    app.exec()
