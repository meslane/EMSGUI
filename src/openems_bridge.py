"""Map the GUI project onto CSXCAD/openEMS and post-process ports."""

import os

import numpy as np

# CSXCAD only searches for its DLLs when CSXCAD_INSTALL_PATH is set.
if os.name == "nt" and not (
    os.environ.get("CSXCAD_INSTALL_PATH") or os.environ.get("OPENEMS_INSTALL_PATH")
):
    if os.path.isdir(r"C:\openEMS"):
        os.environ["CSXCAD_INSTALL_PATH"] = r"C:\openEMS"

from CSXCAD import ContinuousStructure  # pylint: disable=wrong-import-position
from openEMS import openEMS  # pylint: disable=wrong-import-position


def _boxes(project):
    """Yield every solid and port box in the project."""
    yield from project.solids
    yield from project.ports


def _axis_limits(project):
    """Return min/max coordinates covering all boxes, then padded."""
    coords = np.array([box.start + box.stop for box in _boxes(project)], dtype=float)
    low = coords.reshape(-1, 3).min(axis=0)
    high = coords.reshape(-1, 3).max(axis=0)
    pad = max(project.sim.pad, 10 * project.sim.mesh_res)
    low = low - pad
    high = high + pad
    low[2] = min(0.0, low[2] + pad)
    return low, high


def _material_map(csx, project):
    """Create CSXCAD properties for each GUI material."""
    props = {}
    for material in project.materials:
        if material.kind == "metal":
            props[material.name] = csx.AddMetal(material.name)
        else:
            props[material.name] = csx.AddMaterial(
                material.name, epsilon=material.epsilon
            )
    return props


def _drop_small_cells(mesh, min_dl):
    """Remove mesh lines that would create cells smaller than min_dl."""
    for axis in "xyz":
        lines = np.array(mesh.GetLines(axis), dtype=float)
        kept = [lines[0]]
        for value in lines[1:-1]:
            if value - kept[-1] >= min_dl:
                kept.append(value)
        if lines[-1] - kept[-1] < min_dl and len(kept) > 1:
            kept[-1] = lines[-1]
        else:
            kept.append(lines[-1])
        mesh.SetLines(axis, kept)


def _build_mesh(fdtd, csx, project, props):
    """Place box edges, metal edges, substrate samples, and a padded domain."""
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(project.sim.unit)
    low, high = _axis_limits(project)
    for ny, axis in enumerate("xyz"):
        values = {low[ny], high[ny]}
        for box in _boxes(project):
            values.add(box.start[ny])
            values.add(box.stop[ny])
        mesh.AddLine(axis, sorted(values))
    for material in project.materials:
        if material.kind == "metal":
            fdtd.AddEdges2Grid(
                dirs="xy",
                properties=props[material.name],
                metal_edge_res=project.sim.mesh_res,
            )
    substrate_top = 0.0
    for solid in project.solids:
        material = next(m for m in project.materials if m.name == solid.material)
        if material.kind == "dielectric":
            substrate_top = max(substrate_top, solid.start[2], solid.stop[2])
    if substrate_top > 0:
        mesh.AddLine("z", np.linspace(0.0, substrate_top, 5))
        mesh.AddLine("z", np.arange(substrate_top, high[2], project.sim.mesh_res))
        mesh.AddLine("z", high[2])
    mesh.SmoothMeshLines("all", project.sim.mesh_res)
    _drop_small_cells(mesh, project.sim.mesh_res / 8)


def build_simulation(project):
    """Create the FDTD operator, CSX structure, and MSL ports."""
    csx = ContinuousStructure()
    props = _material_map(csx, project)
    for solid in project.solids:
        props[solid.material].AddBox(solid.start, solid.stop, priority=solid.priority)
    fdtd = openEMS(NrTS=project.sim.nr_ts, EndCriteria=project.sim.end_criteria)
    fdtd.SetCSX(csx)
    fdtd.SetGaussExcite(project.sim.f0, project.sim.fc)
    fdtd.SetBoundaryCond(project.sim.boundaries)
    _build_mesh(fdtd, csx, project, props)
    ports = []
    for port in project.ports:
        ports.append(
            fdtd.AddMSLPort(
                port.number,
                props[port.metal],
                port.start,
                port.stop,
                port.prop_dir,
                port.exc_dir,
                excite=port.excite,
                FeedShift=port.feed_shift,
                MeasPlaneShift=port.meas_shift,
                Feed_R=port.feed_r,
                priority=port.priority,
            )
        )
    return fdtd, ports


def postprocess(project, ports, sim_path):
    """Read port probes and return frequency plus S11/S21 in dB."""
    freq = np.linspace(
        max(1e8, project.sim.f0 - project.sim.fc), project.sim.f0 + project.sim.fc, 201
    )
    for port in ports:
        port.CalcPort(sim_path, freq, ref_impedance=project.sim.ref_impedance)
    s11 = ports[0].uf_ref / ports[0].uf_inc
    result = {
        "freq": freq,
        "s11_db": 20 * np.log10(np.maximum(np.abs(s11), 1e-12)),
    }
    if len(ports) > 1:
        s21 = ports[1].uf_ref / ports[0].uf_inc
        result["s21_db"] = 20 * np.log10(np.maximum(np.abs(s21), 1e-12))
    return result


def simulate(project, sim_path, log=None):
    """Build, run, and post-process one project. Restores the working directory."""
    sim_path = os.path.abspath(sim_path)
    cwd = os.getcwd()
    try:
        if log:
            log("Building CSXCAD model and mesh...")
        fdtd, ports = build_simulation(project)
        if log:
            log(f"Running openEMS in {sim_path}")
        fdtd.Run(sim_path, cleanup=True)
        if log:
            log("Post-processing ports...")
        return postprocess(project, ports, sim_path)
    finally:
        os.chdir(cwd)
