"""Map the GUI project onto CSXCAD/openEMS and post-process ports."""

import os
import subprocess

import numpy as np

from model import solid_bounds

# CSXCAD only searches for its DLLs when CSXCAD_INSTALL_PATH is set.
if os.name == "nt" and not (
    os.environ.get("CSXCAD_INSTALL_PATH") or os.environ.get("OPENEMS_INSTALL_PATH")
):
    if os.path.isdir(r"C:\openEMS"):
        os.environ["CSXCAD_INSTALL_PATH"] = r"C:\openEMS"

from CSXCAD import ContinuousStructure  # pylint: disable=wrong-import-position
from openEMS import openEMS  # pylint: disable=wrong-import-position


def _port_bounds(port):
    """Return axis-aligned min and max corners covering a port box."""
    start = np.array(port.start, dtype=float)
    stop = np.array(port.stop, dtype=float)
    return np.minimum(start, stop), np.maximum(start, stop)


def axis_limits(project):
    """Return min/max coordinates covering all solids and ports, then padded."""
    lows = []
    highs = []
    for solid in project.solids:
        low, high = solid_bounds(solid)
        lows.append(low)
        highs.append(high)
    for port in project.ports:
        low, high = _port_bounds(port)
        lows.append(low)
        highs.append(high)
    if lows:
        low = np.min(np.array(lows, dtype=float), axis=0)
        high = np.max(np.array(highs, dtype=float), axis=0)
    else:
        low = np.array([-1.0, -1.0, -1.0])
        high = np.array([1.0, 1.0, 1.0])
    pads = project.sim.pads
    low = low - [pads[0], pads[2], pads[4]]
    high = high + [pads[1], pads[3], pads[5]]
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


def _axis_aligned_cylinder(solid):
    """Return the axis index of an axis-aligned cylinder, or None."""
    delta = [abs(solid.stop[i] - solid.start[i]) for i in range(3)]
    moving = [i for i, value in enumerate(delta) if value > 0]
    if len(moving) == 1:
        return moving[0]
    return None


def _solid_mesh_values(solid, ny):
    """Return mesh coordinates implied by one solid on axis ny."""
    low, high = solid_bounds(solid)
    values = {low[ny], high[ny]}
    if solid.kind == "sphere":
        values.update(
            (
                solid.center[ny] - solid.radius,
                solid.center[ny],
                solid.center[ny] + solid.radius,
            )
        )
    elif solid.kind == "cylinder":
        values.add(solid.start[ny])
        values.add(solid.stop[ny])
        axis = _axis_aligned_cylinder(solid)
        if axis is not None and ny != axis:
            center = 0.5 * (solid.start[ny] + solid.stop[ny])
            values.update((center - solid.radius, center + solid.radius))
    else:
        values.add(solid.start[ny])
        values.add(solid.stop[ny])
    return values


def _build_mesh(fdtd, csx, project, props):
    """Place solid edges, metal edges, substrate samples, and a padded domain."""
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(project.sim.unit)
    low, high = axis_limits(project)
    for ny, axis in enumerate("xyz"):
        values = {low[ny], high[ny]}
        for solid in project.solids:
            values.update(_solid_mesh_values(solid, ny))
        for port in project.ports:
            values.add(port.start[ny])
            values.add(port.stop[ny])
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
        if material.kind == "dielectric" and material.name != "Air":
            substrate_top = max(substrate_top, solid_bounds(solid)[1][2])
    if substrate_top > 0:
        mesh.AddLine("z", np.linspace(0.0, substrate_top, 5))
        mesh.AddLine("z", np.arange(substrate_top, high[2], project.sim.mesh_res))
        mesh.AddLine("z", high[2])
    mesh.SmoothMeshLines("all", project.sim.mesh_res)
    _drop_small_cells(mesh, project.sim.mesh_res / 8)


def _add_solid(prop, solid):
    """Add one GUI solid to a CSXCAD property."""
    if solid.kind == "cylinder":
        prop.AddCylinder(solid.start, solid.stop, solid.radius, priority=solid.priority)
    elif solid.kind == "sphere":
        prop.AddSphere(solid.center, solid.radius, priority=solid.priority)
    else:
        prop.AddBox(solid.start, solid.stop, priority=solid.priority)


def build_simulation(project):
    """Create the FDTD operator, CSX structure, and MSL ports."""
    csx = ContinuousStructure()
    props = _material_map(csx, project)
    for solid in project.solids:
        _add_solid(props[solid.material], solid)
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


def _s_name(recv, drive):
    """Return an S-parameter label such as S21 or S10,2."""
    if recv < 10 and drive < 10:
        return f"S{recv}{drive}"
    return f"S{recv},{drive}"


def _drive_port(project, driven):
    """Excite one port and return the previous excitation values."""
    saved = [port.excite for port in project.ports]
    for i, port in enumerate(project.ports):
        port.excite = (port.excite or -1.0) if i == driven else 0.0
    return saved


def _restore_excite(project, saved):
    """Put port excitation values back after an S-parameter sweep."""
    for port, excite in zip(project.ports, saved):
        port.excite = excite


def postprocess(project, ports, driven, sim_path, freq):
    """Read port probes and return dB and complex S-parameter traces."""
    for port in ports:
        port.CalcPort(sim_path, freq, ref_impedance=project.sim.ref_impedance)
    incident = ports[driven].uf_inc
    traces = {}
    complex_traces = {}
    drive_nr = ports[driven].number
    for port in ports:
        sij = port.uf_ref / incident
        name = _s_name(port.number, drive_nr)
        complex_traces[name] = sij
        traces[name] = 20 * np.log10(np.maximum(np.abs(sij), 1e-12))
    return traces, complex_traces


def _openems_exe():
    """Return the openEMS executable used for setup-only checks."""
    root = (
        os.environ.get("CSXCAD_INSTALL_PATH")
        or os.environ.get("OPENEMS_INSTALL_PATH")
        or r"C:\openEMS"
    )
    exe = os.path.join(root, "openEMS.exe" if os.name == "nt" else "openEMS")
    if not os.path.isfile(exe):
        raise FileNotFoundError(f"openEMS executable not found: {exe}")
    return exe


def _setup_lines(text):
    """Keep the openEMS setup summary and any warning or error lines."""
    keys = (
        "FDTD simulation size:",
        "FDTD timestep is:",
        "Excitation signal length",
        "Max. number of timesteps:",
        "Smallest timestep",
    )
    kept = []
    for line in text.splitlines():
        stripped = line.strip()
        if any(key in stripped for key in keys) or "Warning" in stripped or "Error" in stripped:
            kept.append(stripped)
    return kept


def validate(project, sim_path):
    """Build the mesh, run openEMS preprocessing, and return a setup report."""
    sim_path = os.path.abspath(sim_path)
    os.makedirs(sim_path, exist_ok=True)
    fdtd, _ports = build_simulation(project)
    xml = os.path.join(sim_path, "validate.xml")
    fdtd.Write2XML(xml)
    proc = subprocess.run(
        [_openems_exe(), xml, "--no-simulation"],
        cwd=sim_path,
        capture_output=True,
        text=True,
        check=False,
    )
    text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    lines = _setup_lines(text)
    if not any(line.startswith("FDTD simulation size:") for line in lines):
        detail = text.strip() or f"openEMS exited with code {proc.returncode}"
        raise RuntimeError(detail)
    ports = len(project.ports)
    lines.append(
        f"S-parameter sweep: {ports} port excitation(s), "
        f"up to {project.sim.nr_ts} timesteps each"
    )
    warnings = [line for line in lines if "Warning" in line or "Error" in line]
    if not warnings:
        lines.append("openEMS setup warnings: none")
    return "\n".join(lines)


def _touchstone_pairs(numbers):
    """Return Touchstone (receive, drive) port pairs in file order."""
    if len(numbers) == 2:
        first, second = numbers
        return [(first, first), (second, first), (first, second), (second, second)]
    return [(recv, drive) for recv in numbers for drive in numbers]


def save_touchstone(path, result, ports, ref_impedance):
    """Write complex S-parameters to a Touchstone file."""
    if "s" not in result:
        raise ValueError("simulation result has no complex S-parameters")
    numbers = sorted(port.number for port in ports)
    pairs = _touchstone_pairs(numbers)
    lines = [
        "! EMSGUI Touchstone export",
        f"# Hz S RI R {ref_impedance}",
    ]
    for i, freq in enumerate(result["freq"]):
        values = [f"{float(freq):.12g}"]
        for recv, drive in pairs:
            sij = result["s"][_s_name(recv, drive)][i]
            values.append(f"{float(np.real(sij)):.12g}")
            values.append(f"{float(np.imag(sij)):.12g}")
        lines.append(" ".join(values))
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def simulate(project, sim_path, log=None):
    """Sweep each port, then return frequency and every Sij trace in dB."""
    sim_path = os.path.abspath(sim_path)
    cwd = os.getcwd()
    freq = np.linspace(
        max(1e8, project.sim.f0 - project.sim.fc), project.sim.f0 + project.sim.fc, 201
    )
    traces = {}
    complex_traces = {}
    try:
        for driven, port in enumerate(project.ports):
            saved = _drive_port(project, driven)
            try:
                if log:
                    log(f"Building CSXCAD model for {port.name}...")
                fdtd, ports = build_simulation(project)
                run_path = os.path.join(sim_path, f"port_{port.number}")
                if log:
                    log(f"Running openEMS in {run_path}")
                fdtd.Run(run_path, cleanup=True)
                if log:
                    log(f"Post-processing {port.name}...")
                db_traces, s_traces = postprocess(
                    project, ports, driven, run_path, freq
                )
                traces.update(db_traces)
                complex_traces.update(s_traces)
            finally:
                _restore_excite(project, saved)
                os.chdir(cwd)
        return {"freq": freq, "s_db": traces, "s": complex_traces}
    finally:
        os.chdir(cwd)
