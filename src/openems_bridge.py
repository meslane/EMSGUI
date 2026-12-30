"""Map the GUI project onto CSXCAD/openEMS and post-process ports."""

import os
import subprocess

import numpy as np
import pyvista as pv

# CSXCAD only searches for its DLLs when CSXCAD_INSTALL_PATH is set.
if os.name == "nt" and not (
    os.environ.get("CSXCAD_INSTALL_PATH") or os.environ.get("OPENEMS_INSTALL_PATH")
):
    if os.path.isdir(r"C:\openEMS"):
        os.environ["CSXCAD_INSTALL_PATH"] = r"C:\openEMS"

from CSXCAD import ContinuousStructure  # pylint: disable=wrong-import-position
from openEMS import openEMS  # pylint: disable=wrong-import-position
from model import (
    arc_axes,
    arc_coords,
    arc_outline,
    check_lumped,
    each_solid,
    end_criteria_linear,
    ny_name,
    point_in_arc,
    solid_bounds,
)

SHEET = 0.05


def _port_bounds(port):
    """Return axis-aligned min and max corners covering a port box."""
    start = np.array(port.start, dtype=float)
    stop = np.array(port.stop, dtype=float)
    return np.minimum(start, stop), np.maximum(start, stop)


def _ready_mesh(mesh):
    """Return a cleaned triangulated mesh with outward normals."""
    if not isinstance(mesh, pv.PolyData):
        mesh = mesh.extract_surface()
    mesh = mesh.triangulate().clean()
    return mesh.compute_normals(auto_orient_normals=True)


def _inflate_sheet(low, high):
    """Give a zero-thickness span a small volume for boolean cuts."""
    for axis in range(3):
        if high[axis] - low[axis] < 1e-9:
            mid = 0.5 * (low[axis] + high[axis])
            low[axis] = mid - 0.5 * SHEET
            high[axis] = mid + 0.5 * SHEET
    return low, high


def _volume_box(solid):
    """Return a closed box mesh, inflating sheets so they have volume."""
    low, high = solid_bounds(solid)
    low, high = _inflate_sheet(list(low), list(high))
    return pv.Cube(bounds=(low[0], high[0], low[1], high[1], low[2], high[2]))


def solid_cylinder_mesh(solid, resolution=100):
    """Return a cylinder mesh, or a sphere when the height is zero."""
    start = np.array(solid.start, dtype=float)
    stop = np.array(solid.stop, dtype=float)
    direction = stop - start
    height = float(np.linalg.norm(direction))
    if height == 0:
        return pv.Sphere(radius=max(solid.radius, SHEET), center=start)
    return pv.Cylinder(
        center=0.5 * (start + stop),
        direction=direction,
        radius=solid.radius,
        height=height,
        resolution=resolution,
    )


def solid_arc_mesh(solid, height):
    """Return an extruded arc mesh of the given height."""
    points = np.array(arc_outline(solid), dtype=float)
    count = len(points)
    faces = np.concatenate(([count], np.arange(count)))
    mesh = pv.PolyData(points, faces=faces)
    axis = "xyz".index(solid.axis if solid.axis in "xyz" else "z")
    vector = np.zeros(3)
    vector[axis] = height
    return mesh.extrude(vector, capping=True)


def _volume_cylinder(solid):
    """Return a closed cylinder mesh for boolean cuts."""
    return solid_cylinder_mesh(solid, resolution=48)


def _volume_arc(solid):
    """Return a closed arc mesh, inflating sheets so they have volume."""
    height = solid.thickness if abs(solid.thickness) >= 1e-9 else SHEET
    return solid_arc_mesh(solid, height)


def volume_mesh(solid):
    """Return a closed triangle mesh for one primitive solid."""
    if solid.kind == "sphere":
        mesh = pv.Sphere(radius=max(solid.radius, SHEET), center=solid.center)
    elif solid.kind == "arc":
        mesh = _volume_arc(solid)
    elif solid.kind == "cylinder":
        mesh = _volume_cylinder(solid)
    else:
        mesh = _volume_box(solid)
    return _ready_mesh(mesh)


def remaining_mesh(solid):
    """Return the blank mesh after subtracting every stored cut."""
    mesh = volume_mesh(solid)
    for cut in solid.cuts:
        try:
            mesh = _ready_mesh(mesh.boolean_difference(remaining_mesh(cut)))
        except Exception as exc:  # pylint: disable=broad-exception-caught
            raise ValueError(f"could not subtract {cut.name}") from exc
        if mesh.n_points == 0 or mesh.n_cells == 0:
            raise ValueError(f"{cut.name} removes all of {solid.name}")
    return mesh


def solid_extent(solid):
    """Return axis-aligned bounds of a solid after its cuts."""
    if not solid.cuts:
        return solid_bounds(solid)
    try:
        bounds = remaining_mesh(solid).bounds
    except ValueError:
        return solid_bounds(solid)
    return [bounds[0], bounds[2], bounds[4]], [bounds[1], bounds[3], bounds[5]]


def axis_limits(project):
    """Return min/max coordinates covering solids, ports, and lumped boxes."""
    lows = []
    highs = []
    for solid in project.solids:
        low, high = solid_extent(solid)
        lows.append(low)
        highs.append(high)
    for port in project.ports:
        low, high = _port_bounds(port)
        lows.append(low)
        highs.append(high)
    for element in project.lumped:
        low, high = _port_bounds(element)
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
        if material.kind == "PEC":
            props[material.name] = csx.AddMetal(material.name)
        else:
            props[material.name] = csx.AddMaterial(
                material.name,
                epsilon=material.epsilon,
                mue=material.mue,
                kappa=material.kappa,
                sigma=material.sigma,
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
    values = set()
    for item in each_solid(solid):
        values.update(_primitive_mesh_values(item, ny))
    return values


def _primitive_mesh_values(solid, ny):
    """Return mesh coordinates implied by one uncut primitive on axis ny."""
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
    elif solid.kind == "arc":
        values.update(point[ny] for point in arc_outline(solid))
        if ny == arc_axes(solid.axis)[2]:
            values.add(solid.center[ny] + solid.thickness)
    else:
        values.add(solid.start[ny])
        values.add(solid.stop[ny])
    return values


def mesh_lines(csx):
    """Return the sorted rectilinear mesh lines from a CSX structure."""
    grid = csx.GetGrid()
    return {
        axis: sorted(float(value) for value in grid.GetLines(axis))
        for axis in "xyz"
    }


def _build_mesh(fdtd, csx, project, props):
    """Place solid edges, metal edges, substrate samples, and a padded domain."""
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(project.sim.unit)
    low, high = axis_limits(project)
    for ny, axis in enumerate("xyz"):
        values = {low[ny], high[ny]}
        for solid in project.solids:
            values.update(_solid_mesh_values(solid, ny))
        for obj in project.ports + project.lumped:
            values.add(obj.start[ny])
            values.add(obj.stop[ny])
        mesh.AddLine(axis, sorted(values))
    for material in project.materials:
        if material.kind == "PEC":
            fdtd.AddEdges2Grid(
                dirs="xy",
                properties=props[material.name],
                metal_edge_res=project.sim.mesh_res,
            )
    substrate_top = 0.0
    for solid in project.solids:
        material = next(m for m in project.materials if m.name == solid.material)
        if material.kind != "PEC" and material.name != "Air":
            substrate_top = max(substrate_top, solid_extent(solid)[1][2])
    if substrate_top > 0:
        mesh.AddLine("z", np.linspace(0.0, substrate_top, 5))
        mesh.AddLine("z", np.arange(substrate_top, high[2], project.sim.mesh_res))
        mesh.AddLine("z", high[2])
    mesh.SmoothMeshLines("all", project.sim.mesh_res)
    _drop_small_cells(mesh, project.sim.mesh_res / 8)
    for obj in project.ports + project.lumped:
        for index, axis in enumerate("xyz"):
            mesh.AddLine(axis, [float(obj.start[index]), float(obj.stop[index])])


def _add_polyhedron(prop, mesh, priority):
    """Add a triangulated mesh to a CSXCAD property as a polyhedron."""
    poly = prop.AddPolyhedron(priority=priority)
    for point in mesh.points:
        poly.AddVertex(float(point[0]), float(point[1]), float(point[2]))
    for face in mesh.regular_faces:
        poly.AddFace([int(index) for index in face])


def _add_solid(prop, solid):
    """Add one GUI solid to a CSXCAD property."""
    if solid.cuts:
        _add_polyhedron(prop, remaining_mesh(solid), solid.priority)
        return
    if solid.kind == "cylinder":
        prop.AddCylinder(solid.start, solid.stop, solid.radius, priority=solid.priority)
    elif solid.kind == "sphere":
        prop.AddSphere(solid.center, solid.radius, priority=solid.priority)
    elif solid.kind == "arc":
        elevation = solid.center[arc_axes(solid.axis)[2]]
        if solid.thickness == 0:
            prop.AddPolygon(
                arc_coords(solid), solid.axis, elevation, priority=solid.priority
            )
        else:
            prop.AddLinPoly(
                arc_coords(solid),
                solid.axis,
                elevation,
                solid.thickness,
                priority=solid.priority,
            )
    else:
        prop.AddBox(solid.start, solid.stop, priority=solid.priority)


def _lumped_priority(project, element):
    """Return a lumped-element priority that stays above every solid."""
    highest = max((solid.priority for solid in project.solids), default=0)
    return max(int(element.priority), highest + 1)


def _add_lumped(csx, project):
    """Add each GUI lumped element as an openEMS LumpedElement box."""
    for element in project.lumped:
        check_lumped(element)
        prop = csx.AddLumpedElement(
            element.name,
            ny=ny_name(element.ny),
            R=float(element.resistance),
            C=float(element.capacitance),
            L=float(element.inductance),
            caps=bool(element.caps),
            LEtype=int(element.le_type),
        )
        prop.AddBox(
            element.start, element.stop, priority=_lumped_priority(project, element)
        )


def build_simulation(project):
    """Create the FDTD operator, CSX structure, lumped elements, and MSL ports."""
    csx = ContinuousStructure()
    props = _material_map(csx, project)
    for solid in project.solids:
        _add_solid(props[solid.material], solid)
    _add_lumped(csx, project)
    fdtd = openEMS(
        NrTS=project.sim.nr_ts,
        EndCriteria=end_criteria_linear(project.sim.end_criteria),
    )
    fdtd.SetCSX(csx)
    fdtd.SetGaussExcite(project.sim.f0, project.sim.fc)
    fdtd.SetBoundaryCond(project.sim.boundaries)
    _build_mesh(fdtd, csx, project, props)
    ports = []
    for port in project.ports:
        start, stop = msl_ends(project, port)
        ports.append(
            fdtd.AddMSLPort(
                port.number,
                props["PEC"],
                start,
                stop,
                port.prop_dir,
                port.exc_dir,
                excite=port.excite,
                FeedShift=(
                    project.sim.feed_shift_scale * project.sim.mesh_res
                    if port.excite
                    else 0.0
                ),
                MeasPlaneShift=port.meas_shift,
                Feed_R=port.feed_r,
                priority=_port_priority(project, port),
            )
        )
    return fdtd, ports, mesh_lines(csx)


def _s_name(recv, drive):
    """Return an S-parameter label such as S21 or S10,2."""
    if recv < 10 and drive < 10:
        return f"S{recv}{drive}"
    return f"S{recv},{drive}"


def _drive_port(project, driven):
    """Excite one port and return the previous excitation values."""
    saved = [port.excite for port in project.ports]
    for i, port in enumerate(project.ports):
        port.excite = -1.0 if i == driven else 0.0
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


def _prop_axis(prop_dir):
    """Return the axis index for a propagation direction such as x or -y."""
    text = str(prop_dir).strip().lower()
    if text in ("0", "1", "2"):
        return int(text)
    if text and text[-1] in "xyz":
        return "xyz".index(text[-1])
    raise ValueError(f"invalid prop_dir: {prop_dir}")


def _pec_names(project):
    """Return the names of PEC materials."""
    return {material.name for material in project.materials if material.kind == "PEC"}


def _point_in_primitive(solid, point):
    """Return True if a point lies in or on an uncut primitive."""
    if solid.kind == "sphere":
        delta = [point[i] - solid.center[i] for i in range(3)]
        return sum(value * value for value in delta) <= solid.radius**2 + 1e-12
    if solid.kind == "arc":
        return point_in_arc(solid, point)
    if solid.kind == "cylinder":
        start = np.array(solid.start, dtype=float)
        axis = np.array(solid.stop, dtype=float) - start
        length2 = float(np.dot(axis, axis))
        offset = np.array(point, dtype=float) - start
        if length2 == 0:
            return float(np.linalg.norm(offset)) <= solid.radius + 1e-9
        frac = min(1.0, max(0.0, float(np.dot(offset, axis) / length2)))
        return float(np.linalg.norm(offset - frac * axis)) <= solid.radius + 1e-9
    low, high = solid_bounds(solid)
    return all(low[i] - 1e-9 <= point[i] <= high[i] + 1e-9 for i in range(3))


def _point_in_solid(solid, point):
    """Return True if a point lies in the solid after its cuts."""
    if not _point_in_primitive(solid, point):
        return False
    return not any(_point_in_solid(cut, point) for cut in solid.cuts)


def _pec_at(project, point):
    """Return True if PEC metal or a PEC boundary occupies a point."""
    low, high = axis_limits(project)
    for axis in range(3):
        on_low = abs(point[axis] - float(low[axis])) <= 1e-9
        on_high = abs(point[axis] - float(high[axis])) <= 1e-9
        if on_low and project.sim.boundaries[2 * axis] == "PEC":
            return True
        if on_high and project.sim.boundaries[2 * axis + 1] == "PEC":
            return True
    pec = _pec_names(project)
    return any(
        solid.material in pec and _point_in_solid(solid, point) for solid in project.solids
    )


def _port_plane_filled(project, port, axis, coord):
    """Return True if PEC covers the port footprint on one excitation plane."""
    low, high = _port_bounds(port)
    across = [index for index in range(3) if index != axis]
    for u in (0.0, 0.5, 1.0):
        for v in (0.0, 0.5, 1.0):
            point = [0.0, 0.0, 0.0]
            point[axis] = coord
            point[across[0]] = float(low[across[0]]) + u * float(
                high[across[0]] - low[across[0]]
            )
            point[across[1]] = float(low[across[1]]) + v * float(
                high[across[1]] - low[across[1]]
            )
            if not _pec_at(project, point):
                return False
    return True


def _plane_pec_area(project, port, axis, coord):
    """Return PEC area on a port plane; a PEC boundary counts as unbounded."""
    low, high = axis_limits(project)
    if abs(coord - float(low[axis])) <= 1e-9 and project.sim.boundaries[2 * axis] == "PEC":
        return float("inf")
    if (
        abs(coord - float(high[axis])) <= 1e-9
        and project.sim.boundaries[2 * axis + 1] == "PEC"
    ):
        return float("inf")
    pec = _pec_names(project)
    port_low, port_high = _port_bounds(port)
    area = 0.0
    for solid in project.solids:
        if solid.material not in pec:
            continue
        bounds = solid_extent(solid)
        if coord < bounds[0][axis] - 1e-9 or coord > bounds[1][axis] + 1e-9:
            continue
        if any(
            bounds[1][i] < port_low[i] - 1e-9 or bounds[0][i] > port_high[i] + 1e-9
            for i in range(3)
            if i != axis
        ):
            continue
        span = [bounds[1][i] - bounds[0][i] for i in range(3) if i != axis]
        area += span[0] * span[1]
    return area


def msl_ends(project, port):
    """Return MSL start/stop with the strip at start and ground at stop."""
    start = [float(value) for value in port.start]
    stop = [float(value) for value in port.stop]
    axis = _prop_axis(port.exc_dir)
    start_filled = _port_plane_filled(project, port, axis, start[axis])
    stop_filled = _port_plane_filled(project, port, axis, stop[axis])
    swap = start_filled and not stop_filled
    if start_filled and stop_filled:
        swap = _plane_pec_area(project, port, axis, start[axis]) > _plane_pec_area(
            project, port, axis, stop[axis]
        )
    if swap:
        start[axis], stop[axis] = stop[axis], start[axis]
    return start, stop


def _port_priority(project, port):
    """Return a port priority that stays above every solid."""
    highest = max((solid.priority for solid in project.solids), default=0)
    return max(int(port.priority), highest + 1)


def _port_warnings(project):
    """Warn when a port is too short or its measurement plane is misplaced."""
    mesh_res = project.sim.mesh_res
    feed = project.sim.feed_shift_scale * mesh_res
    need = feed + 4.0 * mesh_res
    warnings = []
    for port in project.ports:
        axis = _prop_axis(port.prop_dir)
        length = abs(float(port.stop[axis]) - float(port.start[axis]))
        if length < need:
            warnings.append(
                f"Warning: {port.name} length {length:.4g} mm is below "
                f"the minimum {need:.4g} mm along {port.prop_dir}"
            )
        min_shift = feed + 2.0 * mesh_res
        max_shift = length - 2.0 * mesh_res
        shift = float(port.meas_shift)
        if shift < min_shift:
            warnings.append(
                f"Warning: {port.name} meas_shift {shift:.4g} mm is below "
                f"the minimum {min_shift:.4g} mm"
            )
        elif shift > max_shift:
            warnings.append(
                f"Warning: {port.name} meas_shift {shift:.4g} mm is above "
                f"the maximum {max_shift:.4g} mm"
            )
    return warnings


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


def _cell_size_line(project):
    """Return mesh_res as a fraction of the free-space wavelength at f0."""
    if project.sim.f0 <= 0:
        return "Free-space cell size at f0: unavailable (f0 must be > 0)"
    wavelength = 299792458.0 / project.sim.f0 / project.sim.unit
    fraction = project.sim.mesh_res / wavelength
    return (
        f"Free-space cell size at f0: {fraction:.4g} wavelengths "
        f"(mesh_res {project.sim.mesh_res:.4g} mm, lambda {wavelength:.4g} mm)"
    )


def validate(project, sim_path):
    """Build the mesh, run openEMS preprocessing, and return a report and mesh."""
    sim_path = os.path.abspath(sim_path)
    os.makedirs(sim_path, exist_ok=True)
    saved = _drive_port(project, 0) if project.ports else None
    try:
        fdtd, _ports, mesh = build_simulation(project)
        xml = os.path.join(sim_path, "validate.xml")
        fdtd.Write2XML(xml)
        proc = subprocess.run(
            [_openems_exe(), xml, "--no-simulation"],
            cwd=sim_path,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        if saved is not None:
            _restore_excite(project, saved)
    text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    lines = _setup_lines(text)
    if not any(line.startswith("FDTD simulation size:") for line in lines):
        detail = text.strip() or f"openEMS exited with code {proc.returncode}"
        raise RuntimeError(detail)
    ports = len(project.ports)
    lines.append(_cell_size_line(project))
    lines.append(
        f"S-parameter sweep: {ports} port excitation(s), "
        f"up to {project.sim.nr_ts} timesteps each"
    )
    lines.extend(_port_warnings(project))
    warnings = [line for line in lines if "Warning" in line or "Error" in line]
    if not warnings:
        lines.append("openEMS setup warnings: none")
    return "\n".join(lines), mesh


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


def _result_network(project, result):
    """Build a scikit-rf Network from a completed S-parameter sweep."""
    from skrf import Network  # pylint: disable=import-outside-toplevel

    numbers = sorted(port.number for port in project.ports)
    freq = np.asarray(result["freq"], dtype=float)
    s_params = np.zeros((len(freq), len(numbers), len(numbers)), dtype=complex)
    for recv_i, recv in enumerate(numbers):
        for drive_i, drive in enumerate(numbers):
            s_params[:, recv_i, drive_i] = result["s"][_s_name(recv, drive)]
    return Network(f=freq, s=s_params, z0=project.sim.ref_impedance)


def network_checks(project, result):
    """Return IEEE 370 passivity, reciprocity, and causality scores."""
    from skrf.calibration.deembedding import (  # pylint: disable=import-outside-toplevel
        IEEEP370_FD_QM,
    )

    ntwk = _result_network(project, result)
    if ntwk.nports < 2:
        raise ValueError("network checks need at least two ports")
    quality = IEEEP370_FD_QM().check_se_quality(ntwk)
    lines = ["Network checks:"]
    for name in ("passivity", "reciprocity", "causality"):
        item = quality[name]
        lines.append(f"{name} is {item['evaluation']} ({item['value']:.2f}%)")
    return "\n".join(lines)


def simulate(project, sim_path, log=None):
    """Sweep each port, then return frequency and every Sij trace in dB."""
    sim_path = os.path.abspath(sim_path)
    cwd = os.getcwd()
    freq = np.linspace(
        max(1e8, project.sim.f0 - project.sim.fc), project.sim.f0 + project.sim.fc, 201
    )
    traces = {}
    complex_traces = {}
    mesh = None
    try:
        for driven, port in enumerate(project.ports):
            saved = _drive_port(project, driven)
            try:
                if log:
                    log(f"Building CSXCAD model for {port.name}...")
                fdtd, ports, lines = build_simulation(project)
                if mesh is None:
                    mesh = lines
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
        return {"freq": freq, "s_db": traces, "s": complex_traces, "mesh": mesh}
    finally:
        os.chdir(cwd)
