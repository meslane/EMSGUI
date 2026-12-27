"""Project data for the geometry editor and microstrip GUI."""

import json
import math
from dataclasses import asdict, dataclass, field

C0 = 299792458.0
PROJECT_VERSION = 1
SOLID_KINDS = ("box", "cylinder", "sphere")
DISPLAY_KINDS = ("solid", "wireframe")


@dataclass
class Material:
    """A metal or dielectric used by solids and ports."""

    name: str
    kind: str
    epsilon: float = 1.0
    color: str = "#8ab4d4"
    transparency: float = 0.45
    display: str = "solid"


@dataclass
class Solid:  # pylint: disable=too-many-instance-attributes
    """A box, cylinder, or sphere assigned to a material."""

    name: str
    material: str
    start: list
    stop: list
    priority: int = 0
    kind: str = "box"
    center: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    radius: float = 1.0
    visible: bool = True


@dataclass
class Port:  # pylint: disable=too-many-instance-attributes
    """A microstrip port defined by a start/stop box."""

    name: str
    number: int
    metal: str
    start: list
    stop: list
    prop_dir: str = "x"
    exc_dir: str = "z"
    excite: float = 0.0
    meas_shift: float = 0.0
    feed_r: float = 50.0
    priority: int = 10
    visible: bool = True


@dataclass
class SimSettings:  # pylint: disable=too-many-instance-attributes
    """FDTD excitation, mesh, and run limits."""

    unit: float = 1e-3
    f0: float = 2.5e9
    fc: float = 2.5e9
    boundaries: list = field(
        default_factory=lambda: ["PML_8", "PML_8", "PML_8", "PML_8", "PEC", "PML_8"]
    )
    mesh_res: float = 1.6
    feed_shift_scale: float = 2.0
    nr_ts: int = 40000
    end_criteria: float = 1e-3
    pads: list = field(
        default_factory=lambda: [16.0, 16.0, 16.0, 16.0, 0.0, 16.0]
    )
    ref_impedance: float = 50.0
    face_visible: list = field(default_factory=lambda: [True] * 6)


@dataclass
class Project:
    """Editable model shown in the GUI and sent to openEMS."""

    materials: list
    solids: list
    ports: list
    sim: SimSettings
    axes_visible: bool = True
    grid_visible: bool = True
    grid_spacing: float = 5.0
    grid_plane: str = "xy"


def unique_name(names, prefix):
    """Return prefix, or prefix plus a number, that is not already used."""
    used = set(names)
    if prefix not in used:
        return prefix
    index = 1
    while f"{prefix}{index}" in used:
        index += 1
    return f"{prefix}{index}"


def solid_bounds(solid):
    """Return axis-aligned min and max corners covering a solid."""
    if solid.kind == "sphere":
        low = [coord - solid.radius for coord in solid.center]
        high = [coord + solid.radius for coord in solid.center]
        return low, high
    start = [float(value) for value in solid.start]
    stop = [float(value) for value in solid.stop]
    low = [min(a, b) for a, b in zip(start, stop)]
    high = [max(a, b) for a, b in zip(start, stop)]
    if solid.kind != "cylinder":
        return low, high
    axis = [b - a for a, b in zip(start, stop)]
    length = math.sqrt(sum(value * value for value in axis))
    if length == 0:
        return (
            [value - solid.radius for value in start],
            [value + solid.radius for value in start],
        )
    pad = [
        solid.radius * math.sqrt(max(0.0, 1.0 - (axis[i] / length) ** 2))
        for i in range(3)
    ]
    return [low[i] - pad[i] for i in range(3)], [high[i] + pad[i] for i in range(3)]


def default_microstrip():
    """Return a two-port 50 ohm microstrip the user can edit."""
    height = 1.524
    width = 3.4
    eps = 3.38
    unit = 1e-3
    f0 = 2.5e9
    fc = 2.5e9
    mesh_res = C0 / ((f0 + fc) * eps**0.5) / unit / 20
    return Project(
        materials=[
            Material("PEC", "metal", color="#c4a35a"),
            Material("Substrate", "dielectric", eps, color="#6aa84f"),
            Material("Air", "dielectric", 1.0, color="#9ad0f5"),
        ],
        solids=[
            Solid("Ground", "PEC", [-22.0, -8.0, 0.0], [22.0, 8.0, 0.0], 10, "box"),
            Solid(
                "Substrate",
                "Substrate",
                [-22.0, -8.0, 0.0],
                [22.0, 8.0, height],
                0,
                "box",
            ),
            Solid(
                "Trace",
                "PEC",
                [-8.0, -width / 2, height],
                [8.0, width / 2, height],
                10,
                "box",
            ),
        ],
        ports=[
            Port(
                "Port 1",
                1,
                "PEC",
                [-18.0, -width / 2, height],
                [-8.0, width / 2, 0.0],
                excite=-1.0,
                meas_shift=4.0,
                feed_r=50.0,
            ),
            Port(
                "Port 2",
                2,
                "PEC",
                [18.0, -width / 2, height],
                [8.0, width / 2, 0.0],
                meas_shift=4.0,
                feed_r=50.0,
            ),
        ],
        sim=SimSettings(unit=unit, f0=f0, fc=fc, mesh_res=mesh_res),
    )


def project_to_dict(project):
    """Return a JSON-ready dict for a project."""
    data = asdict(project)
    data["version"] = PROJECT_VERSION
    return data


def _solid_from_dict(data):
    """Build a Solid from saved JSON, filling defaults for older boxes."""
    return Solid(
        name=data["name"],
        material=data["material"],
        start=list(data.get("start", [0.0, 0.0, 0.0])),
        stop=list(data.get("stop", [1.0, 1.0, 1.0])),
        priority=int(data.get("priority", 0)),
        kind=data.get("kind", "box"),
        center=list(data.get("center", [0.0, 0.0, 0.0])),
        radius=float(data.get("radius", 1.0)),
        visible=bool(data.get("visible", True)),
    )


def project_from_dict(data):
    """Rebuild a Project from a dict produced by project_to_dict."""
    version = int(data.get("version", PROJECT_VERSION))
    if version != PROJECT_VERSION:
        raise ValueError(f"unsupported project version: {version}")
    sim = data["sim"]
    return Project(
        materials=[
            Material(
                item["name"],
                item["kind"],
                float(item.get("epsilon", 1.0)),
                item.get("color", "#8ab4d4"),
                float(item.get("transparency", 0.45)),
                item.get("display", "solid"),
            )
            for item in data["materials"]
        ],
        solids=[_solid_from_dict(item) for item in data["solids"]],
        ports=[
            Port(
                item["name"],
                int(item["number"]),
                item["metal"],
                list(item["start"]),
                list(item["stop"]),
                item.get("prop_dir", "x"),
                item.get("exc_dir", "z"),
                float(item.get("excite", 0.0)),
                float(item.get("meas_shift", 0.0)),
                float(item.get("feed_r", 50.0)),
                int(item.get("priority", 10)),
                bool(item.get("visible", True)),
            )
            for item in data["ports"]
        ],
        sim=SimSettings(
            unit=float(sim.get("unit", 1e-3)),
            f0=float(sim["f0"]),
            fc=float(sim["fc"]),
            boundaries=list(sim["boundaries"]),
            mesh_res=float(sim["mesh_res"]),
            feed_shift_scale=float(sim.get("feed_shift_scale", 2.0)),
            nr_ts=int(sim["nr_ts"]),
            end_criteria=float(sim["end_criteria"]),
            pads=list(sim["pads"]),
            ref_impedance=float(sim.get("ref_impedance", 50.0)),
            face_visible=list(sim.get("face_visible", [True] * 6)),
        ),
        axes_visible=bool(data.get("axes_visible", True)),
        grid_visible=bool(data.get("grid_visible", True)),
        grid_spacing=float(data.get("grid_spacing", 5.0)),
        grid_plane=str(data.get("grid_plane", "xy")),
    )


def save_project(project, path):
    """Write a project to a JSON file."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(project_to_dict(project), handle, indent=2)
        handle.write("\n")


def load_project(path):
    """Read a project from a JSON file."""
    with open(path, encoding="utf-8") as handle:
        return project_from_dict(json.load(handle))
