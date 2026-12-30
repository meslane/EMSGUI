"""Project data for the geometry editor and microstrip GUI."""

import json
import math
import re
from dataclasses import asdict, dataclass, field

PROJECT_VERSION = 1
SOLID_KINDS = ("box", "cylinder", "sphere", "arc")
DISPLAY_KINDS = ("solid", "wireframe")


@dataclass
class Material:
    """A PEC or isotropic material used by solids and ports."""

    name: str
    kind: str
    epsilon: float = 1.0
    mue: float = 1.0
    kappa: float = 0.0
    sigma: float = 0.0
    color: str = "#8ab4d4"
    transparency: float = 0.45
    display: str = "solid"


def pec_material():
    """Return the built-in PEC material."""
    return Material("PEC", "PEC", color="#c4a35a")


def material_kind(kind):
    """Return PEC or material, mapping older metal and dielectric kinds."""
    if str(kind).strip() in ("PEC", "pec", "metal"):
        return "PEC"
    return "material"


def ensure_pec(materials):
    """Keep one immutable PEC material at the front of the list."""
    pec = None
    kept = []
    for material in materials:
        material.kind = material_kind(material.kind)
        if material.kind == "PEC" or material.name == "PEC":
            if pec is None:
                pec = pec_material()
                pec.color = material.color
                pec.transparency = material.transparency
                pec.display = material.display
            continue
        kept.append(material)
    return [pec or pec_material()] + kept


@dataclass
class Solid:  # pylint: disable=too-many-instance-attributes
    """A box, cylinder, sphere, or arc assigned to a material."""

    name: str
    material: str
    start: list
    stop: list
    priority: int = 0
    kind: str = "box"
    center: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    radius: float = 1.0
    visible: bool = True
    params: dict = field(default_factory=dict)
    width: float = 1.0
    start_angle: float = 0.0
    sweep: float = 90.0
    axis: str = "z"
    thickness: float = 0.0
    cuts: list = field(default_factory=list)


@dataclass
class Port:  # pylint: disable=too-many-instance-attributes
    """A microstrip port defined by a start/stop box."""

    name: str
    number: int
    start: list
    stop: list
    prop_dir: str = "x"
    exc_dir: str = "z"
    excite: float = 0.0
    meas_shift: float = 0.0
    feed_r: float = 50.0
    priority: int = 10
    visible: bool = True
    params: dict = field(default_factory=dict)
    show_prop_arrow: bool = True
    show_exc_arrows: bool = True


@dataclass
class LumpedElement:  # pylint: disable=too-many-instance-attributes
    """An openEMS lumped RLC element defined by a start/stop box."""

    name: str
    start: list
    stop: list
    ny: str = "x"
    resistance: float = 50.0
    capacitance: float = 0.0
    inductance: float = 0.0
    caps: bool = True
    le_type: int = 0
    priority: int = 10
    visible: bool = True
    params: dict = field(default_factory=dict)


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
    end_criteria: float = -20.0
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
    lumped: list = field(default_factory=list)
    axes_visible: bool = True
    grid_visible: bool = True
    grid_spacing: float = 5.0
    grid_plane: str = "xy"
    variables: dict = field(default_factory=dict)


def each_solid(solid):
    """Yield a solid and every nested cut stored on it."""
    yield solid
    for cut in solid.cuts:
        yield from each_solid(cut)


def unique_name(names, prefix):
    """Return prefix, or prefix plus a number, that is not already used."""
    used = set(names)
    if prefix not in used:
        return prefix
    index = 1
    while f"{prefix}{index}" in used:
        index += 1
    return f"{prefix}{index}"


_NUMBER = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
GEOM_FUNCS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "deg2rad": math.radians,
    "rad2deg": math.degrees,
}


class _GeomParser:
    """Parse a geometry expression of numbers, variables, functions, and + - * /."""

    def __init__(self, text, variables):
        self.text = str(text).strip()
        self.variables = variables
        self.i = 0
        self.used = False

    def _skip(self):
        """Advance past whitespace."""
        while self.i < len(self.text) and self.text[self.i].isspace():
            self.i += 1

    def _peek(self):
        """Return the next non-space character, or an empty string."""
        self._skip()
        if self.i >= len(self.text):
            return ""
        return self.text[self.i]

    def expr(self):
        """Parse addition and subtraction."""
        value = self.term()
        while self._peek() in ("+", "-"):
            op = self.text[self.i]
            self.i += 1
            rhs = self.term()
            value = value + rhs if op == "+" else value - rhs
        return value

    def term(self):
        """Parse multiplication and division."""
        value = self.unary()
        while self._peek() in ("*", "/"):
            op = self.text[self.i]
            self.i += 1
            rhs = self.unary()
            if op == "*":
                value *= rhs
            elif rhs == 0:
                raise ValueError("division by zero")
            else:
                value /= rhs
        return value

    def unary(self):
        """Parse a leading plus or minus."""
        sign = 1.0
        while self._peek() in ("+", "-"):
            if self.text[self.i] == "-":
                sign = -sign
            self.i += 1
        return sign * self.atom()

    def atom(self):
        """Parse a number, variable, or parenthesized expression."""
        ch = self._peek()
        if ch == "(":
            self.i += 1
            value = self.expr()
            if self._peek() != ")":
                raise ValueError("missing closing parenthesis")
            self.i += 1
            return value
        match = _NUMBER.match(self.text, self.i)
        if match:
            self.i = match.end()
            return float(match.group())
        if ch.isalpha() or ch == "_":
            start = self.i
            self.i += 1
            while self.i < len(self.text) and (
                self.text[self.i].isalnum() or self.text[self.i] == "_"
            ):
                self.i += 1
            name = self.text[start : self.i]
            if self._peek() == "(":
                return self._call(name)
            if name not in self.variables:
                raise ValueError(f"unknown design variable: {name}")
            self.used = True
            return float(self.variables[name])
        raise ValueError(f"invalid geometry value: {self.text or '(empty)'}")

    def _call(self, name):
        """Parse and evaluate one function call."""
        if name not in GEOM_FUNCS:
            raise ValueError(f"unknown function: {name}")
        self._skip()
        self.i += 1
        value = self.expr()
        if self._peek() != ")":
            raise ValueError("missing closing parenthesis")
        self.i += 1
        return GEOM_FUNCS[name](value)

    def finish(self):
        """Raise if any input remains after the expression."""
        if self._peek():
            raise ValueError(f"invalid geometry value: {self.text}")


def _eval_geom(text, variables):
    """Return a geometry expression value and whether it used a variable."""
    parser = _GeomParser(text, variables)
    if not parser.text:
        raise ValueError("invalid geometry value: (empty)")
    value = parser.expr()
    parser.finish()
    return value, parser.used


def eval_geom(text, variables):
    """Return the numeric value of a geometry expression."""
    return _eval_geom(text, variables)[0]


def set_geom(obj, key, text, variables):
    """Evaluate a geometry field and remember a variable expression."""
    value, used = _eval_geom(text, variables)
    if used:
        obj.params[key] = str(text).strip()
    else:
        obj.params.pop(key, None)
    return value


def _geom(obj, key, fallback, variables):
    """Return a bound geometry value, or the stored fallback."""
    if key in obj.params:
        return eval_geom(obj.params[key], variables)
    return fallback


def _cylinder_axis(start, stop):
    """Return the axis index of a cylinder, defaulting to z."""
    delta = [abs(stop[i] - start[i]) for i in range(3)]
    if max(delta) == 0:
        return 2
    return delta.index(max(delta))


def _arc_axis_name(axis):
    """Return a valid arc axis name, defaulting to z."""
    name = str(axis).strip().lower()
    return name if name in "xyz" else "z"


def ny_name(ny):
    """Return x, y, or z for an openEMS lumped-element direction."""
    name = str(ny).strip().lower()
    if name in ("0", "1", "2"):
        return "xyz"[int(name)]
    if name in "xyz" and len(name) == 1:
        return name
    raise ValueError("ny must be x, y, or z")


def check_lumped(element):
    """Raise ValueError if a lumped element is not usable by openEMS."""
    axis = "xyz".index(ny_name(element.ny))
    if abs(float(element.stop[axis]) - float(element.start[axis])) < 1e-12:
        raise ValueError("lumped element size along ny must be nonzero")
    values = (element.resistance, element.capacitance, element.inductance)
    if min(float(value) for value in values) < 0:
        raise ValueError("R, C, and L must be >= 0")
    if all(float(value) <= 0 for value in values):
        raise ValueError("at least one of R, C, or L must be > 0")
    if int(element.le_type) not in (0, 1):
        raise ValueError("LEtype must be 0 (parallel) or 1 (series)")


def arc_axes(axis):
    """Return the in-plane axes and normal index for an arc."""
    normal = "xyz".index(_arc_axis_name(axis))
    return (normal + 1) % 3, (normal + 2) % 3, normal


def check_arc(solid):
    """Raise ValueError if an arc solid has invalid geometry."""
    if str(solid.axis).strip().lower() not in "xyz":
        raise ValueError("axis must be x, y, or z")
    if solid.width <= 0:
        raise ValueError("width must be > 0")
    if solid.radius <= 0.5 * solid.width:
        raise ValueError("radius must be greater than half the width")
    if solid.sweep == 0 or abs(solid.sweep) > 360:
        raise ValueError("sweep must be nonzero and at most 360 degrees")


def _arc_angles(solid):
    """Return sample angles in radians along the arc sweep."""
    count = max(8, int(math.ceil(abs(solid.sweep) / 5.0)))
    return [
        math.radians(solid.start_angle + solid.sweep * index / count)
        for index in range(count + 1)
    ]


def _arc_point(solid, radius, angle):
    """Return one 3D point on an arc of the given radius and angle."""
    across, along, normal = arc_axes(solid.axis)
    point = [float(value) for value in solid.center]
    point[across] = solid.center[across] + radius * math.cos(angle)
    point[along] = solid.center[along] + radius * math.sin(angle)
    point[normal] = solid.center[normal]
    return point


def arc_outline(solid):
    """Return closed 3D outline points for an arc solid."""
    inner = solid.radius - 0.5 * solid.width
    outer = solid.radius + 0.5 * solid.width
    angles = _arc_angles(solid)
    points = [_arc_point(solid, outer, angle) for angle in angles]
    points.extend(_arc_point(solid, inner, angle) for angle in reversed(angles))
    return points


def arc_coords(solid):
    """Return CSXCAD polygon coordinates for an arc solid."""
    across, along, _normal = arc_axes(solid.axis)
    points = arc_outline(solid)
    return [point[across] for point in points], [point[along] for point in points]


def _on_sweep(angle, start, sweep):
    """Return True if an angle lies on the directed sweep."""
    if abs(sweep) >= 360:
        return True
    if sweep > 0:
        return (angle - start) % 360 <= sweep + 1e-8
    return (start - angle) % 360 <= -sweep + 1e-8


def point_in_arc(solid, point):
    """Return True if a point lies in or on an arc solid."""
    across, along, normal = arc_axes(solid.axis)
    height = point[normal] - solid.center[normal]
    low, high = sorted((0.0, solid.thickness))
    if solid.thickness == 0:
        if abs(height) > 1e-9:
            return False
    elif height < low - 1e-9 or height > high + 1e-9:
        return False
    delta_u = point[across] - solid.center[across]
    delta_v = point[along] - solid.center[along]
    radius = math.hypot(delta_u, delta_v)
    inner = solid.radius - 0.5 * solid.width
    outer = solid.radius + 0.5 * solid.width
    if radius < inner - 1e-9 or radius > outer + 1e-9:
        return False
    return _on_sweep(math.degrees(math.atan2(delta_v, delta_u)), solid.start_angle, solid.sweep)


def _resolve_arc(solid, variables):
    """Rewrite arc geometry from design-variable bindings."""
    solid.center = [
        _geom(solid, f"origin_{axis}", solid.center[i], variables)
        for i, axis in enumerate("xyz")
    ]
    solid.radius = _geom(solid, "radius", solid.radius, variables)
    solid.width = _geom(solid, "width", solid.width, variables)
    solid.start_angle = _geom(solid, "start_angle", solid.start_angle, variables)
    solid.sweep = _geom(solid, "sweep", solid.sweep, variables)
    solid.thickness = _geom(solid, "thickness", solid.thickness, variables)


def _resolve_solid(solid, variables):
    """Rewrite one solid from design-variable bindings."""
    if solid.kind == "sphere":
        solid.center = [
            _geom(solid, f"origin_{axis}", solid.center[i], variables)
            for i, axis in enumerate("xyz")
        ]
        solid.radius = _geom(solid, "radius", solid.radius, variables)
    elif solid.kind == "arc":
        _resolve_arc(solid, variables)
    elif solid.kind == "cylinder":
        axis = _cylinder_axis(solid.start, solid.stop)
        origin = [
            _geom(solid, f"origin_{name}", solid.start[i], variables)
            for i, name in enumerate("xyz")
        ]
        height = _geom(
            solid, "height", solid.stop[axis] - solid.start[axis], variables
        )
        diameter = _geom(solid, "diameter", 2 * solid.radius, variables)
        solid.start = origin
        solid.stop = list(origin)
        solid.stop[axis] = origin[axis] + height
        solid.radius = diameter / 2
    else:
        start = [
            _geom(solid, f"origin_{axis}", solid.start[i], variables)
            for i, axis in enumerate("xyz")
        ]
        size = [
            _geom(
                solid,
                f"size_{axis}",
                solid.stop[i] - solid.start[i],
                variables,
            )
            for i, axis in enumerate("xyz")
        ]
        solid.start = start
        solid.stop = [start[i] + size[i] for i in range(3)]


def _resolve_box(obj, variables):
    """Rewrite a start/stop box from origin and size bindings."""
    start = [
        _geom(obj, f"origin_{axis}", obj.start[i], variables)
        for i, axis in enumerate("xyz")
    ]
    size = [
        _geom(obj, f"size_{axis}", obj.stop[i] - obj.start[i], variables)
        for i, axis in enumerate("xyz")
    ]
    obj.start = start
    obj.stop = [start[i] + size[i] for i in range(3)]


def resolve_geometry(project):
    """Rewrite solid, port, and lumped coordinates from design-variable bindings."""
    variables = project.variables
    for solid in project.solids:
        for item in each_solid(solid):
            _resolve_solid(item, variables)
    for port in project.ports:
        _resolve_box(port, variables)
    for element in project.lumped:
        _resolve_box(element, variables)


def solid_bounds(solid):
    """Return axis-aligned min and max corners covering a solid."""
    if solid.kind == "sphere":
        low = [coord - solid.radius for coord in solid.center]
        high = [coord + solid.radius for coord in solid.center]
        return low, high
    if solid.kind == "arc":
        points = arc_outline(solid)
        low = [min(point[i] for point in points) for i in range(3)]
        high = [max(point[i] for point in points) for i in range(3)]
        normal = arc_axes(solid.axis)[2]
        low[normal] = min(low[normal], low[normal] + solid.thickness)
        high[normal] = max(high[normal], high[normal] + solid.thickness)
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


def end_criteria_db(value):
    """Return end criteria in dB, converting an older linear energy fraction."""
    value = float(value)
    if 0.0 < value <= 1.0:
        return 10.0 * math.log10(value)
    return value


def end_criteria_linear(db):
    """Return the openEMS linear energy fraction for an end-criteria dB value."""
    return 10.0 ** (float(db) / 10.0)


def blank_project():
    """Return an empty project with the built-in PEC material."""
    return Project(
        materials=[pec_material()],
        solids=[],
        ports=[],
        sim=SimSettings(),
    )


def project_to_dict(project):
    """Return a JSON-ready dict for a project."""
    data = asdict(project)
    data["version"] = PROJECT_VERSION
    return data


def _material_from_dict(data):
    """Build a Material from saved JSON, filling defaults for older files."""
    kind = material_kind(data.get("kind", "material"))
    if kind == "PEC" or data.get("name") == "PEC":
        material = pec_material()
        material.color = data.get("color", material.color)
        material.transparency = float(data.get("transparency", material.transparency))
        material.display = data.get("display", material.display)
        return material
    return Material(
        name=data["name"],
        kind="material",
        epsilon=float(data.get("epsilon", 1.0)),
        mue=float(data.get("mue", 1.0)),
        kappa=float(data.get("kappa", 0.0)),
        sigma=float(data.get("sigma", 0.0)),
        color=data.get("color", "#8ab4d4"),
        transparency=float(data.get("transparency", 0.45)),
        display=data.get("display", "solid"),
    )


def _lumped_from_dict(data):
    """Build a LumpedElement from saved JSON, filling openEMS defaults."""
    return LumpedElement(
        name=data["name"],
        start=list(data.get("start", [0.0, 0.0, 0.0])),
        stop=list(data.get("stop", [1.0, 0.0, 0.0])),
        ny=ny_name(data.get("ny", "x")),
        resistance=float(data.get("resistance", data.get("R", 50.0))),
        capacitance=float(data.get("capacitance", data.get("C", 0.0))),
        inductance=float(data.get("inductance", data.get("L", 0.0))),
        caps=bool(data.get("caps", True)),
        le_type=int(data.get("le_type", data.get("LEtype", 0))),
        priority=int(data.get("priority", 10)),
        visible=bool(data.get("visible", True)),
        params=dict(data.get("params", {})),
    )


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
        params=dict(data.get("params", {})),
        width=float(data.get("width", 1.0)),
        start_angle=float(data.get("start_angle", 0.0)),
        sweep=float(data.get("sweep", 90.0)),
        axis=_arc_axis_name(data.get("axis", "z")),
        thickness=float(data.get("thickness", 0.0)),
        cuts=[_solid_from_dict(item) for item in data.get("cuts", [])],
    )


def project_from_dict(data):
    """Rebuild a Project from a dict produced by project_to_dict."""
    version = int(data.get("version", PROJECT_VERSION))
    if version != PROJECT_VERSION:
        raise ValueError(f"unsupported project version: {version}")
    sim = data["sim"]
    pec_names = {
        item["name"]
        for item in data["materials"]
        if material_kind(item.get("kind", "material")) == "PEC"
        or item.get("name") == "PEC"
    }
    solids = [_solid_from_dict(item) for item in data["solids"]]
    for solid in solids:
        for item in each_solid(solid):
            if item.material in pec_names:
                item.material = "PEC"
    return Project(
        materials=ensure_pec(
            [_material_from_dict(item) for item in data["materials"]]
        ),
        solids=solids,
        ports=[
            Port(
                item["name"],
                int(item["number"]),
                list(item["start"]),
                list(item["stop"]),
                item.get("prop_dir", "x"),
                item.get("exc_dir", "z"),
                float(item.get("excite", 0.0)),
                float(item.get("meas_shift", 0.0)),
                float(item.get("feed_r", 50.0)),
                int(item.get("priority", 10)),
                bool(item.get("visible", True)),
                dict(item.get("params", {})),
                bool(item.get("show_prop_arrow", True)),
                bool(item.get("show_exc_arrows", True)),
            )
            for item in data["ports"]
        ],
        lumped=[_lumped_from_dict(item) for item in data.get("lumped", [])],
        sim=SimSettings(
            unit=float(sim.get("unit", 1e-3)),
            f0=float(sim["f0"]),
            fc=float(sim["fc"]),
            boundaries=list(sim["boundaries"]),
            mesh_res=float(sim["mesh_res"]),
            feed_shift_scale=float(sim.get("feed_shift_scale", 2.0)),
            nr_ts=int(sim["nr_ts"]),
            end_criteria=end_criteria_db(sim["end_criteria"]),
            pads=list(sim["pads"]),
            ref_impedance=float(sim.get("ref_impedance", 50.0)),
            face_visible=list(sim.get("face_visible", [True] * 6)),
        ),
        axes_visible=bool(data.get("axes_visible", True)),
        grid_visible=bool(data.get("grid_visible", True)),
        grid_spacing=float(data.get("grid_spacing", 5.0)),
        grid_plane=str(data.get("grid_plane", "xy")),
        variables={
            str(name): float(value)
            for name, value in data.get("variables", {}).items()
        },
    )


def save_project(project, path):
    """Write a project to a JSON file."""
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(project_to_dict(project), handle, indent=2)
        handle.write("\n")


def load_project(path):
    """Read a project from a JSON file."""
    with open(path, encoding="utf-8") as handle:
        project = project_from_dict(json.load(handle))
    resolve_geometry(project)
    return project
