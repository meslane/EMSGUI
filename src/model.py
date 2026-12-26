"""Project data for the microstrip GUI."""

from dataclasses import dataclass, field

C0 = 299792458.0


@dataclass
class Material:
    """A metal or dielectric used by solids and ports."""

    name: str
    kind: str
    epsilon: float = 1.0


@dataclass
class Solid:
    """An axis-aligned box assigned to a material."""

    name: str
    material: str
    start: list
    stop: list
    priority: int = 0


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
    feed_shift: float = 0.0
    meas_shift: float = 0.0
    feed_r: float = 50.0
    priority: int = 10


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
    nr_ts: int = 40000
    end_criteria: float = 1e-3
    pad: float = 16.0
    ref_impedance: float = 50.0


@dataclass
class Project:
    """Editable model shown in the GUI and sent to openEMS."""

    materials: list
    solids: list
    ports: list
    sim: SimSettings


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
            Material("PEC", "metal"),
            Material("Substrate", "dielectric", eps),
        ],
        solids=[
            Solid("Ground", "PEC", [-22.0, -8.0, 0.0], [22.0, 8.0, 0.0], 10),
            Solid("Substrate", "Substrate", [-22.0, -8.0, 0.0], [22.0, 8.0, height], 0),
            Solid("Trace", "PEC", [-8.0, -width / 2, height], [8.0, width / 2, height], 10),
        ],
        ports=[
            Port(
                "Port 1",
                1,
                "PEC",
                [-18.0, -width / 2, height],
                [-8.0, width / 2, 0.0],
                excite=-1.0,
                feed_shift=2 * mesh_res,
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
