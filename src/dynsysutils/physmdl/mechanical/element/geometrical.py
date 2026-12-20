import numpy as np
from beartype import beartype

from dynsysutils.physmdl.element import (
    PhysicalElementConf,
    PhysicalElementParam,
    PhysicalElementRuntime,
)
from dynsysutils.physmdl.mechanical.element.frame import Frame
from dynsysutils.physmdl.mechanical.element.geometry import Geometry
from dynsysutils.physmdl.mechanical.mechanical import MechanicalComp


@beartype
class GeometricalConf(PhysicalElementConf):
    frame_key: str

    def __init__(self, frame_key: str = "") -> None:
        self.frame_key = frame_key


@beartype
class GeometricalParam(PhysicalElementParam):
    pass


@beartype
class GeometricalRuntime(PhysicalElementRuntime):
    frame: Frame

    def __init__(self, frame: Frame) -> None:
        self.frame = frame


@beartype
class Geometrical(MechanicalComp):
    """Mechanical component carrying geometry and a reference frame without mass/inertia."""

    name: str
    vis: dict | None
    geo: Geometry
    conf: GeometricalConf
    param: GeometricalParam
    runtime: GeometricalRuntime

    def __init__(
        self,
        uname: str,
        geo: Geometry | None = None,
        frame: Frame | None = None,
        vis: dict | None = None,
        conf: GeometricalConf | None = None,
        param: GeometricalParam | None = None,
        runtime: GeometricalRuntime | None = None,
    ) -> None:
        fr = Frame(uname=f"f_{uname}") if frame is None else frame
        fr.conf.owner_uname = uname
        geo_conf = GeometricalConf(frame_key=fr.uname) if conf is None else conf
        geo_param = GeometricalParam() if param is None else param
        geo_rt = GeometricalRuntime(frame=fr) if runtime is None else runtime
        MechanicalComp.__init__(self, uname=uname, conf=geo_conf, param=geo_param, runtime=geo_rt)
        self.name = uname
        if vis is None:
            self.vis = {"opacity": 0.5}
        else:
            self.vis = dict(vis)
            if "opacity" not in self.vis:
                self.vis["opacity"] = 0.5
        self.geo = Geometry() if geo is None else geo

    def plot_geometry(
        self,
        ax,
        pos: np.ndarray | None = None,
        R: np.ndarray | None = None,
        color: str | None = None,
    ) -> None:
        _ = R
        if pos is None:
            pos = np.zeros(3, dtype=np.float64)
        else:
            pos = np.asarray(pos, dtype=np.float64).reshape(3)
        c = "C0" if color is None else color
        ax.scatter(pos[0], pos[1], pos[2], marker="o", color=c)
