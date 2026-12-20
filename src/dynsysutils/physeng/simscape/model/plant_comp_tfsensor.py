from pymatlabutils.simulink.blockdiagram import BlockDiagram

from dynsysutils.physmdl.mechanical.element.frame import WORLD_FRAME
from dynsysutils.physmdl.mechanical.mechanism.utility.transformsensor import TransformSensor
from beartype import beartype
from pymatlabutils.simulink.slx import Slx


@beartype
def ensure_transform_sensor(bd: BlockDiagram, ts: TransformSensor) -> None:
    if not isinstance(ts, TransformSensor):
        return
    use_world = ts.runtime.frame_B is WORLD_FRAME or ts.runtime.frame_B.uname == WORLD_FRAME.uname
    if ts.sense_translation and ts.sense_rotation:
        bd.ensure_transform_sensor("sensor", global_=use_world, format=True)
        return
    if ts.sense_translation:
        bd.ensure_translation_sensor("sensor", global_=use_world, format=True)
        return
    bd.ensure_rotation_sensor("sensor", global_=use_world, format=True)


@beartype
def sensed_transform_sensor_ports(slx: Slx) -> list[tuple[str, str, str]]:
    mech = slx._mechanical_mechanism()
    ports: list[tuple[str, str, str]] = []
    for ts in list(mech.transformsensor_dict.values()):
        if not ts.conf.sensed:
            continue
        u = str(ts.uname)
        tag = f"sen_{u}"
        ports.append((ts.uname, "sen", tag))
    return ports
