import numpy as np

from dynsysutils.physmdl.sensor import Sensor
from dynsysutils.physmdl.mechanical.mechanism.joint.joint import Joint, JointParam
from dynsysutils.physmdl.mechanical.sensor import MechanicalSensor, WrenchBus
from beartype import beartype


@beartype
class WeldJointParam(JointParam):
    def __init__(self) -> None:
        self.k = None
        self.c = None
        self.q_eq = np.float64(0.0)


@beartype
class WeldJointSensor(MechanicalSensor):
    def __init__(
        self,
        N_max: int | None = None,
        name: str = "wjnt",
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(N_max=N_max, name=name)
        if sense_deriv:
            self.add_bus(WrenchBus(name="con"))


@beartype
class WeldJoint(Joint):
    param: WeldJointParam

    def __init__(
        self,
        uname: str,
        param: WeldJointParam | None = None,
        sensed: bool = True,
        sense_deriv: bool = False,
    ) -> None:
        super().__init__(
            uname=uname,
            np_val=0,
            nv_val=0,
            sensed=sensed,
            param=param if param is not None else WeldJointParam(),
            dof_structural=[],
            sense_deriv=sense_deriv,
        )

    def gen_recdata_list(self) -> list[Sensor]:
        if not (self.conf.sensed and self.conf.sense_deriv):
            return []
        sen = WeldJointSensor(
            name=self.name or self.uname or "wjnt",
            sense_deriv=self.conf.sense_deriv,
        )
        sen.attach = self.uname
        return [sen]
