from enum import IntEnum


class TimeDomain(IntEnum):
    Discrete = 0
    Continuous = 1


class SurfaceContactType(IntEnum):
    Undefined = 0
    IdealRotation = 1
    SmoothStickSlip = 2


class SurfaceType(IntEnum):
    Undefined = 0
    FlatLevel = 1
    FlatInclined = 2
    Cubic = 3


class GeometryTypes(IntEnum):
    Undefined = 0
    Spherical = 1
    Cubic = 2


class SimulatorType(IntEnum):
    Undefined = 0
    Manual = 1
    Ros = 2


class PhysicalEngineType(IntEnum):
    Undefined = 0
    Ode = 1
    Gazebo = 2
    Bullet = 3
    MuJoCo = 4
    Simscape = 5
    Real = 6
    IsaacSim = 7


class PhysicalEngineStatus(IntEnum):
    Undefined = 0
    Running = 1
    Paused = 2
    Stopped = 3
    Finished = 4


RosPhysicalEngine = PhysicalEngineType
