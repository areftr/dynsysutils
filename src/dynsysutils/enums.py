from enum import IntEnum


class FieldType(IntEnum):
    Void = -1
    FlatGround = 0
    RandomObstacles = 1
    InclinedSurfaces = 2
    InclinedDynamicSurface = 3
    Stairs = 4
    CustomSurface = 5
    CustomDynamicSurface = 6


class TimeDomain(IntEnum):
    Discrete = 0
    Continuous = 1


class SurfaceContactType(IntEnum):
    Undefined = 0
    IdealRotation = 1
    SmoothStickSlip = 2
    SimscapeDefault = 3


class SurfaceType(IntEnum):
    Undefined = 0
    FlatLevel = 1
    FlatInclined = 2
    Cubic = 3


class GeometryTypes(IntEnum):
    Undefined = 0
    Spherical = 1
    Cubic = 2
    Ellipsoidal = 3
    GridSurface = 4


class PhysicalEngineType(IntEnum):
    Ode = 1
    Simscape = 5
    IsaacSim = 7


class ConstraintKind(IntEnum):
    Holonomic = 0
    Nonholonomic = 1


class PrintMode(IntEnum):
    none = 0
    Verdict = 1
    Basic = 2
    Full = 3


class ResultStatus(IntEnum):
    Unknown = 0
    Failed = 1
    MerelyPassed = 2
    Passed = 3


class CtrlInitCondAutoSetType(IntEnum):
    Default = 0
    Custom = 1
    ByPlant = 2
