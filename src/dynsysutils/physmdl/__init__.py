from dynsysutils.physmdl.element import (
    ActuatableComp,
    PhysicalComp,
    PhysicalElement,
    PhysicalState,
    SensibleComp,
)
from dynsysutils.physmdl.iomap import ActuatorInputMapEntry, SensorOutputMapEntry, StateMapEntry
from dynsysutils.physmdl.model import PhysicalModel
from dynsysutils.physmdl.physical import PhysicalEntity
from dynsysutils.physmdl.sensor import PhysicalSignal, Sensor

_MECHANICAL_EXPORTS = (
    "BodyPureDynEquation",
    "BodySummedDynEquation",
    "ConstraintComp",
    "ConstraintData",
    "CubicBody",
    "CubicGeometry",
    "EllipsoidalBody",
    "EllipsoidalGeometry",
    "FreeJoint",
    "Geometry",
    "GimbalJoint",
    "IdealRotationConstraint",
    "Joint",
    "KinSensor",
    "MechanicalComp",
    "MechanicalDynEquation",
    "MechanicalEntity",
    "MechanicalEnvironment",
    "MechanicalEquations",
    "MechanicalModel",
    "MechanicalSensor",
    "MechanicalSignal",
    "MechanicalSignalBus",
    "MechanicalWorld",
    "Mechanism",
    "MechanismComponent",
    "MechanismGroup",
    "PrismaticJoint",
    "RevoluteJoint",
    "RevoluteJointSensor",
    "RigidBody",
    "RigidBodySensor",
    "RotationalKinSensor",
    "SphericalBody",
    "SphericalGeometry",
    "SphericalJoint",
    "SphericalJointSensor",
    "Transformation",
    "TranslationalKinSensor",
    "WeldJoint",
)

__all__ = [
    "ActuatableComp",
    "ActuatorInputMapEntry",
    "PhysicalComp",
    "PhysicalElement",
    "PhysicalEntity",
    "PhysicalModel",
    "PhysicalSignal",
    "PhysicalState",
    "SensibleComp",
    "Sensor",
    "SensorOutputMapEntry",
    "StateMapEntry",
    *_MECHANICAL_EXPORTS,
]


def __getattr__(name: str):
    if name in _MECHANICAL_EXPORTS:
        from dynsysutils.physmdl import mechanical as _mechanical

        result = getattr(_mechanical, name)
        return result
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
