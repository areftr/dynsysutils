"""Subsystem layout placeholders extracted from formatted Simscape subsystems."""

import json
from pathlib import Path

from beartype import beartype


_LAYOUT_DIR = Path(__file__).resolve().parent


@beartype
class SubsystemLayout:
    """Generic subsystem format: blocks, lines, placeholder roles."""

    version: int
    name: str
    path: str
    blocks: dict
    lines: list
    placeholders: dict[str, str]
    roles: list[str]

    def __init__(self, data: dict) -> None:
        self.version = int(data.get("version", 1))
        self.name = str(data.get("name", ""))
        self.path = str(data.get("path", ""))
        self.blocks = dict(data.get("blocks", {}))
        lines = data.get("lines", [])
        if isinstance(lines, dict):
            self.lines = [lines]
        else:
            self.lines = list(lines)
        self.placeholders = dict(data.get("placeholders", {}))
        roles = data.get("roles", list(self.placeholders.keys()))
        self.roles = list(roles)

    @classmethod
    def from_json(cls, path: str | Path) -> "SubsystemLayout":
        p = Path(path)
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        result = cls(data)
        return result

    def to_dict(self) -> dict:
        result = {
            "version": self.version,
            "name": self.name,
            "path": self.path,
            "blocks": self.blocks,
            "lines": self.lines,
            "placeholders": self.placeholders,
            "roles": self.roles,
        }
        return result

    def skip_roles_without_sensors(
        self,
        sense_org: bool,
        sense_com: bool,
    ) -> list[str]:
        """Roles to skip when applying layout to a body without those sensors."""
        skip: list[str] = []
        if not sense_org:
            skip.extend(
                [
                    "org_sensor",
                    "goto_org",
                    "from_org",
                ]
            )
        if not sense_com:
            skip.extend(
                [
                    "com_sensor",
                    "goto_com",
                    "from_com",
                    "tf_com",
                ]
            )
        if not sense_org and not sense_com:
            skip.extend(["sen_bus", "sen_out"])
        elif not (sense_org and sense_com):
            skip.append("sen_bus")
        result = list(dict.fromkeys(skip))
        return result

    def block_for_role(self, role: str) -> dict | None:
        key = self.placeholders.get(role)
        if key is None:
            return None
        result = self.blocks.get(key)
        return result


@beartype
class BodySensedSubsystemLayout(SubsystemLayout):
    """Body SS layout with org/com sensor placeholders (from formatted pend)."""

    SENSOR_ROLES: tuple[str, ...] = (
        "org_sensor",
        "com_sensor",
        "goto_org",
        "goto_com",
        "from_org",
        "from_com",
        "sen_bus",
        "sen_out",
        "tf_com",
        "world",
    )

    @classmethod
    def pend(cls) -> "BodySensedSubsystemLayout":
        path = _LAYOUT_DIR / "body_sensed_pend.json"
        result = cls.from_json(path)
        return result

    @classmethod
    def from_json(cls, path: str | Path) -> "BodySensedSubsystemLayout":
        p = Path(path)
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        result = cls(data)
        return result


@beartype
class Prismatic1DofSubsystemLayout(SubsystemLayout):
    """Frozen prismatic (1-DoF) joint SS layout from formatted pri_motion."""

    @classmethod
    def default(cls) -> "Prismatic1DofSubsystemLayout":
        path = _LAYOUT_DIR / "prismatic_1dof.json"
        result = cls.from_json(path)
        return result

    @classmethod
    def from_json(cls, path: str | Path) -> "Prismatic1DofSubsystemLayout":
        p = Path(path)
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        result = cls(data)
        return result
