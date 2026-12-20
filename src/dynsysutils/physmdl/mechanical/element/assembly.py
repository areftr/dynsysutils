from dynsysutils.physmdl.mechanical.mechanical import MechanicalEntity
from beartype import beartype


@beartype
class Assembly(MechanicalEntity):
    _prnt_uname_list: list[str]
    _chld_uname_list: list[str]

    def __init__(self) -> None:
        self._prnt_uname_list = []
        self._chld_uname_list = []

    def register_parent(self, prnt_uname: str) -> None:
        self._prnt_uname_list.append(prnt_uname)

    def register_child(self, chld_uname: str) -> None:
        self._chld_uname_list.append(chld_uname)

    @property
    def prnt_uname_list(self) -> list[str]:
        return self._prnt_uname_list

    @property
    def chld_uname_list(self) -> list[str]:
        return self._chld_uname_list
