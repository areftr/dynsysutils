from dynsysutils.physmdl.mechanical.mechanical import MechanicalComp
from dynsysutils.physmdl.mechanical.element.assembly import Assembly
from beartype import beartype


@beartype
class MechanismComponent(MechanicalComp):
    assembly: Assembly

    def __init__(self, uname: str) -> None:
        MechanicalComp.__init__(self, uname=uname)
        self.assembly = Assembly()

    @property
    def actuated(self) -> bool:
        return False

    def register_parent(self, prnt_uname: str) -> None:
        self.assembly.register_parent(prnt_uname)

    def register_child(self, chld_uname: str) -> None:
        self.assembly.register_child(chld_uname)

    @property
    def prnt_uname_list(self) -> list[str]:
        return self.assembly.prnt_uname_list

    @property
    def chld_uname_list(self) -> list[str]:
        return self.assembly.chld_uname_list
