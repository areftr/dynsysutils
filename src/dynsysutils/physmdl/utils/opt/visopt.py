from dynsysutils.utils.subfields_repr import SubfieldsReprMixin
from beartype import beartype


@beartype
class JointVisOpt(SubfieldsReprMixin):
    kin: bool
    con: bool
    eff: bool

    def __init__(
        self,
        kin: bool = False,
        con: bool = False,
        eff: bool = False,
    ) -> None:
        self.kin = bool(kin)
        self.con = bool(con)
        self.eff = bool(eff)


@beartype
class BodyVisOpt(SubfieldsReprMixin):
    org: bool
    com: bool
    rot: bool

    def __init__(
        self,
        org: bool = False,
        com: bool = False,
        rot: bool = False,
    ) -> None:
        self.org = bool(org)
        self.com = bool(com)
        self.rot = bool(rot)


@beartype
class ModelSsVisOpt(SubfieldsReprMixin):
    input: bool
    state: bool
    state_derivatives: bool

    def __init__(
        self,
        input: bool = True,
        state: bool = True,
        state_derivatives: bool = False,
    ) -> None:
        self.input = bool(input)
        self.state = bool(state)
        self.state_derivatives = bool(state_derivatives)


@beartype
class ModelVisOpt(SubfieldsReprMixin):
    ss: ModelSsVisOpt
    joint: JointVisOpt
    body: BodyVisOpt
    cntc: bool
    plot_results: bool

    def __init__(
        self,
        ss: ModelSsVisOpt | None = None,
        joint: JointVisOpt | None = None,
        body: BodyVisOpt | None = None,
        cntc: bool = False,
        plot_results: bool = True,
        state: bool | None = None,
        input: bool | None = None,
    ) -> None:
        self.ss = ModelSsVisOpt() if ss is None else ss
        if state is not None:
            self.ss.state = bool(state)
        if input is not None:
            self.ss.input = bool(input)
        self.joint = JointVisOpt() if joint is None else joint
        self.body = BodyVisOpt() if body is None else body
        self.cntc = bool(cntc)
        self.plot_results = bool(plot_results)

    @property
    def state(self) -> bool:
        result = self.ss.state
        return result

    @state.setter
    def state(self, value: bool) -> None:
        self.ss.state = bool(value)

    @property
    def input(self) -> bool:
        result = self.ss.input
        return result

    @input.setter
    def input(self, value: bool) -> None:
        self.ss.input = bool(value)
