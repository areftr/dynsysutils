from enum import Enum
from typing import NamedTuple

import numpy as np
from beartype import beartype

from sciutils.trajectory.path import GeometricPath
from sciutils.trajectory.refsignal import ReferenceSignal
from sciutils.trajectory.trajectory import Trajectory


class TrackingReferenceType(Enum):
    Trajectory = "trajectory"
    Path = "path"
    Signal = "signal"


class RefIndexMapEntry(NamedTuple):
    ref_type: TrackingReferenceType
    ref_idx: int
    idx_ref: np.ndarray
    idx_target: np.ndarray
    deriv_order: int
    is_target: np.ndarray


class TrajVecIndexEntry(NamedTuple):
    ref_type: TrackingReferenceType
    ref_idx: int
    idx_ref: np.ndarray
    is_target: np.ndarray


@beartype
class TrackingReference:
    """Container for trajectory/path/signal references and their index maps into y, x, xdot, and p/v/a_ref_trj."""

    trj_ref_pack: list[Trajectory]
    pth_ref_pack: list[GeometricPath]
    sig_ref_pack: list[ReferenceSignal]
    idx_ref_to_y: list[RefIndexMapEntry]
    idx_ref_to_x: list[RefIndexMapEntry]
    idx_ref_to_xdot: list[RefIndexMapEntry]
    idx_ref_to_p_ref_traj: list[TrajVecIndexEntry]
    idx_ref_to_v_ref_trj: list[TrajVecIndexEntry]
    idx_ref_to_a_ref_traj: list[TrajVecIndexEntry]

    def __init__(
        self,
        trj_ref_pack: list[Trajectory] | None = None,
        pth_ref_pack: list[GeometricPath] | None = None,
        sig_ref_pack: list[ReferenceSignal] | None = None,
    ) -> None:
        self.trj_ref_pack = [] if trj_ref_pack is None else list(trj_ref_pack)
        self.pth_ref_pack = [] if pth_ref_pack is None else list(pth_ref_pack)
        self.sig_ref_pack = [] if sig_ref_pack is None else list(sig_ref_pack)
        self.idx_ref_to_y = []
        self.idx_ref_to_x = []
        self.idx_ref_to_xdot = []
        self.idx_ref_to_p_ref_traj = []
        self.idx_ref_to_v_ref_trj = []
        self.idx_ref_to_a_ref_traj = []

    def _validate_ref_item(self, ref_type: TrackingReferenceType, ref_idx: int) -> None:
        if ref_type == TrackingReferenceType.Trajectory:
            n = len(self.trj_ref_pack)
        elif ref_type == TrackingReferenceType.Path:
            n = len(self.pth_ref_pack)
        else:
            n = len(self.sig_ref_pack)
        if ref_idx < 0 or ref_idx >= n:
            raise IndexError(
                f"TrackingReference: ref_idx={ref_idx} out of range for {ref_type.value} pack of length {n}"
            )

    def _make_ref_entry(
        self,
        ref_type: TrackingReferenceType,
        ref_idx: int,
        idx_ref: np.ndarray,
        idx_target: np.ndarray,
        deriv_order: int,
        is_target: np.ndarray | None,
    ) -> RefIndexMapEntry:
        self._validate_ref_item(ref_type, ref_idx)
        ir = np.asarray(idx_ref, dtype=np.int64).reshape(-1)
        it = np.asarray(idx_target, dtype=np.int64).reshape(-1)
        if ir.size != it.size:
            raise ValueError(
                f"TrackingReference: idx_ref (len {ir.size}) and idx_target (len {it.size}) must have the same length"
            )
        tgt = np.ones(ir.size, dtype=bool) if is_target is None else np.asarray(is_target, dtype=bool).reshape(-1)
        if tgt.size != ir.size:
            raise ValueError(
                f"TrackingReference: is_target (len {tgt.size}) must match idx_ref (len {ir.size})"
            )
        return RefIndexMapEntry(
            ref_type=ref_type,
            ref_idx=ref_idx,
            idx_ref=ir,
            idx_target=it,
            deriv_order=deriv_order,
            is_target=tgt,
        )

    def _make_traj_vec_entry(
        self,
        ref_type: TrackingReferenceType,
        ref_idx: int,
        idx_ref: np.ndarray,
        is_target: np.ndarray | None,
    ) -> TrajVecIndexEntry:
        self._validate_ref_item(ref_type, ref_idx)
        if ref_type != TrackingReferenceType.Trajectory:
            raise NotImplementedError("TrackingReference: path and signal sections are not implemented yet")
        ir = np.asarray(idx_ref, dtype=np.int64).reshape(-1)
        tgt = np.ones(ir.size, dtype=bool) if is_target is None else np.asarray(is_target, dtype=bool).reshape(-1)
        if tgt.size != ir.size:
            raise ValueError(
                f"TrackingReference: is_target (len {tgt.size}) must match idx_ref (len {ir.size})"
            )
        return TrajVecIndexEntry(
            ref_type=ref_type,
            ref_idx=ref_idx,
            idx_ref=ir,
            is_target=tgt,
        )

    def add_idx_ref_to_y(
        self,
        ref_type: TrackingReferenceType,
        ref_idx: int,
        idx_ref: np.ndarray,
        idx_y: np.ndarray,
        deriv_order: int = 0,
        is_target: np.ndarray | None = None,
    ) -> None:
        self.idx_ref_to_y.append(
            self._make_ref_entry(ref_type, ref_idx, idx_ref, idx_y, deriv_order, is_target)
        )

    def add_idx_ref_to_x(
        self,
        ref_type: TrackingReferenceType,
        ref_idx: int,
        idx_ref: np.ndarray,
        idx_x: np.ndarray,
        deriv_order: int = 0,
        is_target: np.ndarray | None = None,
    ) -> None:
        self.idx_ref_to_x.append(
            self._make_ref_entry(ref_type, ref_idx, idx_ref, idx_x, deriv_order, is_target)
        )

    def add_idx_ref_to_xdot(
        self,
        ref_type: TrackingReferenceType,
        ref_idx: int,
        idx_ref: np.ndarray,
        idx_xdot: np.ndarray,
        deriv_order: int = 1,
        is_target: np.ndarray | None = None,
    ) -> None:
        self.idx_ref_to_xdot.append(
            self._make_ref_entry(ref_type, ref_idx, idx_ref, idx_xdot, deriv_order, is_target)
        )

    def add_idx_ref_to_p_ref_traj(
        self,
        ref_type: TrackingReferenceType,
        ref_idx: int,
        idx_ref: np.ndarray,
        is_target: np.ndarray | None = None,
    ) -> None:
        self.idx_ref_to_p_ref_traj.append(
            self._make_traj_vec_entry(ref_type, ref_idx, idx_ref, is_target)
        )

    def add_idx_ref_to_v_ref_trj(
        self,
        ref_type: TrackingReferenceType,
        ref_idx: int,
        idx_ref: np.ndarray,
        is_target: np.ndarray | None = None,
    ) -> None:
        self.idx_ref_to_v_ref_trj.append(
            self._make_traj_vec_entry(ref_type, ref_idx, idx_ref, is_target)
        )

    def add_idx_ref_to_a_ref_traj(
        self,
        ref_type: TrackingReferenceType,
        ref_idx: int,
        idx_ref: np.ndarray,
        is_target: np.ndarray | None = None,
    ) -> None:
        self.idx_ref_to_a_ref_traj.append(
            self._make_traj_vec_entry(ref_type, ref_idx, idx_ref, is_target)
        )

    def get_item(self, ref_type: TrackingReferenceType, ref_idx: int) -> Trajectory | GeometricPath | ReferenceSignal:
        self._validate_ref_item(ref_type, ref_idx)
        if ref_type == TrackingReferenceType.Trajectory:
            return self.trj_ref_pack[ref_idx]
        if ref_type == TrackingReferenceType.Path:
            return self.pth_ref_pack[ref_idx]
        return self.sig_ref_pack[ref_idx]

    def eval_item(
        self,
        ref_type: TrackingReferenceType,
        ref_idx: int,
        t: np.float64,
        deriv_order: int = 0,
    ) -> np.ndarray:
        item = self.get_item(ref_type, ref_idx)
        if ref_type == TrackingReferenceType.Path:
            raise NotImplementedError("TrackingReference: eval_item for Path is not implemented yet")
        if deriv_order == 0:
            return item.value(t)
        if deriv_order == 1:
            return item.deriv(t)
        if deriv_order == 2:
            return item.deriv2(t)
        raise ValueError(f"TrackingReference: unsupported deriv_order={deriv_order}")

    def _eval_traj_vec(
        self,
        t: np.float64,
        ref_idx: int,
        deriv_order: int,
        entries: list[TrajVecIndexEntry],
    ) -> np.ndarray:
        raw = self.eval_item(TrackingReferenceType.Trajectory, ref_idx, t, deriv_order=deriv_order)
        for entry in entries:
            if entry.ref_type == TrackingReferenceType.Trajectory and entry.ref_idx == ref_idx:
                return raw[entry.idx_ref]
        return raw

    def p_ref_trj(self, t: np.float64, ref_idx: int = 0) -> np.ndarray:
        return self._eval_traj_vec(t, ref_idx, 0, self.idx_ref_to_p_ref_traj)

    def v_ref_trj(self, t: np.float64, ref_idx: int = 0) -> np.ndarray:
        return self._eval_traj_vec(t, ref_idx, 1, self.idx_ref_to_v_ref_trj)

    def a_ref_trj(self, t: np.float64, ref_idx: int = 0) -> np.ndarray:
        return self._eval_traj_vec(t, ref_idx, 2, self.idx_ref_to_a_ref_traj)

    def primary_trajectory(self) -> Trajectory | None:
        if len(self.trj_ref_pack) > 0:
            return self.trj_ref_pack[0]
        return None

    def is_empty(self) -> bool:
        return (
            len(self.idx_ref_to_y) == 0
            and len(self.idx_ref_to_x) == 0
            and len(self.idx_ref_to_xdot) == 0
        )
