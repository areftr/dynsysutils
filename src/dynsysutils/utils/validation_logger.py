from __future__ import annotations

import numpy as np


class ValidationLogger:
    _first_errors_header_shown: bool = False

    N: int
    n: int
    tol: float
    name: str
    timespan: object
    target: str
    is_ref_stored: bool
    is_test_stored: bool
    is_err_stored: bool
    is_initiated: bool
    is_valid_: bool
    ref_arr: np.ndarray | None
    test_arr: np.ndarray | None
    err_arr: np.ndarray | None
    errn_arr: np.ndarray
    latest_ref: np.ndarray | None
    latest_test: np.ndarray | None
    latest_err: np.ndarray | None
    latest_errn: float
    has_data_updates: bool
    max_test_norm: float
    max_ref_norm: float

    def __init__(
        self,
        N: int,
        n: int,
        tol: float = 1e-7,
        name: str = "",
        timespan: object = None,
        target: str = "",
        is_ref_stored: bool = False,
        is_test_stored: bool = False,
        is_data_stored: bool = False,
        is_err_stored: bool = False,
    ) -> None:
        self.N = int(N)
        self.n = int(n)
        self.tol = float(tol)
        self.name = name
        self.timespan = timespan
        self.target = target
        if is_data_stored:
            is_ref_stored = True
            is_test_stored = True
        self.is_ref_stored = is_ref_stored
        self.is_test_stored = is_test_stored
        self.is_err_stored = is_err_stored
        self.is_initiated = False
        self.is_valid_ = True
        self.reset()

    @classmethod
    def begin_validation(cls) -> None:
        cls._first_errors_header_shown = False

    def reset(self) -> None:
        self.is_initiated = False
        self.is_valid_ = True
        if self.is_ref_stored:
            self.ref_arr = np.zeros((self.N, self.n))
        else:
            self.ref_arr = None
        if self.is_test_stored:
            self.test_arr = np.zeros((self.N, self.n))
        else:
            self.test_arr = None
        if self.is_err_stored:
            self.err_arr = np.zeros((self.N, self.n))
        else:
            self.err_arr = None
        self.errn_arr = np.zeros(self.N)
        self.latest_ref = None
        self.latest_test = None
        self.latest_err = None
        self.latest_errn = 0.0
        self.has_data_updates = False
        self.max_test_norm = 0.0
        self.max_ref_norm = 0.0

    @property
    def is_valid(self) -> bool:
        return self.is_valid_

    def is_trivial_zero_match(self) -> bool:
        if float(self.errn_arr.sum()) != 0.0:
            return False
        if not self.has_data_updates:
            return False
        return self.max_test_norm == 0.0 and self.max_ref_norm == 0.0

    def update_data(self, ref: object, test: object, i_step: int, time: float | None = None) -> None:
        ref_arr = np.asarray(ref, dtype=float).reshape(self.n)
        test_arr = np.asarray(test, dtype=float).reshape(self.n)
        i = int(i_step) - 1
        if self.is_ref_stored:
            self.ref_arr[i, :] = ref_arr
        if self.is_test_stored:
            self.test_arr[i, :] = test_arr
        self.latest_ref = ref_arr
        self.latest_test = test_arr
        self.has_data_updates = True
        test_norm = float(np.linalg.norm(test_arr))
        ref_norm = float(np.linalg.norm(ref_arr))
        if test_norm > self.max_test_norm:
            self.max_test_norm = test_norm
        if ref_norm > self.max_ref_norm:
            self.max_ref_norm = ref_norm
        self.update_err(test_arr - ref_arr, i_step, time)

    def update_err(self, err: object, i_step: int, time: float | None = None) -> None:
        err_arr = np.asarray(err, dtype=float).reshape(self.n)
        i = int(i_step) - 1
        self.is_initiated = True
        if time is None and self.timespan is not None:
            time = self.timespan[i]
        errn = float(np.linalg.norm(err_arr))
        if errn > self.tol and self.is_valid_:
            if not ValidationLogger._first_errors_header_shown:
                width = 38
                border = "*" * (width + 2)
                title = "First step of errors"
                pad = width - len(title)
                left = pad // 2
                right = pad - left
                print()
                print(border)
                print("*" + " " * width + "*")
                print("*" + " " * left + title + " " * right + "*")
                print("*" + " " * width + "*")
                print(border)
                ValidationLogger._first_errors_header_shown = True
            target_name = self.target
            print(
                f"(step {int(i_step)}, t={time}) invalid error for {self.name} = {errn:g}  ({target_name})."
            )
            self.is_valid_ = False
        self.latest_err = err_arr
        self.errn_arr[i] = errn
        self.latest_errn = errn
        if self.is_err_stored:
            self.err_arr[i, :] = err_arr


class ValidationLog:
    targets: list[str]
    tol: float
    _loggers: dict[str, dict[str, dict[int, ValidationLogger]]]

    def __init__(
        self,
        tol: float = 1e-7,
        targets: list[str] | None = None,
    ) -> None:
        self.tol = float(tol)
        self.targets = list(targets) if targets is not None else []
        self._loggers = {}

    def __bool__(self) -> bool:
        return bool(self._loggers)

    def __contains__(self, target: object) -> bool:
        return target in self._loggers

    def __getitem__(self, target: str) -> dict[str, dict[int, ValidationLogger]]:
        return self._loggers[target]

    def begin_validation(self) -> None:
        ValidationLogger.begin_validation()
        width = 28
        border = "*" * (width + 2)
        title = "Starting validation ..."
        pad = width - len(title)
        left = max(pad // 2, 0)
        right = max(width - len(title) - left, 0)
        print()
        print(border)
        print("*" + " " * left + title + " " * right + "*")
        print(border)
        print()

    def create_logger(
        self,
        target: str,
        name: str,
        dim: int | list[int] | tuple[int, ...],
        timespan: object,
        tol: float | None = None,
        is_data_stored: bool = False,
    ) -> ValidationLogger:
        if tol is None:
            tol = self.tol
        if isinstance(dim, (list, tuple)) and len(dim) == 2:
            n, i = int(dim[0]), int(dim[1])
            logger_name = f"{name}{i}"
            key = i
        else:
            n = int(dim)
            key = 1
            logger_name = name
        if target not in self._loggers:
            self._loggers[target] = {}
        if name not in self._loggers[target]:
            self._loggers[target][name] = {}
        logger = ValidationLogger(
            len(timespan),
            n,
            tol=float(tol),
            name=logger_name,
            timespan=timespan,
            target=target,
            is_ref_stored=is_data_stored,
            is_test_stored=is_data_stored,
            is_data_stored=is_data_stored,
        )
        self._loggers[target][name][key] = logger
        if target not in self.targets:
            self.targets.append(target)
        return logger

    def all_valid(self) -> bool:
        for target_loggers in self._loggers.values():
            for name_loggers in target_loggers.values():
                for logger in name_loggers.values():
                    if not logger.is_valid:
                        return False
        return True

    def show(self, target_list: list[str] | None = None) -> None:
        if not self._loggers:
            print("No validation has been performed yet!")
            return

        if target_list is None:
            show_targets = list(self.targets)
        else:
            show_targets = list(target_list)
            for target in show_targets:
                if target not in self.targets:
                    raise ValueError(
                        f"target {target!r} is not in stored targets {self.targets}"
                    )

        width = 38
        border = "*" * (width + 2)
        title = "Validation Results"
        pad = width - len(title)
        left = pad // 2
        right = pad - left
        print()
        print(border)
        print("*" + " " * width + "*")
        print("*" + " " * left + title + " " * right + "*")
        print("*" + " " * width + "*")
        print(border)

        for target in show_targets:
            if target not in self._loggers:
                continue
            target_loggers = self._loggers[target]
            print(f"{target}:")
            for name_loggers in target_loggers.values():
                for logger in name_loggers.values():
                    if logger.is_initiated:
                        if logger.is_valid:
                            if logger.is_trivial_zero_match():
                                print(f"    {logger.name} is valid (caution: exact zero).")
                            else:
                                print(f"    {logger.name} is valid.")
                        else:
                            errn = float(logger.errn_arr.max())
                            print(
                                f"    !!!!    {logger.name} is INVALID with error norm={errn:g}."
                            )
                    else:
                        print(f"[{logger.name} is not evaluated.]")
