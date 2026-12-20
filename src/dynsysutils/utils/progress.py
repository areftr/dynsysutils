import html
import sys
import threading
import time
from typing import Any


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython

        ip = get_ipython()
        if ip is None:
            return False
        return ip.__class__.__name__ == "ZMQInteractiveShell"
    except Exception:
        return False


class SuiteProgressReporter:
    """Dynamic progress bar for ScenarioSuite.run() supporting both terminal and Jupyter notebooks."""

    def __init__(
        self,
        scenario_cases: list[tuple[str, int]],
        bar_width: int = 20,
        refresh_sec: float = 0.5,
    ) -> None:
        self._names = [name for name, _ in scenario_cases]
        self._totals = {name: max(1, int(n)) for name, n in scenario_cases}
        self._done = {name: 0 for name, _ in scenario_cases}
        self._elapsed = {name: 0.0 for name, _ in scenario_cases}
        self._active_name: str | None = None
        self._active_case: str | None = None
        self._active_t0: float | None = None
        self._bar_width = int(bar_width)
        self._refresh_sec = float(refresh_sec)
        self._is_nb = _in_notebook()
        self._is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
        self._display_handle: Any = None
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def _format_bar(self, done: int, total: int) -> str:
        frac = max(0.0, min(1.0, float(done) / float(total)))
        filled = int(round(frac * self._bar_width))
        return "#" * filled + "-" * (self._bar_width - filled)

    def _format_line(self, idx: int, name: str, now: float) -> str:
        n_scen = len(self._names)
        done = self._done[name]
        tot = self._totals[name]
        sec = self._elapsed[name]
        if self._active_name == name and self._active_t0 is not None:
            sec += now - self._active_t0
        bar = self._format_bar(done, tot)
        if self._active_name == name and self._active_case is not None:
            case_txt = f"[case {min(done + 1, tot)}/{tot}: {self._active_case}]"
        else:
            case_txt = f"[case {done}/{tot}]"
        return f"scenario {idx}/{n_scen}: [{bar}] {name} {case_txt} ({sec:.1f}s)"

    def _render_locked(self, final: bool = False) -> None:
        now = time.perf_counter()
        if self._is_nb:
            from IPython.display import HTML, display

            lines = [self._format_line(i + 1, nm, now) for i, nm in enumerate(self._names)]
            body = "<pre style='margin:0;font-family:monospace;line-height:1.35;'>" + html.escape("\n".join(lines)) + "</pre>"
            if self._display_handle is None:
                self._display_handle = display(HTML(body), display_id=True)
            else:
                self._display_handle.update(HTML(body))
            return

        if self._active_name is not None:
            idx = self._names.index(self._active_name) + 1
            line = self._format_line(idx, self._active_name, now)
            if self._is_tty:
                sys.stdout.write("\r\033[K" + line)
                if final:
                    sys.stdout.write("\n")
                sys.stdout.flush()
            elif final:
                sys.stdout.write(line + "\n")
                sys.stdout.flush()

    def _ticker(self) -> None:
        while not self._stop_evt.wait(self._refresh_sec):
            with self._lock:
                if self._active_name is not None:
                    self._render_locked(final=False)

    def start(self) -> None:
        if len(self._names) == 0:
            return
        with self._lock:
            if self._is_nb:
                self._render_locked(final=False)
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._ticker, daemon=True)
        self._thread.start()

    def start_case(self, scenario_name: str, case_name: str) -> None:
        with self._lock:
            self._active_name = scenario_name
            self._active_case = case_name
            self._active_t0 = time.perf_counter()
            self._render_locked(final=False)

    def finish_case(self, scenario_name: str) -> None:
        with self._lock:
            now = time.perf_counter()
            if self._active_name == scenario_name and self._active_t0 is not None:
                self._elapsed[scenario_name] += now - self._active_t0
            self._done[scenario_name] = min(self._totals[scenario_name], self._done[scenario_name] + 1)
            self._active_case = None
            self._active_t0 = None
            is_scen_done = self._done[scenario_name] >= self._totals[scenario_name]
            self._render_locked(final=is_scen_done)
            if is_scen_done:
                self._active_name = None

    def close(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        with self._lock:
            self._active_case = None
            self._active_t0 = None
            if self._is_nb:
                self._render_locked(final=True)
            elif self._is_tty and self._active_name is not None:
                sys.stdout.write("\n")
                sys.stdout.flush()
            self._active_name = None
