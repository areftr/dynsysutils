from beartype import beartype

from dynsysutils.controller.by_feature.observer.observer import ObserverController
from dynsysutils.controller.by_objective.tracker.tracker import TrackerController


@beartype
class TrackerObserverController(TrackerController, ObserverController):
    """Mixed controller combining trajectory tracking and state observation."""

    pass
