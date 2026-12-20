from __future__ import annotations

import numpy as np

from dynsysutils.datalib.runrec import RunRec
from dynsysutils.physeng.physeng import PhysicalEngine


class PhysEngRosApi:
    engine: PhysicalEngine
    node: object
    node_name: str
    _pub_active: object
    _srv_reset: object
    _srv_run: object
    _srv_pause: object
    _srv_stop: object
    _srv_shutdown: object
    t0_cmd: np.float64

    def __init__(self, engine: PhysicalEngine, node_name: str) -> None:
        import rclpy
        from std_msgs.msg import Bool
        from std_srvs.srv import Trigger

        if not rclpy.ok():
            rclpy.init()
        self.engine = engine
        self.node_name = node_name
        self.t0_cmd = np.float64(0.0)
        self.node = rclpy.create_node(node_name)
        self._pub_active = self.node.create_publisher(Bool, f"/{node_name}/active", 10)
        self._srv_reset = self.node.create_service(
            Trigger, f"/{node_name}/reset", self._on_reset,
        )
        self._srv_run = self.node.create_service(
            Trigger, f"/{node_name}/run", self._on_run,
        )
        self._srv_pause = self.node.create_service(
            Trigger, f"/{node_name}/pause", self._on_pause,
        )
        self._srv_stop = self.node.create_service(
            Trigger, f"/{node_name}/stop", self._on_stop,
        )
        self._srv_shutdown = self.node.create_service(
            Trigger, f"/{node_name}/shutdown", self._on_shutdown,
        )
        self._publish_active(True)
        print(f"[PhysEngRosApi] node={node_name} active=True")

    def _publish_active(self, active: bool) -> None:
        from std_msgs.msg import Bool

        msg = Bool()
        msg.data = active
        self._pub_active.publish(msg)

    def _on_reset(self, request, response):
        self.engine.reset(self.t0_cmd)
        response.success = True
        response.message = "reset"
        return response

    def _on_run(self, request, response):
        self.engine.run()
        response.success = True
        response.message = "run"
        return response

    def _on_pause(self, request, response):
        self.engine.pause()
        response.success = True
        response.message = "pause"
        return response

    def _on_stop(self, request, response):
        self.engine.stop()
        response.success = True
        response.message = "stop"
        return response

    def _on_shutdown(self, request, response):
        self.engine.stop()
        self._publish_active(False)
        response.success = True
        response.message = "shutdown"
        return response

    def shutdown(self) -> None:
        self._publish_active(False)
        self.node.destroy_node()
        print("[PhysEngRosApi] shutdown")


class PhysEngRosClient:
    api: PhysEngRosApi
    node: object
    _cli_reset: object
    _cli_run: object
    _cli_pause: object
    _cli_stop: object
    _cli_shutdown: object

    def __init__(self, api: PhysEngRosApi, node_name: str = "physeng_client") -> None:
        import rclpy
        from std_srvs.srv import Trigger

        if not rclpy.ok():
            rclpy.init()
        self.api = api
        eng_node = api.node_name
        self.node = rclpy.create_node(node_name)
        self._cli_reset = self.node.create_client(Trigger, f"/{eng_node}/reset")
        self._cli_run = self.node.create_client(Trigger, f"/{eng_node}/run")
        self._cli_pause = self.node.create_client(Trigger, f"/{eng_node}/pause")
        self._cli_stop = self.node.create_client(Trigger, f"/{eng_node}/stop")
        self._cli_shutdown = self.node.create_client(Trigger, f"/{eng_node}/shutdown")
        print(f"[PhysEngRosClient] node={node_name} eng={eng_node}")

    def _call(self, client: object) -> None:
        import rclpy
        from std_srvs.srv import Trigger

        while not client.wait_for_service(timeout_sec=0.1):
            rclpy.spin_once(self.api.node, timeout_sec=0.0)
        future = client.call_async(Trigger.Request())
        while not future.done():
            rclpy.spin_once(self.api.node, timeout_sec=0.0)
            rclpy.spin_once(self.node, timeout_sec=0.0)
        result = future.result()
        if result is None or result.success is False:
            raise RuntimeError("physeng ros service failed")

    def reset(self, t0: np.float64 = np.float64(0.0)) -> None:
        self.api.t0_cmd = np.float64(t0)
        self._call(self._cli_reset)

    def run(self) -> None:
        self._call(self._cli_run)

    def pause(self) -> None:
        self._call(self._cli_pause)

    def stop(self) -> None:
        self._call(self._cli_stop)

    def shutdown(self) -> None:
        self._call(self._cli_shutdown)

    def get_recorder(self) -> RunRec:
        recorder = self.api.engine.recorder
        return recorder

    def destroy(self) -> None:
        self.node.destroy_node()
