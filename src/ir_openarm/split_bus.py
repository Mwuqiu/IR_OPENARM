"""One arm whose motors sit on several USB-CAN adapters, presented as one bus.

Each call is routed to the adapter that owns that motor ID; everything else
(models, limits, enable bookkeeping, disable-on-exit) stays in OpenArmBus.
"""
from contextlib import ExitStack


class SplitBus:
    def __init__(self, parts):
        """parts: [(OpenArmBus, motor_ids)]; every motor ID belongs to exactly one part."""
        self.parts = [(bus, frozenset(ids)) for bus, ids in parts]
        owners = {}
        for bus, ids in self.parts:
            if not ids:
                raise ValueError('分路总线的电机ID列表为空')
            for motor_id in ids:
                if motor_id in owners:
                    raise ValueError(f'电机 ID {motor_id} 被分配到多个适配器')
                owners[motor_id] = bus
        self._owners = owners
        self._stack = None

    def _bus(self, motor_id):
        try:
            return self._owners[motor_id]
        except KeyError:
            raise ValueError(f'电机 ID {motor_id} 未分配到任何适配器') from None

    def __enter__(self):
        with ExitStack() as stack:
            for bus, _ in self.parts:
                stack.enter_context(bus)
            self._stack = stack.pop_all()
        return self

    def __exit__(self, exc_type, exc, traceback):
        # ExitStack closes every part even when one of them raises.
        return self._stack.__exit__(exc_type, exc, traceback)

    @property
    def known(self):
        return {i: v for bus, ids in self.parts for i, v in bus.known.items() if i in ids}

    @property
    def controller(self):
        return self.parts[0][0].controller   # only used for the shared model limit table

    @property
    def inventory(self):
        return self.parts[0][0].inventory

    @property
    def status_poll_interval_s(self):
        return self.parts[0][0].status_poll_interval_s

    @status_poll_interval_s.setter
    def status_poll_interval_s(self, value):
        for bus, _ in self.parts:
            bus.status_poll_interval_s = value

    def _motor(self, motor_id):
        return self._bus(motor_id)._motor(motor_id)

    def status(self, motor_id, *args, **kwargs):
        return self._bus(motor_id).status(motor_id, *args, **kwargs)

    def inspect(self, motor_id):
        return self._bus(motor_id).inspect(motor_id)

    def poll(self, motor_id, *args, **kwargs):
        return self._bus(motor_id).poll(motor_id, *args, **kwargs)

    def read_param(self, motor_id, *args, **kwargs):
        return self._bus(motor_id).read_param(motor_id, *args, **kwargs)

    def require_model(self, motor_id):
        return self._bus(motor_id).require_model(motor_id)

    def verify_model_limits(self, motor_id):
        return self._bus(motor_id).verify_model_limits(motor_id)

    def enable(self, motor_id):
        return self._bus(motor_id).enable(motor_id)

    def disable(self, motor_id):
        return self._bus(motor_id).disable(motor_id)

    def set_zero(self, motor_id):
        return self._bus(motor_id).set_zero(motor_id)

    def control_mit(self, motor_id, *args, **kwargs):
        return self._bus(motor_id).control_mit(motor_id, *args, **kwargs)

    def read_watchdog(self, motor_id):
        return self._bus(motor_id).read_watchdog(motor_id)

    def configure_watchdog(self, motor_id, value):
        return self._bus(motor_id).configure_watchdog(motor_id, value)
