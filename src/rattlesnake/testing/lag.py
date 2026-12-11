"""
Simulates a slow computer so that race conditions show up on a fast one.

Two kinds of lag are applied, because they expose different bugs:

* CPU lag: Rattlesnake is pinned to a few cores, which it shares with "burner"
  processes. Everything (numerics, GUI, file writing) slows down.
* Message lag: random delays are added to process startup, to queue delivery and
  to command handling. This reorders events between processes in ways that are
  legal but that a fast computer almost never produces.

Processes are spawned, so patches made in the main process do not exist in its
children. ``LaggyProcess`` therefore replaces ``multiprocessing.Process`` and
installs the patches inside each child (and, recursively, its children).
"""

import contextlib
import ctypes
import dataclasses
import multiprocessing as mp
import multiprocessing.queues as mpqueue
import os
import random
import sys
import time
import warnings
from unittest import mock

from rattlesnake.utilities import VerboseMessageQueue


# region Settings
@dataclasses.dataclass(frozen=True)
class LagSettings:
    """Describes how slow the simulated computer is. The defaults add no lag.

    All delays are in seconds and, other than ``stall_time``, are the maximum of
    a uniform random delay.

    Parameters
    ----------
    cpu_cores : int or None
        Number of logical cores Rattlesnake may use. None leaves all available.
    cpu_load : float
        Fraction (0 to 1) of time that a competing process tries to keep each of
        those cores busy. Requires ``cpu_cores``, so that the rest of the
        computer stays usable.
    startup_lag : float
        Delay before each process starts running.
    queue_lag : float
        Delay between a message being put on a multiprocessing queue and it being
        visible to the receiver. Applied one message at a time, so a queue that
        is written to faster than this will back up. Has no effect on the
        in-memory queues used when ``threaded=True``.
    message_lag : float
        Delay between a process receiving a command and acting on it. Processes
        that loop by sending themselves a command (e.g. acquisition) are delayed
        every loop.
    stall_probability : float
        Chance (0 to 1) that handling a command also freezes for ``stall_time``.
    stall_time : float
        Duration of a stall.
    seed : int or None
        Makes each process draw the same sequence of delays every run. This makes
        failures more repeatable but not deterministic, since the operating
        system still schedules the processes.
    """

    cpu_cores: int | None = None
    cpu_load: float = 0.0
    startup_lag: float = 0.0
    queue_lag: float = 0.0
    message_lag: float = 0.0
    stall_probability: float = 0.0
    stall_time: float = 0.0
    seed: int | None = None

    def __post_init__(self):
        if self.cpu_cores is not None and self.cpu_cores < 1:
            raise ValueError("cpu_cores must be at least 1")
        for name in ("cpu_load", "stall_probability"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        for name in ("startup_lag", "queue_lag", "message_lag", "stall_time"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")
        if self.cpu_load and self.cpu_cores is None:
            raise ValueError("cpu_load requires cpu_cores to be set")


LAG_PRESETS = {
    "mild": LagSettings(
        cpu_cores=4,
        cpu_load=0.25,
        startup_lag=0.5,
        queue_lag=0.005,
        message_lag=0.01,
    ),
    "moderate": LagSettings(
        cpu_cores=2,
        cpu_load=0.5,
        startup_lag=2.0,
        queue_lag=0.02,
        message_lag=0.05,
        stall_probability=0.002,
        stall_time=0.5,
    ),
    "severe": LagSettings(
        cpu_cores=1,
        cpu_load=0.75,
        startup_lag=5.0,
        queue_lag=0.05,
        message_lag=0.2,
        stall_probability=0.01,
        stall_time=2.0,
    ),
}


# endregion


# region Message lag
_active_settings: LagSettings | None = None  # Lag installed in this process


def _make_rng(settings):
    """Creates a random generator that, if seeded, is unique to this process"""
    if settings.seed is None:
        return random.Random()
    return random.Random(f"{settings.seed} {mp.current_process().name}")


class LaggyProcess(mp.Process):
    """A ``multiprocessing.Process`` that simulates lag in the child process"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lag_settings = _active_settings

    def run(self):
        settings = self._lag_settings
        if settings is None:
            super().run()
            return
        with _patch_messages(settings):
            time.sleep(_make_rng(settings).uniform(0, settings.startup_lag))
            super().run()


@contextlib.contextmanager
def _patch_messages(settings):
    """Adds message lag to the current process and the processes it starts"""
    global _active_settings

    rng = _make_rng(settings)
    original_get = VerboseMessageQueue.get
    original_put = mpqueue.Queue.put

    def laggy_get(self, task_name, *args, **kwargs):
        message = original_get(self, task_name, *args, **kwargs)
        if task_name != "Flush":  # Flushed messages are discarded, not handled
            delay = rng.uniform(0, settings.message_lag)
            if rng.random() < settings.stall_probability:
                delay += settings.stall_time
            time.sleep(delay)
        return message

    def laggy_put(self, obj, *args, **kwargs):
        # The first put starts a feeder thread, which keeps whatever _send_bytes
        # is at that point. Sleeping there rather than here means that put()
        # still returns before the message can be seen, as on a real slow
        # computer. Strings only go to the log file queue, which is left alone so
        # that the log stays useful and does not hold up shutdown.
        if settings.queue_lag and self._thread is None and not isinstance(obj, str):
            original_send = self._writer.send_bytes

            def laggy_send(data):
                time.sleep(rng.uniform(0, settings.queue_lag))
                original_send(data)

            self._send_bytes = laggy_send
        return original_put(self, obj, *args, **kwargs)

    with (
        mock.patch.object(mp, "Process", LaggyProcess),
        mock.patch.object(VerboseMessageQueue, "get", laggy_get),
        mock.patch.object(mpqueue.Queue, "put", laggy_put),
    ):
        previous_settings, _active_settings = _active_settings, settings
        try:
            yield
        finally:
            _active_settings = previous_settings


# endregion


# region CPU lag
def _get_affinity():
    """Returns the set of logical cores that this process may run on"""
    if sys.platform != "win32":
        return os.sched_getaffinity(0)
    kernel32 = _kernel32()
    process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel32.GetProcessAffinityMask(
        kernel32.GetCurrentProcess(),
        ctypes.byref(process_mask),
        ctypes.byref(system_mask),
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return {i for i in range(64) if process_mask.value >> i & 1}


def _set_affinity(cores):
    """Sets the logical cores that this process, and its new children, may run on"""
    if sys.platform != "win32":
        os.sched_setaffinity(0, cores)
        return
    kernel32 = _kernel32()
    if not kernel32.SetProcessAffinityMask(
        kernel32.GetCurrentProcess(), sum(1 << i for i in cores)
    ):
        raise ctypes.WinError(ctypes.get_last_error())


def _kernel32():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.GetProcessAffinityMask.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    return kernel32


def _burn_cpu(load, period=0.02):
    """Keeps a core busy for the fraction ``load`` of every period"""
    parent = mp.parent_process()
    # If the parent is killed it can't stop this process, so check that it's there
    while parent.is_alive():
        end_time = time.perf_counter() + load * period
        while time.perf_counter() < end_time:
            pass
        time.sleep((1 - load) * period)


@contextlib.contextmanager
def _limit_cpu(settings):
    """Limits the current process, and the processes it starts, to a few busy cores"""
    if settings.cpu_cores is None:
        yield
        return
    if sys.platform != "win32" and not hasattr(os, "sched_setaffinity"):
        warnings.warn("CPU lag is not supported on this platform, so it is skipped")
        yield
        return

    original_cores = _get_affinity()
    cores = set(sorted(original_cores)[: settings.cpu_cores])
    # New processes should also size their math thread pools to the limited cores
    thread_variables = dict.fromkeys(
        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"),
        str(len(cores)),
    )
    burners = []
    try:
        _set_affinity(cores)
        with mock.patch.dict(os.environ, thread_variables):
            if settings.cpu_load:
                for _ in cores:
                    burner = mp.Process(
                        target=_burn_cpu, args=(settings.cpu_load,), daemon=True
                    )
                    burner.start()
                    burners.append(burner)
            yield
    finally:
        for burner in burners:
            burner.terminate()
            burner.join()
        _set_affinity(original_cores)


# endregion


# region Public
@contextlib.contextmanager
def simulate_lag(lag="moderate"):
    """
    Context manager that makes Rattlesnake run as if it were on a slow computer.

    The RattlesnakeController must be both created and shut down inside of the
    context, since lag is added to processes as they are started.

    Only use this with virtual hardware. Lag can starve the output of a real
    system, which could send unexpected signals to a shaker.

    Parameters
    ----------
    lag : str or LagSettings
        Name of one of the ``LAG_PRESETS`` ("mild", "moderate" or "severe") or
        custom settings.

    Examples
    --------
    >>> with simulate_lag("severe"):
    ...     with test_example_rattlesnake_object(
    ...         hardware_type=HardwareType.SDYNPY_SYSTEM
    ...     ) as rattlesnake:
    ...         ...
    """
    settings = LAG_PRESETS[lag] if isinstance(lag, str) else lag
    if _active_settings is not None:
        raise RuntimeError("simulate_lag cannot be nested")

    with _limit_cpu(settings), _patch_messages(settings):
        print(f"Simulating lag: {settings}")
        yield settings


# endregion
