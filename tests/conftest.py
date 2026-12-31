"""Shared pytest configuration for the Rattlesnake test suite."""

import gc
import os

import pytest

# Widget tests need a QApplication. CI runners (and most containers) have no
# display, so default Qt to the offscreen platform. ``setdefault`` lets a
# developer override it locally, e.g. ``QT_QPA_PLATFORM=xcb`` to watch widgets.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Imported after the environment setup above, before any Qt import can happen.
from rattlesnake.engine import RattlesnakeController  # pylint: disable=wrong-import-position


def _controllers_needing_shutdown() -> list[RattlesnakeController]:
    """Find controllers that are still alive and have not been shut down.

    Returns
    -------
    list[RattlesnakeController]
        Controllers whose ``atexit`` or ``__del__`` shutdown is still pending.
    """
    gc.collect()
    return [
        obj
        for obj in gc.get_objects()
        # ``type`` rather than ``isinstance``: ``MagicMock(spec=...)`` passes
        # ``isinstance`` but is not a controller.
        if issubclass(type(obj), RattlesnakeController)
        and obj._init_complete  # pylint: disable=protected-access
        and not obj._shutdown_complete  # pylint: disable=protected-access
    ]


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Fail the run if a test left a ``RattlesnakeController`` running.

    Each such controller runs ``shutdown`` at interpreter exit, which takes at
    least ``CLOSE_TIMEOUT`` (5 s). Leaked fixture controllers once added about
    15 minutes to the end of every run.

    Parameters
    ----------
    session : pytest.Session
        The finished session; its ``exitstatus`` is set to failed on a leak.
    exitstatus : int
        Exit status pytest would otherwise return.
    """
    del exitstatus  # required by the hook signature
    leaked = _controllers_needing_shutdown()
    if not leaked:
        return
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    message = (
        f"{len(leaked)} RattlesnakeController(s) were never shut down. Each "
        "adds >= 5 s at interpreter exit. Call shutdown() (or use a `with` "
        "block), or for controllers built with mocked processes call "
        "test_rattlesnake.release_mock_controller()."
    )
    if reporter is not None:
        reporter.write_sep("=", "controller leak check failed", red=True)
        reporter.write_line(message)
    session.exitstatus = pytest.ExitCode.TESTS_FAILED
