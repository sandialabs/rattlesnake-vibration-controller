from unittest import mock

import pytest
from qtpy import QtCore

import rattlesnake.main as rattlesnake_main
from rattlesnake.engine import RattlesnakeController
from rattlesnake.main import launch_rattlesnake_ui, main
from rattlesnake.testing.mock_utilities import instantiate_with_mocks
from rattlesnake.user_interface.user_interface import RattlesnakeAppHandle


# region Fixtures
@pytest.fixture
def app_handle():
    """
    Patch ``build_rattlesnake_app`` to return a real ``RattlesnakeAppHandle``
    around mocks.
    """
    handle = instantiate_with_mocks(
        RattlesnakeAppHandle, rattlesnake=mock.Mock(spec=RattlesnakeController)
    )
    with mock.patch("rattlesnake.main.build_rattlesnake_app", return_value=handle):
        yield handle


# endregion


# region Tests
def test_launch_rattlesnake_ui(app_handle):
    """
    Verifies that the user interface is built for the given controller, shown,
    executed, and then shut down along with the controller, in that order.
    """
    # Attach the mocks to one parent to record the order of calls across them
    calls = mock.Mock()
    calls.attach_mock(rattlesnake_main.build_rattlesnake_app, "build")
    calls.attach_mock(app_handle.rattlesnake_ui, "ui")
    calls.attach_mock(app_handle.app, "app")
    calls.attach_mock(app_handle.rattlesnake, "rattlesnake")

    launch_rattlesnake_ui(app_handle.rattlesnake)

    assert calls.mock_calls == [
        mock.call.build(app_handle.rattlesnake),
        mock.call.ui.show(),
        mock.call.app.exec_(),
        mock.call.ui.shutdown(),
        mock.call.rattlesnake.shutdown(),
    ]


def test_launch_rattlesnake_ui_shuts_down_on_error(app_handle):
    """
    Verifies that an error while running the user interface still shuts
    everything down and is passed on to the caller.
    """
    app_handle.app.exec_.side_effect = RuntimeError("failed")

    with pytest.raises(RuntimeError, match="failed"):
        launch_rattlesnake_ui(app_handle.rattlesnake)

    app_handle.rattlesnake_ui.shutdown.assert_called_once_with()
    app_handle.rattlesnake.shutdown.assert_called_once_with()


@mock.patch("rattlesnake.main.launch_rattlesnake_ui")
@mock.patch("rattlesnake.main.RattlesnakeController")
def test_main(mock_controller, mock_launch, capsys):
    """
    Verifies that the entry point prints a loading message and launches the
    user interface with a single default controller.
    """
    main()

    assert capsys.readouterr().out == "Loading Rattlesnake...\n"
    mock_controller.assert_called_once_with()
    mock_launch.assert_called_once_with(mock_controller.return_value)


@mock.patch("rattlesnake.main.launch_rattlesnake_ui")
@mock.patch(
    "rattlesnake.main.RattlesnakeController", side_effect=RuntimeError("failed")
)
def test_main_controller_error(mock_controller, mock_launch):
    """
    Verifies that no user interface is launched if the controller cannot be
    created.
    """
    with pytest.raises(RuntimeError, match="failed"):
        main()

    mock_controller.assert_called_once_with()
    mock_launch.assert_not_called()


# endregion
