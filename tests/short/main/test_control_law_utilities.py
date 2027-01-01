"""Tests for rattlesnake.control_laws.control_law_utilities"""

import os
from unittest import mock

import pytest

from rattlesnake.control_laws.control_law_utilities import (
    load_control_module,
    parse_control_parameter_value,
    resolve_control_script,
)
from rattlesnake.user_interface import (
    random_vibration_sys_id_ui,
    sds_sys_id_ui,
    sine_sys_id_ui,
    transient_sys_id_ui,
)

MOVED_CONTROL_LAWS = [
    "random_vibration_sys_id_control_law",
    "sds_sys_id_control_law",
    "sine_sys_id_control_law",
    "transient_sys_id_control_law",
]


@pytest.mark.parametrize("name", MOVED_CONTROL_LAWS)
@pytest.mark.parametrize(
    "old_location",
    [
        "rattlesnake.environment.{}",
        "C:\\old_install\\rattlesnake\\environment\\{}.py",
        "/old_install/rattlesnake/environment/{}.py",
    ],
)
def test_resolve_control_script(name, old_location):
    """
    Verifies that old built-in control law locations redirect to an existing file.
    """
    resolved = resolve_control_script(old_location.format(name))

    if old_location.endswith(".py"):
        assert os.path.isfile(resolved)
        assert resolved.endswith(os.path.join("control_laws", f"{name}.py"))
    else:
        assert resolved == f"rattlesnake.control_laws.{name}"


@pytest.mark.parametrize(
    "control_script",
    ["my_package.control_laws", "C:\\laws\\sds_sys_id_control_law.py", ""],
)
def test_resolve_control_script_unchanged(control_script):
    """
    Verifies that user control law locations are not redirected.
    """
    assert resolve_control_script(control_script) == control_script


def test_resolve_control_script_existing_file(tmp_path):
    """
    Verifies that an old-style path is kept if the file still exists.
    """
    path = tmp_path / "rattlesnake" / "environment" / "sds_sys_id_control_law.py"
    path.parent.mkdir(parents=True)
    path.write_text("VALUE = 123\n", encoding="utf-8")

    assert resolve_control_script(str(path)) == str(path)


@pytest.mark.parametrize("name", MOVED_CONTROL_LAWS)
def test_load_control_module_old_location(name):
    """
    Verifies that a control law saved with its old module name still loads.
    """
    module = load_control_module(f"rattlesnake.environment.{name}")

    assert module.__name__ == f"rattlesnake.control_laws.{name}"


def test_load_control_module_file(tmp_path):
    """
    Verifies that a user control law file is loaded from its path.
    """
    path = tmp_path / "my_control_law.py"
    path.write_text("VALUE = 123\n", encoding="utf-8")

    assert load_control_module(str(path)).VALUE == 123


@pytest.mark.parametrize(
    "text, expected",
    [("yes", True), ("False", False), ("3", 3), ("0.5", 0.5), (" a ", "a"), (None, None)],
)
def test_parse_control_parameter_value(text, expected):
    """
    Verifies conversion of control parameter text to Python values.
    """
    value = parse_control_parameter_value(text)

    assert value == expected
    assert type(value) is type(expected)


@pytest.mark.parametrize(
    "ui_class, name, path_input",
    [
        (
            random_vibration_sys_id_ui.RandomVibrationUI,
            "random_vibration_sys_id_control_law",
            "control_script_file_path_input",
        ),
        (
            sds_sys_id_ui.SDSUI,
            "sds_sys_id_control_law",
            "control_script_file_path_input",
        ),
        (
            sine_sys_id_ui.SineUI,
            "sine_sys_id_control_law",
            "script_file_path_input",
        ),
        (
            transient_sys_id_ui.TransientUI,
            "transient_sys_id_control_law",
            "control_script_file_path_input",
        ),
    ],
)
def test_select_python_module_old_location(ui_class, name, path_input):
    """
    Verifies that each UI loads an old built-in location without opening a file
    dialog, and displays the new location.
    """
    ui = mock.MagicMock()
    ui.definition_widget.control_function_input.findText.return_value = -1
    ui.definition_widget.python_class_input.findText.return_value = -1

    with mock.patch(
        "qtpy.QtWidgets.QFileDialog.getOpenFileName", return_value=("", "")
    ) as dialog:
        ui_class.select_python_module(
            ui, None, filename=f"rattlesnake.environment.{name}"
        )

    dialog.assert_not_called()
    ui.display_error.assert_not_called()
    getattr(ui.definition_widget, path_input).setText.assert_called_once_with(
        f"rattlesnake.control_laws.{name}"
    )
