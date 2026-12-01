"""
Dialog for selecting a control law from a Python module and setting its parameters.

The dialog is environment agnostic.  An environment UI opens it with the
arguments its control laws must accept, and gets back a ControlParameters
object (or None if the user cancels).  The environment UI stores that object
and places it in its metadata; it never needs to hold widgets for the control
law itself.

Rattlesnake Vibration Control Software
Copyright (C) 2021  National Technology & Engineering Solutions of Sandia, LLC
(NTESS). Under the terms of Contract DE-NA0003525 with NTESS, the U.S.
Government retains certain rights in this software.

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import inspect
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Literal, get_args, get_origin

from qtpy import QtWidgets, uic

from rattlesnake.control_laws.control_law_utilities import (
    ControlLawType,
    ControlParameters,
    load_control_module,
)
from rattlesnake.user_interface.ui_utilities import ScientificDoubleSpinBox
from rattlesnake.utilities import DIRECTORY

# Arguments supplied by the environment at runtime that are never shown as parameters
RUNTIME_ARGUMENTS = frozenset({"self", "environment_name", "gui_update_queue"})

# Key used for the free-text parameters of control laws that declare no typed extras
LEGACY_PARAMETERS_KEY = "extra_parameters"


# region Control law discovery
@dataclass
class ControlLawArgument:
    """An extra argument of a control law that the user can set"""

    name: str
    annotation: Any
    default: Any = inspect.Parameter.empty


@dataclass
class ControlLawDefinition:
    """A control law found in a module"""

    name: str
    control_type: ControlLawType
    extra_arguments: list[ControlLawArgument] = field(default_factory=list)
    docstring: str = ""


def valid_annotation(annotation) -> bool:
    """Returns True if a widget can be built for the given type annotation"""
    if annotation in (int, float, str, bool):
        return True
    if get_origin(annotation) is Literal:
        return True
    return inspect.isclass(annotation) and issubclass(annotation, Enum)


def _extra_arguments(parameters, required_arguments) -> list[ControlLawArgument] | None:
    """Collects the user-settable arguments from a signature's parameters

    Returns None if the signature has an argument that can be neither supplied
    by the environment nor set by the user, so the control law cannot be called.
    """
    extra_arguments = []
    for name, parameter in parameters.items():
        if name in required_arguments or name in RUNTIME_ARGUMENTS:
            continue
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            if parameter.annotation is inspect.Parameter.empty or not valid_annotation(
                parameter.annotation
            ):
                if parameter.default is inspect.Parameter.empty:
                    return None
                continue
            extra_arguments.append(
                ControlLawArgument(name, parameter.annotation, parameter.default)
            )
        elif (
            parameter.kind == inspect.Parameter.POSITIONAL_ONLY
            and parameter.default is inspect.Parameter.empty
        ):
            return None
    return extra_arguments


def control_law_type(obj, interactive_base_class=None) -> ControlLawType:
    """Determines what kind of control law an object is"""
    if inspect.isclass(obj):
        if interactive_base_class is not None and issubclass(obj, interactive_base_class):
            return ControlLawType.INTERACTIVE_CLASS
        return ControlLawType.CLASS
    return ControlLawType.FUNCTION


def find_control_laws(
    module, required_arguments: Iterable[str], interactive_base_class=None
) -> list[ControlLawDefinition]:
    """Finds the functions and classes in a module that can be used as control laws

    Parameters
    ----------
    module : module
        The loaded Python module to search.
    required_arguments : Iterable[str]
        Arguments that the environment passes to every control law.  A function
        or class __init__ must accept all of them to be considered valid.
    interactive_base_class : type, optional
        Base class marking a class-based control law as interactive.

    Returns
    -------
    list[ControlLawDefinition]
        The valid control laws, in the order inspect.getmembers returns them.
    """
    required_arguments = set(required_arguments)
    control_laws = []
    for name, obj in inspect.getmembers(module):
        if inspect.isfunction(obj) and not inspect.isgeneratorfunction(obj):
            parameters = inspect.signature(obj).parameters
        elif inspect.isclass(obj):
            if not callable(getattr(obj, "control", None)):
                continue
            if not callable(getattr(obj, "system_id_update", None)):
                continue
            try:
                parameters = {
                    k: v
                    for cls in obj.mro()
                    for k, v in inspect.signature(cls.__init__).parameters.items()
                }
            except (TypeError, ValueError):
                continue
        else:
            continue
        if not required_arguments.issubset(parameters):
            continue
        extra_arguments = _extra_arguments(parameters, required_arguments)
        if extra_arguments is None:
            continue
        control_laws.append(
            ControlLawDefinition(
                name,
                control_law_type(obj, interactive_base_class),
                extra_arguments,
                inspect.getdoc(obj) or "",
            )
        )
    return control_laws


def default_control_parameters(
    control_script: str,
    control_object: str | None,
    required_arguments: Iterable[str],
    interactive_base_class=None,
) -> ControlParameters:
    """Builds ControlParameters for a control law using its default argument values

    This gives an environment a valid starting selection without showing the dialog.

    Parameters
    ----------
    control_script : str
        Path to a .py file or an importable module name.
    control_object : str or None
        Name of the control law to use.  If None, or not found in the script,
        the first valid control law is used.
    required_arguments : Iterable[str]
        Arguments every control law for the environment must accept.
    interactive_base_class : type, optional
        Base class marking a class-based control law as interactive.

    Returns
    -------
    ControlParameters
        The selected control law with its default parameter values.  Arguments
        with no default are left out.

    Raises
    ------
    ValueError
        If the script contains no valid control laws.
    """
    control_laws = find_control_laws(
        load_control_module(control_script), required_arguments, interactive_base_class
    )
    if not control_laws:
        raise ValueError(f"No valid control laws found in {control_script}")
    control_law = next(
        (law for law in control_laws if law.name == control_object), control_laws[0]
    )
    if control_law.extra_arguments:
        parameters = {
            argument.name: argument.default
            for argument in control_law.extra_arguments
            if argument.default is not inspect.Parameter.empty
        }
    else:
        parameters = {LEGACY_PARAMETERS_KEY: ""}
    return ControlParameters(control_script, control_law.name, control_law.control_type, parameters)


# region Parameter widgets
def create_widget_for_type(annotation, default=inspect.Parameter.empty) -> QtWidgets.QWidget:
    """Builds an input widget for a control law argument"""
    has_default = default is not inspect.Parameter.empty
    if annotation is bool:
        widget = QtWidgets.QCheckBox()
        if has_default:
            widget.setChecked(default)
    elif annotation is int:
        widget = QtWidgets.QSpinBox()
        widget.setRange(-1000000, 1000000)
        if has_default:
            widget.setValue(default)
    elif annotation is float:
        widget = ScientificDoubleSpinBox()
        if has_default:
            widget.setValue(default)
    elif annotation is str:
        widget = QtWidgets.QTextEdit()
        widget.setAcceptRichText(False)
        widget.setMaximumHeight(80)
        if has_default:
            widget.setPlainText(default)
    elif get_origin(annotation) is Literal:
        widget = QtWidgets.QComboBox()
        for value in get_args(annotation):
            widget.addItem(str(value), value)
        if has_default:
            widget.setCurrentIndex(max(widget.findData(default), 0))
    elif inspect.isclass(annotation) and issubclass(annotation, Enum):
        widget = QtWidgets.QComboBox()
        for member in annotation:
            widget.addItem(member.name, member)
        if has_default:
            widget.setCurrentIndex(max(widget.findData(default), 0))
    else:
        raise ValueError(f"Unsupported argument type: {annotation}")
    return widget


def get_widget_value(widget: QtWidgets.QWidget):
    """Reads the value from a parameter widget"""
    if isinstance(widget, QtWidgets.QCheckBox):
        return widget.isChecked()
    if isinstance(widget, (QtWidgets.QSpinBox, QtWidgets.QDoubleSpinBox)):
        return widget.value()
    if isinstance(widget, QtWidgets.QTextEdit):
        return widget.toPlainText()
    if isinstance(widget, QtWidgets.QComboBox):
        return widget.currentData()
    raise ValueError(f"Unsupported widget type: {type(widget)}")


def set_widget_value(widget: QtWidgets.QWidget, value):
    """Writes a value into a parameter widget"""
    if isinstance(widget, QtWidgets.QCheckBox):
        widget.setChecked(bool(value))
    elif isinstance(widget, QtWidgets.QSpinBox):
        widget.setValue(int(value))
    elif isinstance(widget, QtWidgets.QDoubleSpinBox):
        widget.setValue(float(value))
    elif isinstance(widget, QtWidgets.QTextEdit):
        widget.setPlainText(str(value))
    elif isinstance(widget, QtWidgets.QComboBox):
        index = widget.findData(value)
        if index < 0 and isinstance(value, (Enum, str)):
            # Enum options are listed by name.  Match on the name because a
            # reloaded script defines a new Enum class whose members do not
            # compare equal to the old ones, and saved files may store the name.
            index = widget.findText(value.name if isinstance(value, Enum) else value)
        if index < 0:
            raise ValueError(f"{value!r} is not one of the available options")
        widget.setCurrentIndex(index)
    else:
        raise ValueError(f"Unsupported widget type: {type(widget)}")


# region Dialog
class ControlModuleDialog(QtWidgets.QDialog):
    """Dialog for choosing a control law and its parameters"""

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        """Creates the dialog from the control law selector UI file

        Parameters
        ----------
        parent : QWidget or None
            Parent of the dialog.
        """
        super().__init__(parent)
        control_law_selector_ui_path = os.path.join(
            DIRECTORY, "user_interface", "ui_files", "control_law_selector.ui"
        )
        uic.loadUi(control_law_selector_ui_path, self)
