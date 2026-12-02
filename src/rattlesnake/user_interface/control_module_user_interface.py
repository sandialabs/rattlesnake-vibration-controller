# -*- coding: utf-8 -*-
"""
Dialog for selecting a control law from a Python module and setting its parameters.

The dialog is environment agnostic.  An environment UI opens it with the
arguments its control law functions must accept and the base class of its
class-based control laws, and gets back a ControlParameters object.  The
environment UI stores that object and places it in its metadata; it never
needs to hold widgets for the control law itself.

A control law's extra parameters are its keyword-only arguments (those after
"*" in a function, or in a class's __init__).  The dialog builds an input
widget for each one from its type hint, and the environment passes the values
to the control law as keyword arguments.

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
from enum import Enum
from typing import Iterable, Literal, get_args, get_origin

from qtpy import QtGui, QtWidgets, uic

from rattlesnake.control_laws.control_law_utilities import (
    ControlLawArgument,
    ControlLawDefinition,
    ControlParameters,
    find_control_laws,
    load_control_module,
)
from rattlesnake.user_interface.ui_utilities import ScientificDoubleSpinBox
from rattlesnake.utilities import DIRECTORY

# QDoubleSpinBox rounds its value to this many decimals; use the maximum Qt
# allows so small values such as rcond=1e-15 are kept
MAXIMUM_SPIN_BOX_DECIMALS = 323


# region Parameter widgets
def create_widget_for_argument(argument: ControlLawArgument) -> QtWidgets.QWidget:
    """Builds an input widget for a control law argument from its type hint"""
    annotation = argument.annotation
    default = argument.default
    if annotation is bool:
        widget = QtWidgets.QCheckBox()
        if argument.has_default:
            widget.setChecked(default)
    elif annotation is int:
        widget = QtWidgets.QSpinBox()
        widget.setRange(-1000000000, 1000000000)
        if argument.has_default:
            widget.setValue(default)
    elif annotation is float:
        widget = ScientificDoubleSpinBox()
        widget.setDecimals(MAXIMUM_SPIN_BOX_DECIMALS)
        if argument.has_default:
            widget.setValue(default)
    elif annotation is str:
        widget = QtWidgets.QLineEdit()
        if argument.has_default:
            widget.setText(default)
    elif get_origin(annotation) is Literal:
        widget = QtWidgets.QComboBox()
        for value in get_args(annotation):
            widget.addItem(str(value), value)
        if argument.has_default:
            widget.setCurrentIndex(max(widget.findData(default), 0))
    elif inspect.isclass(annotation) and issubclass(annotation, Enum):
        widget = QtWidgets.QComboBox()
        for member in annotation:
            widget.addItem(member.name, member)
        if argument.has_default:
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
    if isinstance(widget, QtWidgets.QLineEdit):
        return widget.text()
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
    elif isinstance(widget, QtWidgets.QLineEdit):
        widget.setText(str(value))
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


# endregion


# region Dialog
class ControlModuleDialog(QtWidgets.QDialog):
    """Dialog for choosing a control law and its parameters"""

    @staticmethod
    def select_control_law(
        required_function_arguments: Iterable[str],
        control_class_base: type,
        current_control_parameters: ControlParameters | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> tuple[bool, ControlParameters | None]:
        """Brings up the control law dialog box

        Parameters
        ----------
        required_function_arguments : Iterable[str]
            Arguments the environment passes to every control law function.
            Only functions accepting all of them are listed.
        control_class_base : type
            Base class of the environment's class-based control laws.
        current_control_parameters : ControlParameters, optional
            The current selection, used to fill the dialog when it opens.
        parent : QWidget, optional
            A parent widget to the dialog box.

        Returns
        -------
        result : bool
            True if the dialog box was accepted, False if not.
        control_parameters : ControlParameters or None
            The selected control law and its parameter values, or None if no
            control law is selected.
        """
        dialog = ControlModuleDialog(
            parent,
            required_function_arguments,
            control_class_base,
            current_control_parameters,
        )
        result = dialog.exec_() == QtWidgets.QDialog.Accepted
        return result, dialog.control_parameters()

    def __init__(
        self,
        parent: QtWidgets.QWidget | None,
        required_function_arguments: Iterable[str],
        control_class_base: type,
        current_control_parameters: ControlParameters | None = None,
    ):
        """Creates the dialog from the control law selector UI file

        Parameters are the same as for select_control_law.
        """
        super().__init__(parent)
        control_law_selector_ui_path = os.path.join(
            DIRECTORY, "user_interface", "ui_files", "control_law_selector.ui"
        )
        uic.loadUi(control_law_selector_ui_path, self)
        self.setWindowTitle("Control Law Selector")

        self.required_function_arguments = tuple(required_function_arguments)
        self.control_class_base = control_class_base
        self.control_script: str | None = None
        self.control_laws: list[ControlLawDefinition] = []
        self.parameter_widgets: dict[str, QtWidgets.QWidget] = {}

        self.control_function_model = QtGui.QStandardItemModel(self)
        self.control_function_list.setModel(self.control_function_model)
        self.control_function_list.setSelectionMode(
            QtWidgets.QAbstractItemView.SingleSelection
        )
        self.control_function_list.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )

        self.connect_callbacks()

        if (
            current_control_parameters is not None
            and current_control_parameters.control_script
        ):
            self.set_control_parameters(current_control_parameters)
        self.update_ok_button()

    def connect_callbacks(self):
        """Connects callback functions to the dialog widgets"""
        self.control_script_load_file_button.clicked.connect(self.import_control_script)
        self.control_function_list.selectionModel().currentChanged.connect(
            self.update_parameter_widgets
        )
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)

    # Script loading
    def import_control_script(self):
        """Asks the user for a Python file and lists the control laws in it"""
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Python Module", filter="Python Modules (*.py)"
        )
        if filename:
            self.load_control_script(filename)

    def load_control_script(self, control_script: str) -> bool:
        """Loads a control script and lists the valid control laws found in it

        On failure an error is shown and the previous list is kept.

        Parameters
        ----------
        control_script : str
            Path to a .py file or an importable module name.

        Returns
        -------
        bool
            True if the script was loaded and contains at least one control law.
        """
        try:
            control_laws = find_control_laws(
                load_control_module(control_script),
                self.required_function_arguments,
                self.control_class_base,
            )
        except Exception as error:  # pylint: disable=broad-exception-caught
            QtWidgets.QMessageBox.critical(
                self, "Could not load control script", f"{control_script}\n\n{error}"
            )
            return False
        if not control_laws:
            QtWidgets.QMessageBox.critical(
                self,
                "No control laws found",
                f"{control_script} does not contain a {self.control_class_base.__name__} "
                "subclass, an interactive control law class, or a function accepting "
                "the arguments this environment requires:\n\n"
                f"{', '.join(self.required_function_arguments)}",
            )
            return False

        self.control_script = control_script
        self.control_laws = control_laws
        self.setWindowTitle(f"Control Law Selector - {control_script}")
        self.control_function_model.clear()
        for control_law in control_laws:
            item = QtGui.QStandardItem(control_law.name)
            item.setToolTip(control_law.docstring)
            self.control_function_model.appendRow(item)
        self.select_control_law_by_name(control_laws[0].name)
        return True

    # Control law selection
    def select_control_law_by_name(self, name: str) -> bool:
        """Selects a control law in the list, returning False if it is not found"""
        matches = self.control_function_model.findItems(name)
        if not matches:
            return False
        self.control_function_list.setCurrentIndex(matches[0].index())
        return True

    @property
    def selected_control_law(self) -> ControlLawDefinition | None:
        """The definition of the currently selected control law"""
        index = self.control_function_list.currentIndex()
        if index.isValid() and 0 <= index.row() < len(self.control_laws):
            return self.control_laws[index.row()]
        return None

    # Parameter widgets
    def update_parameter_widgets(self):
        """Rebuilds the parameter widgets for the selected control law"""
        layout = self.control_parameters_widget_layout
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                # Detach immediately.  deleteLater alone is not enough: when the
                # dialog is opened from a button in the main window, the deletion
                # waits for the main event loop, which does not run while exec_()
                # is open, so the old widgets would stay drawn in the dialog.
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
        self.parameter_widgets.clear()

        control_law = self.selected_control_law
        if control_law is not None:
            for argument in control_law.extra_arguments:
                widget = create_widget_for_argument(argument)
                layout.addRow(f"{argument.name}:", widget)
                self.parameter_widgets[argument.name] = widget
        self.update_ok_button()

    def set_parameter_values(self, values: dict | None):
        """Fills the parameter widgets, warning about values that could not be applied"""
        problems = []
        for name, value in (values or {}).items():
            widget = self.parameter_widgets.get(name)
            if widget is None:
                problems.append(f"{name}: not a parameter of this control law")
                continue
            try:
                set_widget_value(widget, value)
            except (TypeError, ValueError) as error:
                problems.append(f"{name}: {error}")
        if problems:
            QtWidgets.QMessageBox.warning(
                self,
                "Some parameters were not restored",
                "These parameters could not be applied and were left at their "
                "defaults:\n\n" + "\n".join(problems),
            )

    # ControlParameters conversion
    def set_control_parameters(self, control_parameters: ControlParameters):
        """Fills the dialog from an existing ControlParameters object"""
        if not self.load_control_script(control_parameters.control_script):
            return
        if control_parameters.control_object and not self.select_control_law_by_name(
            control_parameters.control_object
        ):
            QtWidgets.QMessageBox.warning(
                self,
                "Control law not found",
                f"{control_parameters.control_object} was not found in "
                f"{control_parameters.control_script}.",
            )
            return
        self.set_parameter_values(control_parameters.control_parameters)

    def control_parameters(self) -> ControlParameters | None:
        """Builds a ControlParameters object from the current selection"""
        control_law = self.selected_control_law
        if control_law is None:
            return None
        return ControlParameters(
            control_script=self.control_script,
            control_object=control_law.name,
            control_type=control_law.control_type,
            control_parameters={
                name: get_widget_value(widget)
                for name, widget in self.parameter_widgets.items()
            },
        )

    def update_ok_button(self):
        """Only allows the dialog to be accepted once a control law is selected"""
        self.buttonBox.button(QtWidgets.QDialogButtonBox.Ok).setEnabled(
            self.selected_control_law is not None
        )


# endregion
