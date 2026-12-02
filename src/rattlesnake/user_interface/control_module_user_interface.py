# -*- coding: utf-8 -*-
"""
Dialog for selecting a control law from a Python module and setting its parameters.

The dialog is environment agnostic.  An environment UI opens it with its
EnvironmentType, the arguments its control law functions must accept, and the
base class of its class-based control laws, and gets back a ControlParameters
object.  The dialog lists the control laws found in Rattlesnake's control law
package and in packages registered under the "rattlesnake.control_laws" entry
point group.  The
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
    discover_control_laws,
    find_control_laws,
    load_control_module,
)
from rattlesnake.environment.environment_utilities import EnvironmentType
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
    """Dialog for choosing a control law and its parameters

    When it opens, the dialog lists every control law available to the
    environment: those in Rattlesnake's control law package and in any package
    registered under the "rattlesnake.control_laws" entry point group.
    Control laws in other files can be added with the Import Control Script
    button.
    """

    @staticmethod
    def select_control_law(
        required_function_arguments: Iterable[str],
        control_class_base: type,
        environment_type: EnvironmentType,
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
        environment_type : EnvironmentType
            The environment; only control law classes declared for it are listed.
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
            environment_type,
            current_control_parameters,
        )
        result = dialog.exec_() == QtWidgets.QDialog.Accepted
        return result, dialog.control_parameters()

    def __init__(
        self,
        parent: QtWidgets.QWidget | None,
        required_function_arguments: Iterable[str],
        control_class_base: type,
        environment_type: EnvironmentType,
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
        self.environment_type = environment_type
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
        self.load_available_control_laws()

        if (
            current_control_parameters is not None
            and current_control_parameters.control_script
        ):
            self.set_control_parameters(current_control_parameters)
        elif self.control_laws:
            self.select_listed_control_law(self.control_laws[0])
        self.update_ok_button()

    def connect_callbacks(self):
        """Connects callback functions to the dialog widgets"""
        self.control_script_load_file_button.clicked.connect(self.import_control_script)
        self.control_function_list.selectionModel().currentChanged.connect(
            self.update_parameter_widgets
        )
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)

    # Control law list
    def load_available_control_laws(self):
        """Lists the built-in and plugin control laws for the environment

        Modules that fail to import are skipped and reported in a warning.
        """
        control_laws, problems = discover_control_laws(
            self.required_function_arguments, self.control_class_base, self.environment_type
        )
        self.control_laws = control_laws
        self.refresh_control_law_list()
        if problems:
            QtWidgets.QMessageBox.warning(
                self,
                "Some control law modules could not be loaded",
                "These modules were skipped:\n\n" + "\n".join(problems),
            )

    def refresh_control_law_list(self):
        """Rebuilds the list from self.control_laws

        A control law name used by more than one module is shown with its
        module name so the entries can be told apart.
        """
        counts = {}
        for control_law in self.control_laws:
            counts[control_law.name] = counts.get(control_law.name, 0) + 1
        self.control_function_model.clear()
        for control_law in self.control_laws:
            label = control_law.name
            if counts[control_law.name] > 1:
                label = f"{control_law.name} ({os.path.basename(control_law.control_script)})"
            item = QtGui.QStandardItem(label)
            tooltip = f"From {control_law.control_script}"
            if control_law.docstring:
                tooltip = f"{control_law.docstring}\n\n{tooltip}"
            item.setToolTip(tooltip)
            self.control_function_model.appendRow(item)

    # Script loading
    def import_control_script(self):
        """Asks the user for a Python file and adds the control laws in it"""
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Python Module", filter="Python Modules (*.py)"
        )
        if filename:
            self.load_control_script(filename)

    def load_control_script(self, control_script: str) -> bool:
        """Adds the control laws in a script to the list and selects the first one

        If the script is already listed, its control laws are refreshed.  On
        failure an error is shown and the list is unchanged.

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
                self.environment_type,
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
                f"{control_script} does not contain a control law for the "
                f"{self.environment_type.name.title()} environment.  Control law "
                f"classes must derive from {self.control_class_base.__name__} (or be "
                "interactive control law classes) and give their __init__ a "
                "keyword-only environment_type argument defaulting to "
                f"EnvironmentType.{self.environment_type.name}.  Control law "
                "functions must accept these arguments:\n\n"
                f"{', '.join(self.required_function_arguments)}",
            )
            return False

        # Record the script as given (a file path or module name) so the
        # selection can be loaded again later
        for control_law in control_laws:
            control_law.control_script = control_script
        self.control_laws = [
            control_law
            for control_law in self.control_laws
            if control_law.control_script != control_script
        ] + control_laws
        self.refresh_control_law_list()
        self.select_listed_control_law(control_laws[0])
        return True

    # Control law selection
    def find_listed_control_law(
        self, control_script: str, name: str
    ) -> ControlLawDefinition | None:
        """Returns the listed control law with the given script and name"""
        for control_law in self.control_laws:
            if control_law.control_script == control_script and control_law.name == name:
                return control_law
        return None

    def select_listed_control_law(self, control_law: ControlLawDefinition) -> bool:
        """Selects a listed control law, returning False if it is not listed"""
        for row, listed in enumerate(self.control_laws):
            if listed is control_law:
                self.control_function_list.setCurrentIndex(
                    self.control_function_model.index(row, 0)
                )
                return True
        return False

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
        """Selects the control law in an existing ControlParameters object and
        fills in its parameter values

        If its script is not already listed (for example, an imported file),
        the script is loaded and its control laws are added.
        """
        script = control_parameters.control_script
        if not any(law.control_script == script for law in self.control_laws):
            if not self.load_control_script(script):
                return
        control_law = self.find_listed_control_law(
            script, control_parameters.control_object
        )
        if control_law is None:
            QtWidgets.QMessageBox.warning(
                self,
                "Control law not found",
                f"{control_parameters.control_object} was not found in {script}.",
            )
            return
        self.select_listed_control_law(control_law)
        self.set_parameter_values(control_parameters.control_parameters)

    def control_parameters(self) -> ControlParameters | None:
        """Builds a ControlParameters object from the current selection"""
        control_law = self.selected_control_law
        if control_law is None:
            return None
        return ControlParameters(
            control_script=control_law.control_script,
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
