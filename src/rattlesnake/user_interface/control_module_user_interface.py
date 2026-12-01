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

from qtpy import QtGui, QtWidgets, uic

from rattlesnake.control_laws.abstract_control_law import (
    CONTROL_CLASS_ARGUMENTS,
    ENVIRONMENT_TYPE_ARGUMENT,
    AbstractControlClass,
)
from rattlesnake.control_laws.control_law_utilities import (
    ControlLawType,
    ControlParameters,
    get_control_law_environment_type,
    get_control_law_type,
    load_control_module,
)
from rattlesnake.environment.environment_utilities import EnvironmentType
from rattlesnake.user_interface.ui_utilities import ScientificDoubleSpinBox
from rattlesnake.utilities import DIRECTORY

# Extra argument the environment passes to interactive control law classes
INTERACTIVE_CLASS_ARGUMENTS = frozenset({"gui_update_queue"})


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
        if name in required_arguments:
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


def _control_law_parameters(obj, function_arguments, environment_type):
    """Returns the signature parameters and required arguments of a possible control law

    Returns None if obj cannot be used as a control law for environment_type.
    """
    if inspect.isfunction(obj) and not inspect.isgeneratorfunction(obj):
        parameters = inspect.signature(obj).parameters
        required_arguments = set(function_arguments)
    elif (
        inspect.isclass(obj)
        and issubclass(obj, AbstractControlClass)
        and not inspect.isabstract(obj)
    ):
        declared_type = get_control_law_environment_type(obj)
        if declared_type is None:
            return None
        if environment_type is not None and declared_type != environment_type:
            return None
        parameters = inspect.signature(obj).parameters
        required_arguments = set(CONTROL_CLASS_ARGUMENTS) | {ENVIRONMENT_TYPE_ARGUMENT}
        if get_control_law_type(obj) == ControlLawType.INTERACTIVE_CLASS:
            required_arguments |= INTERACTIVE_CLASS_ARGUMENTS
    else:
        return None
    if not required_arguments.issubset(parameters):
        return None
    return parameters, required_arguments


def find_control_laws(
    module,
    function_arguments: Iterable[str],
    environment_type: EnvironmentType | None = None,
) -> list[ControlLawDefinition]:
    """Finds the functions and classes in a module that can be used as control laws

    Parameters
    ----------
    module : module
        The loaded Python module to search.
    function_arguments : Iterable[str]
        Arguments the environment passes to every control law function.  A
        function must accept all of them to be listed.
    environment_type : EnvironmentType, optional
        Only list control law classes declared for this environment.  If
        None, classes for any environment are listed.

    Returns
    -------
    list[ControlLawDefinition]
        The valid control laws, in the order inspect.getmembers returns them.

    Notes
    -----
    Classes are listed if they derive from AbstractControlClass, are not
    abstract, accept the arguments the environment passes, and declare their
    environment with the default value of an environment_type argument.
    """
    control_laws = []
    for name, obj in inspect.getmembers(module):
        found = _control_law_parameters(obj, function_arguments, environment_type)
        if found is None:
            continue
        parameters, required_arguments = found
        extra_arguments = _extra_arguments(parameters, required_arguments)
        if extra_arguments is None:
            continue
        control_laws.append(
            ControlLawDefinition(
                name,
                get_control_law_type(obj),
                extra_arguments,
                inspect.getdoc(obj) or "",
            )
        )
    return control_laws


def default_control_parameters(
    control_script: str,
    control_object: str | None,
    function_arguments: Iterable[str],
    environment_type: EnvironmentType | None = None,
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
    function_arguments : Iterable[str]
        Arguments every control law function for the environment must accept.
    environment_type : EnvironmentType, optional
        Only consider control law classes declared for this environment.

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
        load_control_module(control_script), function_arguments, environment_type
    )
    if not control_laws:
        raise ValueError(f"No valid control laws found in {control_script}")
    control_law = next(
        (law for law in control_laws if law.name == control_object), control_laws[0]
    )
    parameters = {
        argument.name: argument.default
        for argument in control_law.extra_arguments
        if argument.default is not inspect.Parameter.empty
    }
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

    @staticmethod
    def select_control_law(
        function_arguments: Iterable[str],
        environment_type: EnvironmentType,
        current_control_parameters: ControlParameters | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> tuple[bool, ControlParameters | None]:
        """Brings up the control law dialog box

        Parameters
        ----------
        function_arguments : Iterable[str]
            Arguments the environment passes to every control law function.
            Only functions accepting all of them are listed, and these
            arguments are not shown as parameters.
        environment_type : EnvironmentType
            The environment the control law is for.  Only control law classes
            declared for this environment are listed.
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
            parent, function_arguments, environment_type, current_control_parameters
        )
        result = dialog.exec_() == QtWidgets.QDialog.Accepted
        return result, dialog.control_parameters()

    def __init__(
        self,
        parent: QtWidgets.QWidget | None,
        function_arguments: Iterable[str],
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

        self.function_arguments = frozenset(function_arguments)
        self.environment_type = environment_type
        self.control_script: str | None = None
        self.control_laws: list[ControlLawDefinition] = []
        self.parameter_widgets: dict[str, QtWidgets.QWidget] = {}

        self.control_function_model = QtGui.QStandardItemModel(self)
        self.control_function_list.setModel(self.control_function_model)
        self.control_function_list.setSelectionMode(
            QtWidgets.QAbstractItemView.SingleSelection
        )
        self.control_function_list.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)

        self.connect_callbacks()

        if current_control_parameters is not None and current_control_parameters.control_script:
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
                self.function_arguments,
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
                f"{self.environment_type.name.title()} environment.\n\n"
                f"Functions must accept these arguments:\n"
                f"{', '.join(sorted(self.function_arguments))}\n\n"
                f"Classes must derive from AbstractControlClass, accept "
                f"{', '.join(sorted(CONTROL_CLASS_ARGUMENTS))}, and declare "
                f"environment_type: EnvironmentType = "
                f"EnvironmentType.{self.environment_type.name} in their __init__.",
            )
            return False

        self.control_script = control_script
        self.control_laws = control_laws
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
            if item.widget() is not None:
                item.widget().deleteLater()
        self.parameter_widgets.clear()

        control_law = self.selected_control_law
        if control_law is not None:
            for argument in control_law.extra_arguments:
                widget = create_widget_for_type(argument.annotation, argument.default)
                layout.addRow(f"{argument.name}:", widget)
                self.parameter_widgets[argument.name] = widget
        self.update_ok_button()

    def set_parameter_values(self, values: dict | None):
        """Fills the parameter widgets, warning about values that could not be applied"""
        problems = []
        for name, value in (values or {}).items():
            widget = self.parameter_widgets.get(name)
            if widget is None:
                # Older profiles store an empty "extra_parameters" entry; there is nothing to restore
                if value not in ("", None):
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
                name: get_widget_value(widget) for name, widget in self.parameter_widgets.items()
            },
        )

    def update_ok_button(self):
        """Only allows the dialog to be accepted once a control law is selected"""
        self.buttonBox.button(QtWidgets.QDialogButtonBox.Ok).setEnabled(
            self.selected_control_law is not None
        )
