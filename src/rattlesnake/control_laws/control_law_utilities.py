# -*- coding: utf-8 -*-
"""
Shared utilities for Rattlesnake control laws.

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

import importlib
import importlib.metadata
import inspect
import os
import pkgutil
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Literal, get_origin

from rattlesnake.control_laws.abstract_control_law import AbstractControlClass
from rattlesnake.control_laws.abstract_interactive_control_law import (
    AbstractControlLawComputation,
)
from rattlesnake.environment.environment_utilities import EnvironmentType
from rattlesnake.utilities import RattlesnakeError, load_python_module

# Package holding Rattlesnake's built-in control laws.  It is always searched.
BUILT_IN_CONTROL_LAW_PACKAGE = "rattlesnake.control_laws"

# Entry point group other packages use to provide control laws.  A plugin
# declares its control law module or package in its pyproject.toml:
#
#     [project.entry-points."rattlesnake.control_laws"]
#     my_plugin = "my_plugin.control_laws"
#
# Every module in a listed package is searched.
CONTROL_LAW_ENTRY_POINT_GROUP = "rattlesnake.control_laws"

# Keyword-only __init__ argument whose default declares the environment a
# control law class is written for.  It is not shown as a parameter.
ENVIRONMENT_TYPE_ARGUMENT = "environment_type"

# Arguments a control law function declares to receive time data.  Each is
# passed the frames received since the previous call, stacked as
# (frames, channels, samples), or None if there were none.
TIME_DATA_ARGUMENTS = ("response_time_data", "reference_time_data")


class ControlLawType(Enum):
    """Enumeration containing acceptable types of objects to use for a control law"""

    FUNCTION = 0
    CLASS = 1
    INTERACTIVE_CLASS = 2


# region Control law discovery
@dataclass
class ControlLawArgument:
    """An extra argument of a control law that the user can set

    Extra arguments are the keyword-only arguments (those after "*") of a
    control law function, or of a control law class's __init__.  The
    environment passes their values to the control law as keyword arguments.
    """

    name: str
    annotation: Any
    default: Any = inspect.Parameter.empty

    @property
    def has_default(self) -> bool:
        """True if the argument has a default value"""
        return self.default is not inspect.Parameter.empty


@dataclass
class ControlLawDefinition:
    """A control law found in a module"""

    name: str
    control_type: ControlLawType
    extra_arguments: list[ControlLawArgument] = field(default_factory=list)
    accepts_any_keyword: bool = False
    docstring: str = ""
    control_script: str | None = None


def valid_annotation(annotation) -> bool:
    """Returns True if a parameter widget can be built for a type annotation

    Supported annotations are int, float, str, bool, typing.Literal, and Enum
    subclasses.
    """
    if annotation in (int, float, str, bool):
        return True
    if get_origin(annotation) is Literal:
        return True
    return inspect.isclass(annotation) and issubclass(annotation, Enum)


def _signature_parameters(control_law) -> dict[str, inspect.Parameter]:
    """Returns the parameters of a control law function, or the combined
    __init__ parameters of a control law class and its base classes

    For classes, the most derived definition of a parameter name is kept.
    """
    if not inspect.isclass(control_law):
        return dict(inspect.signature(control_law).parameters)
    parameters = {}
    for cls in control_law.mro():
        if cls is object or "__init__" not in cls.__dict__:
            continue
        for name, parameter in inspect.signature(cls.__init__).parameters.items():
            parameters.setdefault(name, parameter)
    return parameters


def get_control_law_arguments(control_law) -> tuple[list[ControlLawArgument], bool]:
    """Collects the extra arguments a control law declares

    Parameters
    ----------
    control_law : function or class
        The control law.

    Returns
    -------
    extra_arguments : list[ControlLawArgument]
        The keyword-only arguments with a supported type annotation, in
        declaration order.
    accepts_any_keyword : bool
        True if the function (or the most derived __init__) takes **kwargs
        that are not forwarded to a base class, so unknown parameters cannot
        be rejected.

    Raises
    ------
    ValueError
        If a keyword-only argument has no default and an annotation that a
        widget cannot be built for, so the control law could never be called.
    """
    extra_arguments = []
    for name, parameter in _signature_parameters(control_law).items():
        if parameter.kind != inspect.Parameter.KEYWORD_ONLY:
            continue
        if name == ENVIRONMENT_TYPE_ARGUMENT:
            continue  # Declared by the control law class, not set by the user
        if valid_annotation(parameter.annotation):
            extra_arguments.append(
                ControlLawArgument(name, parameter.annotation, parameter.default)
            )
        elif parameter.default is inspect.Parameter.empty:
            raise ValueError(
                f"Keyword-only argument {name} of {control_law.__name__} has no "
                "default and an unsupported type annotation "
                f"({parameter.annotation}); use int, float, str, bool, Literal, "
                "or an Enum"
            )
    if inspect.isclass(control_law):
        # Classes pass **kwargs on to their base class, which takes none
        accepts_any_keyword = False
    else:
        accepts_any_keyword = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in inspect.signature(control_law).parameters.values()
        )
    return extra_arguments, accepts_any_keyword


def get_control_law_environment_type(control_law) -> EnvironmentType | None:
    """Returns the environment a control law class declares it is written for

    A control law class declares its environment with the default value of the
    environment_type keyword-only argument of its __init__, for example
    "environment_type: EnvironmentType = EnvironmentType.RANDOM".

    Parameters
    ----------
    control_law : class
        A control law class.

    Returns
    -------
    EnvironmentType or None
        The declared environment, or None if the class does not declare one
        or control_law is not a class.
    """
    if not inspect.isclass(control_law):
        return None
    try:
        parameter = _signature_parameters(control_law).get(ENVIRONMENT_TYPE_ARGUMENT)
    except (TypeError, ValueError):
        return None
    if parameter is None or not isinstance(parameter.default, EnvironmentType):
        return None
    return parameter.default


def _function_accepts(function, required_arguments) -> bool:
    """True if a function can be called with the required arguments by keyword
    and has no other argument that needs a value"""
    parameters = inspect.signature(function).parameters
    for name in required_arguments:
        parameter = parameters.get(name)
        if parameter is None or parameter.kind not in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return False
    for name, parameter in parameters.items():
        if name in required_arguments or parameter.default is not inspect.Parameter.empty:
            continue
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            return False
    return True


def find_control_laws(
    module,
    required_function_arguments: Iterable[str],
    control_class_base: type,
    environment_type: EnvironmentType | None = None,
) -> list[ControlLawDefinition]:
    """Finds the functions and classes in a module that can be used as control laws

    Parameters
    ----------
    module : module
        The loaded Python module to search.
    required_function_arguments : Iterable[str]
        Arguments the environment passes by keyword to every control law
        function.  A function must accept all of them to be listed.
    control_class_base : type
        Base class of the environment's class-based control laws.  Classes
        deriving from it, or from AbstractControlLawComputation (interactive
        control laws), are listed if they are not abstract and declare an
        environment (see get_control_law_environment_type).
    environment_type : EnvironmentType, optional
        Only list classes declared for this environment.  If None, classes
        declared for any environment are listed.  Functions cannot declare an
        environment and are matched by their arguments instead.

    Returns
    -------
    list[ControlLawDefinition]
        The valid control laws, in the order inspect.getmembers returns them.
        Only objects defined in the module are included, so a control law
        imported from another module is not listed twice.
    """
    required_function_arguments = tuple(required_function_arguments)
    control_laws = []
    for name, obj in inspect.getmembers(module):
        if getattr(obj, "__module__", None) != module.__name__:
            continue
        if inspect.isclass(obj):
            if inspect.isabstract(obj) or not issubclass(
                obj, (control_class_base, AbstractControlLawComputation)
            ):
                continue
            declared_type = get_control_law_environment_type(obj)
            if declared_type is None:
                continue
            if environment_type is not None and declared_type != environment_type:
                continue
        elif inspect.isfunction(obj) and not inspect.isgeneratorfunction(obj):
            if not _function_accepts(obj, required_function_arguments):
                continue
        else:
            continue
        try:
            extra_arguments, accepts_any_keyword = get_control_law_arguments(obj)
        except (TypeError, ValueError):
            continue
        control_laws.append(
            ControlLawDefinition(
                name,
                get_control_law_type(obj),
                extra_arguments,
                accepts_any_keyword,
                inspect.getdoc(obj) or "",
                module.__name__,
            )
        )
    return control_laws


def control_law_module_names() -> tuple[list[str], list[str]]:
    """Lists the modules to search for control laws

    These are the modules of Rattlesnake's built-in control law package and of
    every module or package registered under the CONTROL_LAW_ENTRY_POINT_GROUP
    entry point group.  Reading the entry points does not import the plugins;
    packages are imported to list their modules.

    Returns
    -------
    module_names : list[str]
        Importable module names, without duplicates, built-in modules first.
    problems : list[str]
        A description of each entry point or package that could not be read.
    """
    sources = [BUILT_IN_CONTROL_LAW_PACKAGE]
    problems = []
    try:
        entry_points = importlib.metadata.entry_points(group=CONTROL_LAW_ENTRY_POINT_GROUP)
    except Exception as e:  # pylint: disable=broad-exception-caught
        entry_points = []
        problems.append(f"Could not read {CONTROL_LAW_ENTRY_POINT_GROUP} entry points: {e}")
    for entry_point in entry_points:
        # Only the module part is used; an ":attribute" suffix is ignored
        sources.append(entry_point.value.split(":")[0].strip())

    module_names = []
    for source in sources:
        try:
            module = importlib.import_module(source)
        except Exception as e:  # pylint: disable=broad-exception-caught
            problems.append(f"{source}: {e}")
            continue
        if source not in module_names:
            module_names.append(source)
        if hasattr(module, "__path__"):  # A package: list its modules
            for info in pkgutil.walk_packages(
                module.__path__,
                module.__name__ + ".",
                onerror=lambda name: problems.append(f"{name}: could not be listed"),
            ):
                if info.name not in module_names:
                    module_names.append(info.name)
    return module_names, problems


def discover_control_laws(
    required_function_arguments: Iterable[str],
    control_class_base: type,
    environment_type: EnvironmentType,
) -> tuple[list[ControlLawDefinition], list[str]]:
    """Finds the control laws available to an environment

    Searches the modules from control_law_module_names, importing each one.  A
    module that fails to import is skipped and reported, so one broken plugin
    does not hide the other control laws.

    Parameters
    ----------
    required_function_arguments : Iterable[str]
        Arguments the environment passes by keyword to every control law function.
    control_class_base : type
        Base class of the environment's class-based control laws.
    environment_type : EnvironmentType
        The environment; only classes declared for it are listed.

    Returns
    -------
    control_laws : list[ControlLawDefinition]
        The control laws found, with control_script set to their module name.
    problems : list[str]
        A description of each module that could not be searched.
    """
    required_function_arguments = tuple(required_function_arguments)
    module_names, problems = control_law_module_names()
    control_laws = []
    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
        except Exception as e:  # pylint: disable=broad-exception-caught
            problems.append(f"{module_name}: {e}")
            continue
        control_laws.extend(
            find_control_laws(
                module, required_function_arguments, control_class_base, environment_type
            )
        )
    return control_laws, problems


def control_law_uses_time_data(control_law) -> bool:
    """Returns True if a control law wants measurement time data during control

    A control law class wants time data if it overrides time_data_update.  A
    control law function wants it if it declares any of TIME_DATA_ARGUMENTS.

    Parameters
    ----------
    control_law : function or class
        The control law.

    Returns
    -------
    bool
        True if the environment should send it time data.
    """
    if inspect.isclass(control_law):
        for base in (AbstractControlClass, AbstractControlLawComputation):
            if issubclass(control_law, base):
                return control_law.time_data_update is not base.time_data_update
        return callable(getattr(control_law, "time_data_update", None))
    try:
        parameters = inspect.signature(control_law).parameters
    except (TypeError, ValueError):
        return False
    return any(name in parameters for name in TIME_DATA_ARGUMENTS)


def check_control_parameters(control_law, control_parameters: dict | None) -> list[str]:
    """Checks control parameter values against the arguments a control law declares

    Parameters
    ----------
    control_law : function or class
        The control law.
    control_parameters : dict or None
        The values that will be passed to it as keyword arguments.

    Returns
    -------
    list[str]
        A description of each problem: unknown parameters and required
        arguments with no value.  Empty if the parameters are valid.
    """
    control_parameters = control_parameters or {}
    try:
        extra_arguments, accepts_any_keyword = get_control_law_arguments(control_law)
    except ValueError as e:
        return [str(e)]
    names = {argument.name for argument in extra_arguments}
    problems = []
    if not accepts_any_keyword:
        problems.extend(
            f"{key} is not an argument of {control_law.__name__}"
            for key in control_parameters
            if key not in names
        )
    problems.extend(
        f"{argument.name} is required by {control_law.__name__} but has no value"
        for argument in extra_arguments
        if not argument.has_default and argument.name not in control_parameters
    )
    return problems


def default_control_parameters(control_law) -> dict:
    """Returns the default value of each extra argument that has one"""
    extra_arguments, _ = get_control_law_arguments(control_law)
    return {
        argument.name: argument.default
        for argument in extra_arguments
        if argument.has_default
    }


# endregion


def load_control_module(control_script):
    """Loads the module containing a control law

    Parameters
    ----------
    control_script : str
        Either a path to a Python file or the dotted name of an importable
        module (for example "rattlesnake.control_laws.random_vibration_sys_id_control_law").

    Returns
    -------
    module
        The loaded module.
    """
    if not control_script.endswith(".py") and not os.path.isfile(control_script):
        return importlib.import_module(control_script)
    return load_python_module(control_script)


def get_control_law_type(control_law) -> ControlLawType:
    """Determines what kind of control law an object is

    Classes deriving from AbstractControlLawComputation are interactive.  Other
    classes are class-based control laws and anything else is treated as a
    function.

    Parameters
    ----------
    control_law : function or class
        The control law found in a control script.

    Returns
    -------
    ControlLawType
        The kind of control law.

    Raises
    ------
    RattlesnakeError
        If the control law is a generator function, which is no longer
        supported.
    """
    if inspect.isgeneratorfunction(control_law):
        raise RattlesnakeError(
            f"Control law {getattr(control_law, '__name__', control_law)} is a "
            "generator; generator control laws are no longer supported"
        )
    if inspect.isclass(control_law):
        if issubclass(control_law, AbstractControlLawComputation):
            return ControlLawType.INTERACTIVE_CLASS
        return ControlLawType.CLASS
    return ControlLawType.FUNCTION


def parse_control_parameter_value(value):
    """Converts a control parameter value read as text to a bool, int, or float
    where possible, otherwise returns it unchanged"""
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if not isinstance(value, str):
        return value

    text = value.strip()
    if text == "":
        return ""

    if text.lower() in ("true", "y", "yes"):
        return True
    if text.lower() in ("false", "n", "no"):
        return False

    try:
        return int(text)
    except ValueError:
        pass

    try:
        return float(text)
    except ValueError:
        pass

    return text


def parse_control_parameter_entries(entries) -> dict:
    """Builds a control parameter dictionary from "key=value" entries

    Blank entries are skipped.  Values are converted with
    parse_control_parameter_value.

    Parameters
    ----------
    entries : iterable of str
        The "key=value" entries, for example the lines of a text box or the
        cells of a worksheet row.

    Returns
    -------
    dict
        The control parameters.

    Raises
    ------
    ValueError
        If a non-blank entry does not contain "=".
    """
    control_parameters = {}
    for entry in entries:
        text = str(entry).strip()
        if text == "":
            continue
        if "=" not in text:
            raise ValueError(
                f'Invalid control parameter entry "{text}", expected key=value'
            )
        key, value = text.split("=", 1)
        control_parameters[key.strip()] = parse_control_parameter_value(value.strip())
    return control_parameters


def format_control_parameters(control_parameters) -> str:
    """Formats a control parameter dictionary as "key=value" lines"""
    if not control_parameters:
        return ""
    return "\n".join(f"{key}={value}" for key, value in control_parameters.items())


class ControlParameters:
    """Class to store control law data"""

    def __init__(
        self,
        control_script: str | None,
        control_object: str | None,
        control_type: ControlLawType | None,
        control_parameters: dict | None,
    ):
        """Initializes an object to store information about the custom control law

        Parameters
        ----------
        control_script : str
            The path to the python script containing the control law
        control_object : str
            The name of the item (function, class) containing the control law
        control_type : ControlLawType
            The type of item defining the control law
        control_parameters : dict
            Any extra keyword arguments to pass to the control law.  A legacy
            string of "key=value" lines is converted to a dictionary.  None is
            stored as an empty dictionary.
        """
        self.control_script = control_script
        self.control_object = control_object
        self.control_type = control_type
        if control_parameters is None:
            self.control_parameters = {}
        elif isinstance(
            control_parameters, str
        ):  # attempting to retain backward compatibility
            try:
                self.control_parameters = parse_control_parameter_entries(
                    control_parameters.splitlines()
                )
            except ValueError as e:
                print(
                    f"Could not interpret legacy extra_parameters as key=value pairs: {e}"
                )
                self.control_parameters = {}
        else:
            self.control_parameters = control_parameters
