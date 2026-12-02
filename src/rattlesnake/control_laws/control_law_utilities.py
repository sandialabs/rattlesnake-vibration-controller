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
import inspect
import os
from enum import Enum

from rattlesnake.control_laws.abstract_interactive_control_law import (
    AbstractControlLawComputation,
)
from rattlesnake.utilities import RattlesnakeError, load_python_module


class ControlLawType(Enum):
    """Enumeration containing acceptable types of objects to use for a control law"""

    FUNCTION = 0
    CLASS = 1
    INTERACTIVE_CLASS = 2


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
