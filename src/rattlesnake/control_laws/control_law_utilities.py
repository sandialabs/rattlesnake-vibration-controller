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

from rattlesnake.control_laws.abstract_control_law import ENVIRONMENT_TYPE_ARGUMENT
from rattlesnake.control_laws.abstract_interactive_control_law import (
    AbstractControlLawComputation,
    AbstractInteractiveControlClass,
)
from rattlesnake.environment.environment_utilities import EnvironmentType
from rattlesnake.utilities import load_python_module


class ControlLawType(Enum):
    """Enumeration containing acceptable types of objects to use for a control law"""

    FUNCTION = 0
    CLASS = 1
    INTERACTIVE_CLASS = 2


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
            The name of the item (function, generator, class) containing the control law
        control_type : ControlLawType
            The type of item defining the control law
        control_parameters : dict
            Any extra keyword arguments to pass to the control law.
        """
        self.control_script = control_script
        self.control_object = control_object
        self.control_type = control_type
        if isinstance(
            control_parameters, str
        ):  # attempting to retain backward compatibility
            try:
                self.control_parameters = {
                    s.split("=")[0].strip(): s.split("=")[1].strip()
                    for s in control_parameters.splitlines()
                }
            except Exception as e:
                print(
                    f"Could not interpret legacy `extra_parameters` as `key=value` pairs: {e}"
                )
                self.control_parameters = None
        else:
            self.control_parameters = control_parameters


def get_control_law_type(control_law) -> ControlLawType:
    """Determines what kind of control law an object is

    Classes deriving from AbstractInteractiveControlClass, or from the
    AbstractControlLawComputation class used by the transient and SDS
    environments, are interactive.  Other classes are class-based control laws
    and anything else is treated as a function.

    Parameters
    ----------
    control_law : function or class
        The control law found in a control script.

    Returns
    -------
    ControlLawType
        The kind of control law.
    """
    if inspect.isclass(control_law):
        if issubclass(
            control_law, (AbstractInteractiveControlClass, AbstractControlLawComputation)
        ):
            return ControlLawType.INTERACTIVE_CLASS
        return ControlLawType.CLASS
    return ControlLawType.FUNCTION


def get_control_law_environment_type(control_class) -> EnvironmentType | None:
    """Returns the environment a control law class declares it is written for

    A control law class declares its environment with the default value of the
    environment_type argument of its __init__.

    Parameters
    ----------
    control_class : type
        A control law class.

    Returns
    -------
    EnvironmentType or None
        The declared environment, or None if the class does not declare one
        (for example, a class written for the old control law interface).
    """
    try:
        parameter = inspect.signature(control_class).parameters.get(ENVIRONMENT_TYPE_ARGUMENT)
    except (TypeError, ValueError):
        return None
    if parameter is None or not isinstance(parameter.default, EnvironmentType):
        return None
    return parameter.default


def load_control_module(control_script):
    """
    Loads a python module or control script file. Used for control law imports.
    """
    if not control_script.endswith(".py") and not os.path.isfile(control_script):
        return importlib.import_module(control_script)
    return load_python_module(control_script)
