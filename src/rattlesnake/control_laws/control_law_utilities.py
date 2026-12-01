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
import os
from enum import Enum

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


def load_control_module(control_script):
    """
    Loads a python module or control script file. Used for control law imports.
    """
    if not control_script.endswith(".py") and not os.path.isfile(control_script):
        return importlib.import_module(control_script)
    return load_python_module(control_script)
