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
from types import ModuleType

from rattlesnake.utilities import DIRECTORY, load_python_module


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
        self.control_parameters = control_parameters


def parse_control_parameter_value(value):
    """Converts a control parameter value read as text to a bool, int, or float
    where possible, otherwise returns it unchanged"""
    if isinstance(value, (int, float, bool)):
        return value
    if value is None:
        return None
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


# Built-in control law modules that moved from rattlesnake.environment to
# rattlesnake.control_laws
_MOVED_CONTROL_LAWS = (
    "random_vibration_sys_id_control_law",
    "sds_sys_id_control_law",
    "sine_sys_id_control_law",
    "transient_sys_id_control_law",
)


def resolve_control_script(control_script: str) -> str:
    """
    Redirects the old location of a built-in control law to its current one.

    The built-in control laws moved from ``rattlesnake/environment`` to
    ``rattlesnake/control_laws``. Files saved before the move still store the old module
    name or file path. Anything else, including an old path that still exists, is
    returned unchanged.

    Parameters
    ----------
    control_script : str
        Path to a Python file, or the name of an importable module, containing the
        control law.

    Returns
    -------
    control_script : str
        The path or module name to load

    Unit Tests
    ----------
    test_resolve_control_script
    test_resolve_control_script_unchanged
    test_resolve_control_script_existing_file
    """
    for name in _MOVED_CONTROL_LAWS:
        if control_script == f"rattlesnake.environment.{name}":
            return f"rattlesnake.control_laws.{name}"
        if control_script.replace("\\", "/").endswith(
            f"rattlesnake/environment/{name}.py"
        ) and not os.path.isfile(control_script):
            return os.path.join(DIRECTORY, "control_laws", f"{name}.py")
    return control_script


def load_control_module(control_script: str) -> ModuleType:
    """
    Loads a control law module from a file path or an importable module name.

    If ``control_script`` ends in ``.py`` or is an existing file, it is loaded from that
    path with ``load_python_module``. Otherwise it is treated as a dotted module name
    and imported with ``importlib.import_module``. Old locations of the built-in control
    laws are redirected with ``resolve_control_script``.

    Parameters
    ----------
    control_script : str
        Path to a Python file, or the name of an importable module, containing the
        control law.

    Returns
    -------
    module : ModuleType
        A reference to the loaded module

    Unit Tests
    ----------
    test_load_control_module_old_location
    """
    control_script = resolve_control_script(control_script)
    if not control_script.endswith(".py") and not os.path.isfile(control_script):
        return importlib.import_module(control_script)
    return load_python_module(control_script)
