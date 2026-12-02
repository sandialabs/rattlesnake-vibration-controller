# -*- coding: utf-8 -*-
"""
Loads the system's C++ runtime before Qt on Windows.

PyQt5-Qt5 5.15.2 ships an old Microsoft C++ runtime (msvcp140.dll 14.26).
Windows loads a DLL with a given name only once per process, so once Qt has
loaded its copy, compiled extensions built with a newer compiler get the old
runtime and can crash on import.  qdldl, used by cvxpy (and so by ForceFinder),
is one such extension: importing it after Qt raises an access violation.

Loading the system's newer msvcp140.dll first makes the whole process, Qt
included, use the newer runtime, which is backward compatible.  This runs from
rattlesnake/__init__.py, so it happens in the main process and in every child
process before Qt is imported.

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

import importlib.util
import os
import sys

RUNTIME_DLL = "msvcp140.dll"


def _file_version(path: str) -> tuple[int, int, int, int] | None:
    """Returns the version of a Windows DLL, or None if it cannot be read"""
    import ctypes  # pylint: disable=import-outside-toplevel
    from ctypes import wintypes  # pylint: disable=import-outside-toplevel

    version_dll = ctypes.WinDLL("version")
    size = version_dll.GetFileVersionInfoSizeW(path, None)
    if not size:
        return None
    buffer = ctypes.create_string_buffer(size)
    if not version_dll.GetFileVersionInfoW(path, 0, size, buffer):
        return None
    info = ctypes.c_void_p()
    length = wintypes.UINT()
    if not version_dll.VerQueryValueW(buffer, "\\", ctypes.byref(info), ctypes.byref(length)):
        return None

    class FixedFileInfo(ctypes.Structure):  # pylint: disable=too-few-public-methods
        """VS_FIXEDFILEINFO"""

        _fields_ = [
            ("signature", wintypes.DWORD),
            ("struct_version", wintypes.DWORD),
            ("file_version_ms", wintypes.DWORD),
            ("file_version_ls", wintypes.DWORD),
        ]

    fixed = ctypes.cast(info, ctypes.POINTER(FixedFileInfo)).contents
    return (
        fixed.file_version_ms >> 16,
        fixed.file_version_ms & 0xFFFF,
        fixed.file_version_ls >> 16,
        fixed.file_version_ls & 0xFFFF,
    )


def _qt_runtime_path() -> str | None:
    """Path of the C++ runtime bundled with PyQt5, without importing Qt"""
    spec = importlib.util.find_spec("PyQt5")
    if spec is None or not spec.submodule_search_locations:
        return None
    path = os.path.join(spec.submodule_search_locations[0], "Qt5", "bin", RUNTIME_DLL)
    return path if os.path.isfile(path) else None


def preload_system_cpp_runtime() -> bool:
    """Loads the system msvcp140.dll if it is at least as new as Qt's copy

    Does nothing on other platforms, if Qt has already been imported, or if
    anything goes wrong.

    Returns
    -------
    bool
        True if the system runtime was loaded.
    """
    if sys.platform != "win32" or "PyQt5.QtCore" in sys.modules:
        return False
    try:
        import ctypes  # pylint: disable=import-outside-toplevel

        system_runtime = os.path.join(
            os.environ.get("SystemRoot", r"C:\Windows"), "System32", RUNTIME_DLL
        )
        if not os.path.isfile(system_runtime):
            return False
        qt_runtime = _qt_runtime_path()
        if qt_runtime is not None:
            system_version = _file_version(system_runtime)
            qt_version = _file_version(qt_runtime)
            if system_version is None or (qt_version is not None and system_version < qt_version):
                return False
        ctypes.WinDLL(system_runtime)
        return True
    except Exception:  # pylint: disable=broad-exception-caught
        return False
