# Load the system's C++ runtime before anything imports Qt (Windows only).  See
# _windows_runtime.py: Qt's bundled runtime is too old for some compiled
# extensions, such as the qdldl solver used by cvxpy and ForceFinder.
from rattlesnake._windows_runtime import preload_system_cpp_runtime as _preload

_preload()
del _preload
