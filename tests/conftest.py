"""Shared pytest configuration for the Rattlesnake test suite."""

import os

# Widget tests need a QApplication. CI runners (and most containers) have no
# display, so default Qt to the offscreen platform. ``setdefault`` lets a
# developer override it locally, e.g. ``QT_QPA_PLATFORM=xcb`` to watch widgets.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
