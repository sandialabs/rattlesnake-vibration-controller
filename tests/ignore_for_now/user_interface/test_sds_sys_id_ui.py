"""Regression tests for the SDS environment user interface helpers.

These tests exercise ``SDSUI`` methods without building the full SDS
definition widget: static methods are called directly, and instance methods
that only read ``self.definition_widget`` are called with a stub ``self``.
"""

from enum import Enum
from types import ModuleType, SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock

import numpy as np
import pytest

from rattlesnake.environment.sds_sys_id_metadata import DecayStrategy, ToneStrategy
from rattlesnake.user_interface.sds_sys_id_ui import SDSUI


class _Mode(Enum):
    """Enum used as a control-law parameter annotation."""

    FAST = 0
    SLOW = 1


def _table_with_values(values: list[float], *, column: int) -> MagicMock:
    """Build a stub ``QTableWidget`` whose ``column`` holds spin boxes.

    Parameters
    ----------
    values : list[float]
        Value returned by the cell widget in each row.
    column : int
        Column the method under test is expected to read.

    Returns
    -------
    MagicMock
        Stub table with ``rowCount`` and ``cellWidget``.
    """
    table = MagicMock()
    table.rowCount.return_value = len(values)

    def cell_widget(row: int, col: int) -> SimpleNamespace:
        assert col == column
        return SimpleNamespace(value=lambda: values[row])

    table.cellWidget.side_effect = cell_widget
    return table


def _checked(state: bool) -> SimpleNamespace:
    """Build a stub button or checkbox.

    Parameters
    ----------
    state : bool
        Value returned by ``isChecked``.

    Returns
    -------
    SimpleNamespace
        Object with an ``isChecked`` method.
    """
    return SimpleNamespace(isChecked=lambda: state)


# region valid_annotation / get_valid_control_laws


@pytest.mark.parametrize(
    "annotation",
    [
        list[float],
        # ``Optional[int]`` (typing.Union) and ``int | None`` (types.UnionType)
        # are different runtime objects, so test both.
        Optional[int],  # noqa: UP045
        int | None,
        "int",  # what ``from __future__ import annotations`` produces
        np.ndarray,
    ],
)
def test_valid_annotation_rejects_unsupported_without_error(annotation) -> None:
    """Return ``False`` for annotations that are not supported classes.

    Generic aliases, unions and string annotations are not classes, so
    ``issubclass`` used to raise ``TypeError`` on them.

    Parameters
    ----------
    annotation : object
        Annotation with no UI widget.
    """
    assert SDSUI.valid_annotation(annotation) is False


@pytest.mark.parametrize("annotation", [int, float, str, _Mode])
def test_valid_annotation_accepts_supported(annotation) -> None:
    """Return ``True`` for the types that have a UI widget.

    Parameters
    ----------
    annotation : type
        Supported annotation.
    """
    assert SDSUI.valid_annotation(annotation) is True


def test_get_valid_control_laws_skips_defaulted_unsupported_parameter() -> None:
    """Keep a control law whose unsupported parameter has a default.

    The supported parameter gets a widget and the unsupported one is skipped.
    Before the fix, reading the module raised ``TypeError``.
    """

    # The signature is what is under test; the body is never called.
    def law(  # pylint: disable=too-many-arguments,too-many-positional-arguments,unused-argument
        environment_metadata,
        sysid_data,
        last_response_srs,
        last_response_signals,
        last_drive_amplitudes,
        last_drive_decays,
        last_drive_delays,
        last_drive_signals,
        *,
        gain: float = 1.0,
        weights: list[float] | None = None,
    ):
        return None

    module = ModuleType("fake_control_module")
    module.law = law

    assert SDSUI.get_valid_control_laws(module) == [["law", [["gain", float, 1.0]]]]


# region create_widget_for_type


@pytest.mark.parametrize("default", [-5, 0, 42])
def test_int_widget_keeps_default_value(qtbot, default: int) -> None:
    """Show the default value of an ``int`` parameter, including negatives.

    The spin box minimum used to be +1000000, so every value was clamped to
    1000000.

    Parameters
    ----------
    qtbot : pytestqt.qtbot.QtBot
        Provides the ``QApplication`` and widget cleanup.
    default : int
        Default value of the control-law parameter.
    """
    widget = SDSUI.create_widget_for_type(int, default)
    qtbot.addWidget(widget)

    assert widget.value() == default
    assert widget.minimum() < 0 < widget.maximum()


@pytest.mark.usefixtures("qtbot")  # provides the QApplication
def test_create_widget_for_unsupported_type_raises_value_error() -> None:
    """Raise the intended ``ValueError`` for unsupported non-class types."""
    with pytest.raises(ValueError, match="Unsupported argument type"):
        SDSUI.create_widget_for_type(list[float], [1.0])


# region collect_tone_data / collect_decay_data


def test_collect_tone_data_manual_reads_every_row() -> None:
    """Read one frequency per row of the tone table in manual mode.

    Iterating over the integer row count used to raise ``TypeError``.
    """
    frequencies = [10.0, 25.0, 100.0]
    widget = SimpleNamespace(
        from_spec_button=_checked(False),
        octave_button=_checked(False),
        manual_button=_checked(True),
        tone_table=_table_with_values(frequencies, column=0),
    )

    tone_data = SDSUI.collect_tone_data(SimpleNamespace(definition_widget=widget))

    assert tone_data.tone_strategy == ToneStrategy.MANUAL
    np.testing.assert_array_equal(tone_data.tone_data, frequencies)


def test_collect_decay_data_per_tone_reads_every_row() -> None:
    """Read one decay value per row when decay is not common to all tones.

    Iterating over the integer row count used to raise ``TypeError``.
    """
    decays = [0.01, 0.02, 0.05]
    widget = SimpleNamespace(
        damping_zeta_button=_checked(True),
        time_constant_tau_button=_checked(False),
        num_time_constants_button=_checked(False),
        common_decay_checkbox=_checked(False),
        tone_table=_table_with_values(decays, column=1),
    )

    decay_data = SDSUI.collect_decay_data(SimpleNamespace(definition_widget=widget))

    assert decay_data.decay_strategy == DecayStrategy.DAMPING
    assert decay_data.common_decay is False
    np.testing.assert_array_equal(decay_data.decay_data, decays)
