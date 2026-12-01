# -*- coding: utf-8 -*-
"""
Abstract base class that class-based control laws inherit from.

A class-based control law is built by the environment's data analysis process
with the metadata objects describing the test, so it can read whatever it
needs from them instead of receiving a long list of arrays.  Function-based
control laws are unaffected and keep their original signature.

Writing a control law class
---------------------------
Each subclass must define its own __init__ that

1. accepts environment_metadata, hardware_metadata, sysid_metadata, and
   sysid_data, which the environment passes in,
2. declares environment_type with a default value naming the environment the
   control law is written for.  The control law selection dialog reads this
   default to decide which environments can use the control law, and the
   environment does not pass it, and
3. passes all of these to super().__init__.

Any other arguments with a supported type hint (int, float, str, bool,
Literal, or Enum) and a default are shown as parameters in the control law
selection dialog, and the values the user enters are passed as keyword
arguments.

Example::

    class MyControlLaw(AbstractControlClass):
        def __init__(
            self,
            environment_metadata,
            hardware_metadata,
            sysid_metadata,
            sysid_data,
            environment_type: EnvironmentType = EnvironmentType.RANDOM,
            rcond: float = 1e-15,
        ):
            super().__init__(
                environment_type,
                environment_metadata,
                hardware_metadata,
                sysid_metadata,
                sysid_data,
            )
            self.rcond = rcond

        def control(self, control_data: RandomControlData) -> np.ndarray:
            tf_pinv = np.linalg.pinv(control_data.transfer_function, self.rcond)
            return tf_pinv @ self.specification @ tf_pinv.conjugate().transpose(0, 2, 1)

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

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from rattlesnake.environment.environment_utilities import EnvironmentType

if TYPE_CHECKING:
    from rattlesnake.environment.abstract_sysid_environment import SysIdEnvironmentMetadata
    from rattlesnake.hardware.abstract_hardware import HardwareMetadata
    from rattlesnake.process.abstract_sysid_data_analysis import (
        SysIdDataPackage,
        SysIdMetadata,
    )

# Arguments the environment passes to every control law class
CONTROL_CLASS_ARGUMENTS = frozenset(
    {"environment_metadata", "hardware_metadata", "sysid_metadata", "sysid_data"}
)

# Argument whose default value declares the environment a control law class is for
ENVIRONMENT_TYPE_ARGUMENT = "environment_type"


@dataclass
class RandomControlData:
    """Data passed to a random vibration control law each time it computes an output

    Attributes
    ----------
    transfer_function : np.ndarray
        Complex FRF matrix with shape (frequency lines, control channels,
        drive channels).  This is the control FRF if the environment updates
        the transfer function during control, otherwise the system
        identification FRF.
    coherence : np.ndarray
        Multiple coherence with shape (frequency lines, control channels)
        matching transfer_function.
    frames : int
        Number of frames in the current CPSD and FRF estimates.
    total_frames : int
        Number of frames the CPSD and FRF estimates will contain once full.
    last_response_cpsd : np.ndarray or None
        CPSD matrix of the last measured control responses, or None the
        first time through control.
    last_output_cpsd : np.ndarray or None
        CPSD matrix of the last drive outputs, or None the first time
        through control.
    """

    transfer_function: np.ndarray
    coherence: np.ndarray
    frames: int
    total_frames: int
    last_response_cpsd: np.ndarray | None = None
    last_output_cpsd: np.ndarray | None = None


class AbstractControlClass(ABC):
    """Base class for class-based control laws"""

    @abstractmethod
    def __init__(
        self,
        environment_type: EnvironmentType,
        environment_metadata: SysIdEnvironmentMetadata,
        hardware_metadata: HardwareMetadata,
        sysid_metadata: SysIdMetadata,
        sysid_data: SysIdDataPackage,
    ):
        """Stores the objects describing the test

        Subclasses must define __init__ with environment_type as an argument
        whose default is the environment the control law is written for.

        Parameters
        ----------
        environment_type : EnvironmentType
            The environment the control law is written for.
        environment_metadata : SysIdEnvironmentMetadata
            Metadata defining the environment, such as the specification,
            channel indices, and signal processing parameters.  For the random
            vibration environment this is a RandomVibrationMetadata.
        hardware_metadata : HardwareMetadata
            Metadata defining the hardware, including the channel table and
            sample rate.
        sysid_metadata : SysIdMetadata
            Metadata defining the system identification.
        sysid_data : SysIdDataPackage
            Results of the system identification.  When the control law is
            created before system identification has run, its arrays are None;
            system_id_update is called once results are available.
        """
        if not isinstance(environment_type, EnvironmentType):
            raise TypeError(
                f"environment_type must be an EnvironmentType, got {environment_type!r}"
            )
        self.environment_type = environment_type
        self.environment_metadata = environment_metadata
        self.hardware_metadata = hardware_metadata
        self.sysid_metadata = sysid_metadata
        self.sysid_data = sysid_data

    # region Environment information
    @property
    def environment_name(self) -> str:
        """Name of the environment running the control law"""
        return self.environment_metadata.environment_name

    @property
    def sample_rate(self):
        """Sample rate of the data acquisition"""
        return self.hardware_metadata.sample_rate

    @property
    def channel_list(self):
        """Channel table of the data acquisition"""
        return self.hardware_metadata.channel_list

    @property
    def num_response_channels(self) -> int:
        """Number of control (response) channels"""
        return self.environment_metadata.num_response_channels

    @property
    def num_reference_channels(self) -> int:
        """Number of drive (reference) channels"""
        return self.environment_metadata.num_reference_channels

    @property
    def frequencies(self) -> np.ndarray | None:
        """Frequency lines of the system identification data"""
        return self.sysid_data.frequencies

    # endregion

    # region Random vibration environment information
    @property
    def specification(self) -> np.ndarray:
        """Specification CPSD matrix (random vibration environment)"""
        return self.environment_metadata.specification_cpsd_matrix

    @property
    def warning_levels(self) -> np.ndarray:
        """Warning level ASDs (random vibration environment)"""
        return self.environment_metadata.specification_warning_matrix

    @property
    def abort_levels(self) -> np.ndarray:
        """Abort level ASDs (random vibration environment)"""
        return self.environment_metadata.specification_abort_matrix

    @property
    def frequency_spacing(self) -> float:
        """Frequency spacing of the control CPSDs (random vibration environment)"""
        return self.environment_metadata.frequency_spacing

    # endregion

    def system_id_update(self, sysid_data: SysIdDataPackage):
        """Updates the control law with new system identification results

        The default implementation stores the results.  Override this to
        perform calculations that only need to run when the system
        identification changes, calling super().system_id_update first.

        Parameters
        ----------
        sysid_data : SysIdDataPackage
            The latest system identification results.
        """
        self.sysid_data = sysid_data

    @abstractmethod
    def control(self, control_data: RandomControlData) -> np.ndarray:
        """Computes the next drive output

        Parameters
        ----------
        control_data : RandomControlData
            The data available for this control update.

        Returns
        -------
        np.ndarray
            Complex CPSD matrix of drive outputs with shape (frequency lines,
            drive channels, drive channels).
        """
