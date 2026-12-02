# -*- coding: utf-8 -*-
"""
Abstract base law that new Random Vibration Environment control laws can inherit
from.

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
from typing import TYPE_CHECKING

import numpy as np

from rattlesnake.environment.environment_utilities import EnvironmentType

if TYPE_CHECKING:  # Avoid circular imports; the environment imports control_laws
    from rattlesnake.environment.random_vibration_sys_id_environment import (
        RandomVibrationMetadata,
    )
    from rattlesnake.process.abstract_sysid_data_analysis import (
        SysIdDataPackage,
        SysIdMetadata,
    )


class AbstractControlClass(ABC):
    """Abstract class to define a random vibration control law.

    The control law is constructed from the environment metadata (and
    optionally the system identification metadata and data package).  The
    specification, limits, and extra parameters are read from the metadata,
    while the system identification and control data are stored on the
    object as they are received.  All of these are exposed as read-only
    properties so subclasses can access them inside "system_id_update" and
    "control".

    Extra parameters are declared as keyword-only arguments of the subclass's
    __init__, with a type hint (int, float, str, bool, typing.Literal, or an
    Enum) and usually a default.  The control law selector builds an input
    widget for each one, and the environment passes the values as keyword
    arguments.  For example::

        def __init__(
            self,
            *args,
            environment_type: EnvironmentType = EnvironmentType.RANDOM,
            rcond: float = 1e-15,
            **kwargs,
        ):
            self.rcond = rcond
            super().__init__(*args, environment_type=environment_type, **kwargs)

    Each subclass declares the environment it is written for with the default
    value of an environment_type keyword-only argument of its __init__, as
    above, and passes it on to super().__init__.  Rattlesnake reads that
    default to decide which environment's control law selector lists the
    class; it is not shown as a parameter and the environment does not pass
    it.
    """

    def __init__(
        self,
        environment_metadata: RandomVibrationMetadata,
        sysid_metadata: SysIdMetadata = None,
        sysid_data: SysIdDataPackage = None,
        frames: int = None,
        total_frames: int = None,
        last_response_cpsd: np.ndarray = None,
        last_output_cpsd: np.ndarray = None,
        *,
        environment_type: EnvironmentType,
    ):
        """
        Initializes the control law

        Note that to facilitate the updating of the control law while the test
        is running, the init function will take all control data.  If control
        is not running, the data arguments will be None.

        Parameters
        ----------
        environment_metadata : RandomVibrationMetadata
            The metadata defining the random vibration environment.  The
            specification, warning and abort levels, and extra control
            parameters are read from this object.
        sysid_metadata : SysIdMetadata, optional
            The metadata defining the system identification.  If not given,
            the "sysid_metadata" attribute of the environment metadata is
            used.  The default is None.
        sysid_data : SysIdDataPackage, optional
            The data from the system identification.  If it contains a
            transfer function, "system_id_update" is called with its data
            during initialization.  The default is None.
        frames : int, optional
            The number of measurement frames used to compute the current
            system identification estimates.  The default is None.
        total_frames : int, optional
            The number of frames specified to be used in the system
            identification estimate.  The default is None.
        last_response_cpsd : np.ndarray, optional
            A complex 3d numpy ndarray with dimensions frequency lines x control
            channels x control channels representing the last CPSD matrix of
            control channel responses.  Will only be passed if the
            control is switched mid-run.  The default is None.
        last_output_cpsd : np.ndarray, optional
            A complex 3d numpy ndarray with dimensions frequency lines x drive
            channels x drive channels representing the last CPSD matrix of
            drive outputs.  Will only be passed if the
            control is switched mid-run.  The default is None.
        environment_type : EnvironmentType
            The environment the control law is written for.  Subclasses pass
            the default of their own environment_type argument.
        """
        if not isinstance(environment_type, EnvironmentType):
            raise TypeError(
                f"{type(self).__name__} must pass an EnvironmentType as "
                f"environment_type to super().__init__, got {environment_type!r}"
            )
        self._environment_type_ = environment_type
        self._environment_metadata_ = environment_metadata
        self._sysid_metadata_ = (
            sysid_metadata
            if sysid_metadata is not None
            else getattr(environment_metadata, "sysid_metadata", None)
        )

        # System identification data
        self._sysid_data_ = None
        self._frames_ = frames
        self._total_frames_ = total_frames

        # Control data.  The transfer function and coherence are the latest
        # estimates passed to "control"; until then the system identification
        # values are used.
        self._control_transfer_function_ = None
        self._control_multiple_coherence_ = None
        self._last_response_cpsd_ = last_response_cpsd
        self._last_output_cpsd_ = last_output_cpsd

        if sysid_data is not None and sysid_data.sysid_frf is not None:
            self.system_id_update(sysid_data, frames, total_frames)

    # region Metadata properties
    @property
    def environment_type(self) -> EnvironmentType:
        """The environment the control law is written for"""
        return self._environment_type_

    @property
    def environment_metadata(self) -> RandomVibrationMetadata:
        """The metadata defining the random vibration environment"""
        return self._environment_metadata_

    @property
    def sysid_metadata(self) -> SysIdMetadata:
        """The metadata defining the system identification"""
        return self._sysid_metadata_

    @property
    def specification(self) -> np.ndarray:
        """Specification CPSD matrix (frequency lines x control channels x control
        channels)"""
        return self._environment_metadata_.specification_cpsd_matrix

    @property
    def warning_levels(self) -> np.ndarray:
        """Warning levels (2 x frequency lines x control channels) where the [0]
        index is the upper limit and the [1] index is the lower limit"""
        return self._environment_metadata_.specification_warning_matrix

    @property
    def abort_levels(self) -> np.ndarray:
        """Abort levels (2 x frequency lines x control channels) where the [0]
        index is the upper limit and the [1] index is the lower limit"""
        return self._environment_metadata_.specification_abort_matrix

    @property
    def frequencies(self) -> np.ndarray:
        """Frequency lines of the specification"""
        return self._environment_metadata_.specification_frequency_lines

    # endregion

    # region System identification properties
    def _sysid_attribute(self, name: str):
        """Returns an attribute of the system identification data package, or
        None if no system identification data has been received"""
        if self._sysid_data_ is None:
            return None
        return getattr(self._sysid_data_, name)

    @property
    def sysid_data(self) -> SysIdDataPackage:
        """The system identification data package, or None if no system
        identification data has been received"""
        return self._sysid_data_

    @property
    def transfer_function(self) -> np.ndarray:
        """Transfer function (frequency lines x control channels x excitation
        sources) between drive voltages and control responses.  This is the
        latest estimate passed to "control" if there is one, otherwise the
        system identification estimate."""
        if self._control_transfer_function_ is not None:
            return self._control_transfer_function_
        return self._sysid_attribute("sysid_frf")

    @property
    def noise_response_cpsd(self) -> np.ndarray:
        """Control channel CPSD (frequency lines x control channels x control
        channels) measured during the noise floor check"""
        return self._sysid_attribute("sysid_response_noise")

    @property
    def noise_reference_cpsd(self) -> np.ndarray:
        """Excitation channel CPSD (frequency lines x excitation channels x
        excitation channels) measured during the noise floor check"""
        return self._sysid_attribute("sysid_reference_noise")

    @property
    def sysid_response_cpsd(self) -> np.ndarray:
        """Control channel CPSD (frequency lines x control channels x control
        channels) measured during the system identification (buzz CPSD)"""
        return self._sysid_attribute("sysid_response_cpsd")

    @property
    def sysid_reference_cpsd(self) -> np.ndarray:
        """Excitation channel CPSD (frequency lines x excitation channels x
        excitation channels) measured during the system identification"""
        return self._sysid_attribute("sysid_reference_cpsd")

    @property
    def multiple_coherence(self) -> np.ndarray:
        """Multiple coherence (frequency lines x control channels) between the
        control responses and the excitation signals.  This is the latest
        estimate passed to "control" if there is one, otherwise the system
        identification estimate."""
        if self._control_multiple_coherence_ is not None:
            return self._control_multiple_coherence_
        return self._sysid_attribute("sysid_coherence")

    @property
    def frames(self) -> int:
        """Number of measurement frames used in the current estimates"""
        return self._frames_

    @property
    def total_frames(self) -> int:
        """Number of frames that will be used in the full estimates"""
        return self._total_frames_

    # endregion

    # region Control properties
    @property
    def last_response_cpsd(self) -> np.ndarray:
        """Last measured control channel CPSD (frequency lines x control channels
        x control channels), or None if control has not yet run"""
        return self._last_response_cpsd_

    @property
    def last_output_cpsd(self) -> np.ndarray:
        """Last drive output CPSD (frequency lines x drive channels x drive
        channels), or None if control has not yet run"""
        return self._last_output_cpsd_

    # endregion

    def time_data_update(
        self,
        response_time_data: np.ndarray,
        reference_time_data: np.ndarray,
        frame_number: int,
    ):
        """
        Receives the time data of one accepted measurement frame during control

        Called by the data analysis process for every accepted frame, in order,
        before the next call to "control".  The default does nothing; override
        it to use time data.  Rattlesnake only sends time data to control laws
        that override this method.  It runs once per frame, so it should be
        quick.

        Parameters
        ----------
        response_time_data : np.ndarray
            Control channel time data with shape (control channels, samples),
            with the response transformation applied, no window, and scaled to
            full test level (the same channels and scaling as the CPSDs).
        reference_time_data : np.ndarray
            Drive (reference) channel time data with shape (drives, samples),
            with the reference transformation applied, no window, and scaled to
            full test level.
        frame_number : int
            Count of frames received since control started, starting at 1.
            Consecutive frames overlap by the environment's CPSD overlap.
        """

    def system_id_update(
        self,
        sysid_data: SysIdDataPackage,
        frames: int = None,
        total_frames: int = None,
    ):
        """
        Updates the control law with the data from the system identification.

        The base implementation stores the data package and frame counts so
        they are available through the object's properties.  It also clears any
        transfer function and coherence stored by "control", so the system
        identification values are used until "control" is called again.
        Subclasses that override this method should call
        "super().system_id_update(...)" so the properties stay current.

        Parameters
        ----------
        sysid_data : SysIdDataPackage
            The data from the system identification, containing the transfer
            function, noise and system identification CPSDs, and multiple
            coherence.  The package is stored by reference and not modified.
        frames : int, optional
            The number of measurement frames acquired so far.  If not given,
            the "sysid_frames" attribute of the data package is used.
        total_frames : int, optional
            The total number of measurement frames that will be used to compute
            the averaged CPSD and FRF arrays.
        """
        self._sysid_data_ = sysid_data
        self._frames_ = frames if frames is not None else sysid_data.sysid_frames
        self._total_frames_ = total_frames
        self._control_transfer_function_ = None
        self._control_multiple_coherence_ = None

    @abstractmethod
    def control(
        self,
        transfer_function: np.ndarray,
        multiple_coherence: np.ndarray,
        frames: int,
        total_frames: int,
        last_response_cpsd: np.ndarray = None,
        last_output_cpsd: np.ndarray = None,
    ) -> np.ndarray:
        """
        Perform the control operations.

        The base implementation stores the data to the object's properties and
        returns None.  Subclasses should call "super().control(...)" before
        performing their own calculations so the properties stay current.

        Parameters
        ----------
        transfer_function : np.ndarray
            A complex 3d numpy ndarray with dimensions frequency lines x control
            channels x excitation sources representing the most recent FRF
            matrix between drive voltages and control response.
        multiple_coherence : np.ndarray
            The most recent multiple coherence estimate.
        frames : int
            The number of measurement frames acquired so far.
        total_frames : int
            The total number of measurement frames that will be used to compute
            the averaged CPSD and FRF arrays.
        last_response_cpsd : np.ndarray, optional
            A complex 3d numpy ndarray with dimensions frequency lines x control
            channels x control channels representing the last CPSD matrix of
            control channel responses.  If no previous data exists (first time
            through control) it will be None.  The default is None.
        last_output_cpsd : np.ndarray, optional
            A complex 3d numpy ndarray with dimensions frequency lines x drive
            channels x drive channels representing the last CPSD matrix of
            drive outputs.  If no previous data exists (first time
            through control) it will be None.  The default is None.

        Returns
        -------
        next_output_cpsd : np.ndarray
            A complex 3d numpy ndarray with dimensions frequency lines x drive
            channels x drive channels representing the new CPSD matrix of
            drive outputs that should be played to the shakers.  If None is
            returned instead, it will signal the software to shut down.
        """
        self._control_transfer_function_ = transfer_function
        self._control_multiple_coherence_ = multiple_coherence
        self._frames_ = frames
        self._total_frames_ = total_frames
        self._last_response_cpsd_ = last_response_cpsd
        self._last_output_cpsd_ = last_output_cpsd
