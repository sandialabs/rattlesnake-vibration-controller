# -*- coding: utf-8 -*-
"""
Example random vibration control law that uses ForceFinder for the inverse.

This file lives outside the Rattlesnake package on purpose: ForceFinder is not
a Rattlesnake dependency.  To use it, install ForceFinder into the same Python
environment as Rattlesnake ("pip install forcefinder"), then in the random
vibration environment click Select Control Law..., Import Control Script, and
choose this file.

The control law builds a ForceFinder PowerSourcePathReceiver from the system
identification transfer functions, the specification, and the system
identification response CPSD (for the buzz method).  It runs the selected
ForceFinder inverse each time new system identification data arrives, and the
resulting drive CPSD is played to the shakers.  With match_trace on, later
control iterations scale the last drive so the trace of the measured response
matches the trace of the specification.

Parameters are plain strings (typing.Literal) rather than Enums: the control
law settings are sent to the data analysis process, and Enum members defined in
a file loaded by path cannot be sent there.
"""

# pylint: disable=invalid-name

# cvxpy must be imported before sdynpy (which ForceFinder imports).  Importing
# sdynpy first makes the cvxpy import crash with a DLL clash on Windows.
import cvxpy  # noqa: F401  pylint: disable=unused-import

from typing import Literal

import numpy as np
import forcefinder as ff
from sdynpy.core.sdynpy_coordinate import coordinate_array, outer_product
from sdynpy.core.sdynpy_data import FunctionTypes, data_array

from rattlesnake.control_laws.abstract_control_law import AbstractControlClass
from rattlesnake.environment.environment_utilities import EnvironmentType

# Node numbers for the coordinates given to ForceFinder.  The control law does
# not receive the hardware channel list, so the control channels and drives
# are numbered from these offsets in direction 1.
RESPONSE_NODE_OFFSET = 1
REFERENCE_NODE_OFFSET = 1001


class forcefinder_power_control(AbstractControlClass):
    """
    Random vibration control law using a ForceFinder PowerSourcePathReceiver.

    Parameters
    ----------
    ise_technique : str
        The ForceFinder inverse method:

        - manual_inverse: pseudoinverse with the settings below
        - auto_tikhonov_by_l_curve: Tikhonov regularization with the
          regularization parameter chosen by the L-curve
        - auto_truncation_by_l_curve: truncated SVD with the number of
          singular values chosen by the L-curve

    method : str
        manual_inverse only: standard, threshold, tikhonov, or truncation.
    cond_num_threshold : float
        manual_inverse with method "threshold": condition number threshold.
    regularization_parameter : float
        manual_inverse with method "tikhonov": regularization parameter.
    num_retained_values : int
        manual_inverse with method "truncation": singular values to keep.
    number_regularization_values : int
        auto_tikhonov_by_l_curve: number of regularization values searched.
    l_curve_type : str
        Automatic methods: standard or forces.
    optimality_condition : str
        Automatic methods: curvature or distance.
    curvature_method : str
        auto_truncation_by_l_curve with the curvature condition: numerical or
        cubic_spline.
    use_buzz : bool
        Use the buzz method with the system identification response CPSD.
        ForceFinder only applies it when the specification is a set of PSDs
        rather than a full CPSD matrix.
    match_trace : bool
        Apply ForceFinder's match trace update to the inverse, and scale the
        drives on later control iterations so the response trace matches the
        specification trace.
    """

    def __init__(
        self,
        *args,
        environment_type: EnvironmentType = EnvironmentType.RANDOM,
        ise_technique: Literal[
            "manual_inverse", "auto_tikhonov_by_l_curve", "auto_truncation_by_l_curve"
        ] = "manual_inverse",
        method: Literal["standard", "threshold", "tikhonov", "truncation"] = "standard",
        cond_num_threshold: float = 1e3,
        regularization_parameter: float = 1e-3,
        num_retained_values: int = 1,
        number_regularization_values: int = 100,
        l_curve_type: Literal["standard", "forces"] = "standard",
        optimality_condition: Literal["curvature", "distance"] = "curvature",
        curvature_method: Literal["numerical", "cubic_spline"] = "numerical",
        use_buzz: bool = True,
        match_trace: bool = True,
        **kwargs,
    ):
        self.ise_technique = ise_technique
        self.method = method
        self.cond_num_threshold = cond_num_threshold
        self.regularization_parameter = regularization_parameter
        self.num_retained_values = num_retained_values
        self.number_regularization_values = number_regularization_values
        self.l_curve_type = l_curve_type
        self.optimality_condition = optimality_condition
        self.curvature_method = curvature_method
        self.use_buzz = use_buzz
        self.match_trace = match_trace
        # Results of the most recent inverse
        self.source_path_receiver = None
        self.drive_cpsd = None
        # Set before super().__init__, which calls system_id_update if system
        # identification data is already available
        super().__init__(*args, environment_type=environment_type, **kwargs)

    # region ForceFinder
    def inverse_arguments(self) -> dict:
        """The keyword arguments for the selected ForceFinder inverse method"""
        if self.ise_technique == "manual_inverse":
            arguments = {"method": self.method}
            if self.method == "threshold":
                arguments["cond_num_threshold"] = self.cond_num_threshold
            elif self.method == "tikhonov":
                arguments["regularization_parameter"] = self.regularization_parameter
            elif self.method == "truncation":
                arguments["num_retained_values"] = self.num_retained_values
        elif self.ise_technique == "auto_tikhonov_by_l_curve":
            arguments = {
                "number_regularization_values": self.number_regularization_values,
                "l_curve_type": self.l_curve_type,
                "optimality_condition": self.optimality_condition,
            }
        elif self.ise_technique == "auto_truncation_by_l_curve":
            arguments = {
                "l_curve_type": self.l_curve_type,
                "optimality_condition": self.optimality_condition,
                "curvature_method": self.curvature_method,
            }
        else:
            raise ValueError(f"Unknown ForceFinder inverse method {self.ise_technique}")
        # Rattlesnake already gives the control law transformed quantities, so
        # the source-path-receiver is built without transformations (ForceFinder
        # then uses identity matrices).  use_transformation stays True because
        # ForceFinder 0.2.2's match_trace_update fails on full CPSD matrices
        # when it is False.
        arguments["use_transformation"] = True
        arguments["use_buzz"] = self.use_buzz and self.sysid_response_cpsd is not None
        return arguments

    def build_source_path_receiver(self, transfer_function: np.ndarray):
        """Builds a ForceFinder PowerSourcePathReceiver from Rattlesnake's arrays

        Parameters
        ----------
        transfer_function : np.ndarray
            Transfer functions with shape (frequency lines, control channels,
            drives).

        Returns
        -------
        forcefinder.PowerSourcePathReceiver
            The source-path-receiver model with the specification as the target
            response and, if available, the system identification response CPSD
            as the buzz CPSD.
        """
        number_lines, number_responses, number_references = transfer_function.shape
        frequencies = self.environment_metadata.frequency_spacing * np.arange(number_lines)
        responses = coordinate_array(np.arange(number_responses) + RESPONSE_NODE_OFFSET, 1)
        references = coordinate_array(
            np.arange(number_references) + REFERENCE_NODE_OFFSET, 1
        )
        response_pairs = outer_product(responses, responses)

        frfs = data_array(
            FunctionTypes.FREQUENCY_RESPONSE_FUNCTION,
            frequencies,
            np.moveaxis(transfer_function, 0, -1),
            outer_product(responses, references),
        )
        target_response = data_array(
            FunctionTypes.POWER_SPECTRAL_DENSITY,
            frequencies,
            np.moveaxis(self.specification, 0, -1),
            response_pairs,
        )
        buzz_cpsd = None
        if self.sysid_response_cpsd is not None:
            buzz_cpsd = data_array(
                FunctionTypes.POWER_SPECTRAL_DENSITY,
                frequencies,
                np.moveaxis(self.sysid_response_cpsd, 0, -1),
                response_pairs,
            )
        return ff.PowerSourcePathReceiver(
            frfs=frfs, target_response=target_response, buzz_cpsd=buzz_cpsd
        )

    def compute_drive_cpsd(self, transfer_function: np.ndarray) -> np.ndarray:
        """Runs the selected ForceFinder inverse and returns the drive CPSD

        Returns
        -------
        np.ndarray
            Drive CPSD with shape (frequency lines, drives, drives).  Lines
            where the inverse is undefined (for example, outside the
            specification band) are set to zero.
        """
        spr = self.build_source_path_receiver(transfer_function)
        arguments = self.inverse_arguments()
        getattr(spr, self.ise_technique)(**arguments)
        if self.match_trace:
            spr.match_trace_update(use_transformation=arguments["use_transformation"])
        references = coordinate_array(
            np.arange(transfer_function.shape[2]) + REFERENCE_NODE_OFFSET, 1
        )
        force = spr.force[outer_product(references, references)].ordinate
        self.source_path_receiver = spr
        return np.nan_to_num(np.moveaxis(force, -1, 0))

    # endregion

    # region Control law
    def system_id_update(self, sysid_data, frames=None, total_frames=None):
        super().system_id_update(sysid_data, frames, total_frames)
        self.drive_cpsd = self.compute_drive_cpsd(self.transfer_function)

    def control(
        self,
        transfer_function,
        multiple_coherence,
        frames,
        total_frames,
        last_response_cpsd=None,
        last_output_cpsd=None,
    ):
        super().control(
            transfer_function,
            multiple_coherence,
            frames,
            total_frames,
            last_response_cpsd,
            last_output_cpsd,
        )
        if self.drive_cpsd is None:
            self.drive_cpsd = self.compute_drive_cpsd(self.transfer_function)
        if (
            not self.match_trace
            or self.last_output_cpsd is None
            or self.last_response_cpsd is None
        ):
            return self.drive_cpsd
        # Closed loop: scale the last drives by the ratio of the specification
        # trace to the measured response trace at each frequency line
        trace_ratio = np.einsum("ijj->i", self.specification) / np.einsum(
            "ijj->i", self.last_response_cpsd
        )
        trace_ratio = np.nan_to_num(np.real(trace_ratio))
        return self.last_output_cpsd * trace_ratio[:, np.newaxis, np.newaxis]

    # endregion
