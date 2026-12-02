# -*- coding: utf-8 -*-
"""
Default control laws for the random vibration environment.

This module is loaded by name (see DEFAULT_CONTROL_SCRIPT in
random_vibration_sys_id_environment.py) when no custom control script is
specified.  pseudoinverse_control is selected by default.

Each control law is a self-contained class inheriting from
AbstractControlClass, so any one of them can be copied as a starting point for
a new control law.  The class names are kept lowercase so that existing
configurations that refer to them by name keep working.

Example control laws for writing your own can be found in
rattlesnake/examples/control_laws/control_laws.py.
"""

# pylint: disable=invalid-name

import numpy as np

from rattlesnake.control_laws.abstract_control_law import AbstractControlClass
from rattlesnake.environment.environment_utilities import EnvironmentType


class pseudoinverse_control(AbstractControlClass):
    """
    A control law that simply performs a pseudoinverse on the transfer function
    matrix and pre- and post-multiplies the specification by that inverse via
    the formula Gvv = H^+ Gxx (H^*)^+.

    Parameters
    ----------
    rcond : float
        Singular value cutoff for the pseudoinverse.  The default is 1e-15.
    """

    def __init__(
        self,
        *args,
        environment_type: EnvironmentType = EnvironmentType.RANDOM,
        rcond: float = 1e-15,
        **kwargs,
    ):
        self.rcond = rcond

        super().__init__(*args, environment_type=environment_type, **kwargs)

    def control(
        self,
        transfer_function,
        multiple_coherence,
        frames,
        total_frames,
        last_response_cpsd=None,
        last_output_cpsd=None,
    ):
        # Store the latest control data to the properties
        super().control(
            transfer_function,
            multiple_coherence,
            frames,
            total_frames,
            last_response_cpsd,
            last_output_cpsd,
        )
        # Invert the transfer function using the pseudoinverse
        tf_pinv = np.linalg.pinv(self.transfer_function, self.rcond)
        # Return the least squares solution for the new output CPSD
        return tf_pinv @ self.specification @ tf_pinv.conjugate().transpose(0, 2, 1)


class match_trace_pseudoinverse(AbstractControlClass):
    """
    A control law that initially performs a pseudoinverse on the transfer function
    matrix and pre- and post-multiplies the specification by that inverse
    via the formula Gvv = H^+ Gxx (H^*)^+.  On subsequent iterations, it will scale
    the output at each frequency line up or down depending on if the frequency line
    is on average higher or low.  This is equivalent to matching the "trace" (sum of
    the diagonal) of the CPSD specification in a closed-loop fashion.

    Parameters
    ----------
    rcond : float
        Singular value cutoff for the pseudoinverse.  The default is 1e-15.
    """

    def __init__(
        self,
        *args,
        environment_type: EnvironmentType = EnvironmentType.RANDOM,
        rcond: float = 1e-15,
        **kwargs,
    ):
        # rcond is keyword-only, so the control law selector shows it as a
        # parameter and the environment passes it as a keyword argument
        self.rcond = rcond
        super().__init__(*args, environment_type=environment_type, **kwargs)

    def control(
        self,
        transfer_function,
        multiple_coherence,
        frames,
        total_frames,
        last_response_cpsd=None,
        last_output_cpsd=None,
    ):
        # Store the latest control data to the properties
        super().control(
            transfer_function,
            multiple_coherence,
            frames,
            total_frames,
            last_response_cpsd,
            last_output_cpsd,
        )
        # If it's the first time through, do the actual control
        if self.last_output_cpsd is None:
            # Invert the transfer function using the pseudoinverse
            tf_pinv = np.linalg.pinv(self.transfer_function, self.rcond)
            # Return the least squares solution for the new output CPSD
            output = (
                tf_pinv @ self.specification @ tf_pinv.conjugate().transpose(0, 2, 1)
            )
        else:
            # Scale the last output cpsd by the trace ratio between spec and last response
            trace_ratio = np.einsum("ijj->i", self.specification) / np.einsum(
                "ijj->i", self.last_response_cpsd
            )
            trace_ratio[np.isnan(trace_ratio)] = 0
            output = self.last_output_cpsd * trace_ratio[:, np.newaxis, np.newaxis]
        return output


class buzz_control(AbstractControlClass):
    """
    A control law that updates the coherence and phase of the specification
    with the coherence and phase derived from the system identification phase.
    It then simply performs a pseudoinverse on the transfer function
    matrix and pre- and post-multiplies the updated specification by that inverse
    via the formula Gvv = H^+ Gxx (H^*)^+.

    The modified specification is computed once each time new system
    identification data is received, rather than every control iteration.

    Parameters
    ----------
    rcond : float
        Singular value cutoff for the pseudoinverse.  The default is 1e-15.
    """

    def __init__(
        self,
        *args,
        environment_type: EnvironmentType = EnvironmentType.RANDOM,
        rcond: float = 1e-15,
        **kwargs,
    ):
        self.rcond = rcond
        self.modified_specification = None

        super().__init__(*args, environment_type=environment_type, **kwargs)

    def system_id_update(self, sysid_data, frames=None, total_frames=None):
        # Store the system identification data to the properties
        super().system_id_update(sysid_data, frames, total_frames)
        # Create a new specification using the autospectra from the original and
        # phase and coherence of the buzz_cpsd
        self.modified_specification = self.match_coherence_phase(
            self.specification, self.sysid_response_cpsd
        )

    def control(
        self,
        transfer_function,
        multiple_coherence,
        frames,
        total_frames,
        last_response_cpsd=None,
        last_output_cpsd=None,
    ):
        # Store the latest control data to the properties
        super().control(
            transfer_function,
            multiple_coherence,
            frames,
            total_frames,
            last_response_cpsd,
            last_output_cpsd,
        )
        # Invert the transfer function using the pseudoinverse
        tf_pinv = np.linalg.pinv(self.transfer_function, self.rcond)
        # Return the least squares solution for the new output CPSD
        return (
            tf_pinv
            @ self.modified_specification
            @ tf_pinv.conjugate().transpose(0, 2, 1)
        )

    def cpsd_coherence(self, cpsd):
        num = np.abs(cpsd) ** 2
        den = (
            cpsd[:, np.newaxis, np.arange(cpsd.shape[1]), np.arange(cpsd.shape[2])]
            * cpsd[:, np.arange(cpsd.shape[1]), np.arange(cpsd.shape[2]), np.newaxis]
        )
        den[den == 0.0] = 1  # Set to 1
        return np.real(num / den)

    def cpsd_phase(self, cpsd):
        return np.angle(cpsd)

    def cpsd_from_coh_phs(self, asd, coh, phs):
        return np.exp(phs * 1j) * np.sqrt(
            coh * asd[:, :, np.newaxis] * asd[:, np.newaxis, :]
        )

    def cpsd_autospectra(self, cpsd):
        return np.einsum("ijj->ij", cpsd)

    def match_coherence_phase(self, cpsd_original, cpsd_to_match):
        coh = self.cpsd_coherence(cpsd_to_match)
        phs = self.cpsd_phase(cpsd_to_match)
        asd = self.cpsd_autospectra(cpsd_original)
        return self.cpsd_from_coh_phs(asd, coh, phs)
