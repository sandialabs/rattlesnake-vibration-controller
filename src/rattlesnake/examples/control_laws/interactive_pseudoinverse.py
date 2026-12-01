# -*- coding: utf-8 -*-
"""
This is an example problem showing how the Interactive Control works.  It
performs a simple pseudoinverse control and allows you to interactively adjust
the RCOND parameter.

The starting RCOND value is a typed parameter of PseudoinverseComputation, so
it is set in the control law selection dialog.

Created on Mon Dec 16 07:18:19 2024

@author: dprohe
"""

import os

from rattlesnake.control_laws.abstract_control_law import RandomControlData
from rattlesnake.control_laws.abstract_interactive_control_law import (
    AbstractInteractiveControlUI,
    AbstractInteractiveControlClass,
)
from rattlesnake.environment.environment_utilities import EnvironmentType
from rattlesnake.utilities import VerboseMessageQueue, rms_csd

import numpy as np

from qtpy import uic


class PseudoinverseUI(AbstractInteractiveControlUI):
    def __init__(
        self,
        log_name,
        environment_command_queue,
        interactive_control_law_window,
        parent_ui_class,
        hardware_metadata,
        environment_metadata,
    ):
        super().__init__(
            log_name,
            environment_command_queue,
            interactive_control_law_window,
            parent_ui_class,
            hardware_metadata,
            environment_metadata,
        )
        uic.loadUi(
            os.path.join(os.path.split(__file__)[0], "interactive_pseudoinverse.ui"), self.window
        )
        self.window.setWindowTitle("The ULTIMATE Control Law")
        self.rcond_map = np.logspace(-9, 0, 1001)
        # Start the slider at the rcond chosen in the control law selection dialog
        control_parameters = environment_metadata.control_script_data.control_parameters or {}
        try:
            rcond = float(control_parameters.get("rcond", self.rcond_map[0]))
            index = np.argmin(abs(rcond - self.rcond_map))
        except (TypeError, ValueError):
            index = 0
        self.window.rcond_slider.setValue(index)
        self.slider_callback()
        self.window.rcond_slider.valueChanged.connect(self.slider_callback)
        self.window.update_control_button.clicked.connect(self.send_parameters)

    def slider_callback(self, value=None):
        self.window.rcond_label.setText(f"rcond = {self.rcond:.3e}")
        if self.window.auto_update_control_checkbox.isChecked():
            self.send_parameters()

    @property
    def rcond(self):
        index = self.window.rcond_slider.value()
        return self.rcond_map[index]

    def collect_parameters(self):
        return {"rcond": self.rcond}

    def update_ui_control(self, control_results: dict):
        rms_input_level = control_results["rms_input_level"]
        self.window.levels_label.setText(
            "Levels = " + ", ".join(f"{v:.3e}" for v in rms_input_level)
        )

    def update_ui_sysid(self, sysid_data):
        self.window.levels_label.setText("Got System ID Data!  I'm not going to use it though.")


class PseudoinverseComputation(AbstractInteractiveControlClass):
    def __init__(
        self,
        environment_metadata,
        hardware_metadata,
        sysid_metadata,
        sysid_data,
        gui_update_queue: VerboseMessageQueue,
        environment_type: EnvironmentType = EnvironmentType.RANDOM,
        rcond: float = 1e-15,
    ):
        super().__init__(
            environment_type,
            environment_metadata,
            hardware_metadata,
            sysid_metadata,
            sysid_data,
            gui_update_queue,
        )
        self.rcond = rcond
        self.output = None

    def control(self, control_data: RandomControlData) -> np.ndarray:
        # Perform the control
        tf_pinv = np.linalg.pinv(control_data.transfer_function, rcond=self.rcond)
        self.output = tf_pinv @ self.specification @ tf_pinv.conjugate().transpose(0, 2, 1)
        self.send_results()
        return self.output

    def update_parameters(self, parameters=dict):
        self.rcond = parameters["rcond"]

    @staticmethod
    def get_ui_class():
        return PseudoinverseUI

    def collect_results(self):
        return {"rms_input_level": rms_csd(self.output, self.frequency_spacing)}
