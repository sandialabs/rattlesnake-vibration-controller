# -*- coding: utf-8 -*-
"""
This file defines an interface to the NIDAQmx hardware, and is used to set up
and interact with read and write tasks on the hardware.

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

import time
from typing import List
import multiprocessing as mp

import netCDF4 as nc4
import openpyxl
import nidaqmx as ni
import nidaqmx.constants as nic
import nidaqmx.stream_readers as ni_read
import nidaqmx.stream_writers as ni_write
import numpy as np

from rattlesnake.utilities import RattlesnakeError
from rattlesnake.hardware.abstract_hardware import (
    HardwareMetadata,
    HardwareAcquisition,
    HardwareOutput,
)
from rattlesnake.hardware.hardware_utilities import HardwareType, Channel
from rattlesnake.user_interface.ui_utilities import HardwareAssistModules

BUFFER_SIZE_FACTOR = 3
HARDWARE_TYPE = HardwareType.NI_DAQMX


# region Metadata
class NIDAQmxMetadata(HardwareMetadata):
    def __init__(
        self,
        channel_list: List[Channel],
        sample_rate: int,
        time_per_read: float,
        time_per_write: float,
        task_trigger,
        output_trigger_generator,
    ):
        super().__init__(
            HARDWARE_TYPE,
            channel_list,
            sample_rate,
            time_per_read,
            time_per_write,
        )

        self.task_trigger = task_trigger
        self.output_trigger_generator = output_trigger_generator

        self._system = ni.system.System()
        self._devices = self._system.devices

        # Build dictionaries of valid inputs
        self._device_names = []
        self._device_input_channels = {}
        self._device_output_channels = {}
        self._ai_voltage_range = {}
        self._ao_voltage_range = {}
        self._excitation_current = {}
        for device in self._devices:
            device_name = device.name
            self._device_names.append(device_name)
            input_channels = []
            for ai_channel in device.ai_physical_chans:
                # Strip channel name of device name
                channel_name = ai_channel.name
                if channel_name.startswith(device_name):
                    channel_name = channel_name[len(device_name) :]
                    channel_name = channel_name.lstrip("/")
                input_channels.append(channel_name)
            output_channels = []
            for ao_channel in device.ao_physical_chans:
                # Strip channel name of device name
                channel_name = ao_channel.name
                if channel_name.startswith(device_name):
                    channel_name = channel_name[len(device_name) :]
                    channel_name = channel_name.lstrip("/")
                output_channels.append(channel_name)

            ai_voltage_range = device.ai_voltage_rngs
            ao_voltage_range = device.ao_voltage_rngs
            excitation_current = [
                str(current) for current in device.ai_current_int_excit_discrete_vals
            ]

            self._device_input_channels[device_name] = input_channels
            self._device_output_channels[device_name] = output_channels
            self._ai_voltage_range[device_name] = ai_voltage_range
            self._ao_voltage_range[device_name] = ao_voltage_range
            self._excitation_current[device_name] = excitation_current
        self._engineering_units = {
            "Acceleration": ["g", "m/s^2", "in/s^2", "m/s2", "in/s2"],
            "Force": ["lbs", "n"],
            "Voltage": ["V"],
        }
        self._coupling = {
            "Acceleration": ["AC", "ICP", "IEPE"],
            "Force": ["AC", "ICP", "IEPE"],
            "Voltage": ["DC", "NONE"],
        }

    # region Validation
    def validate(self):
        super().validate()
        for row, channel in enumerate(self.channel_list):
            if channel.physical_device not in self.valid_physical_devices:
                raise RattlesnakeError(
                    f"Invalid physical device in channel table row {row+1}"
                )
            if channel.physical_channel not in self.valid_input_channels(
                channel.physical_device
            ):
                raise RattlesnakeError(
                    f"Invalid physical channel in channel table row {row+1}"
                )

            channel_type = self.normalize_channel_type(channel.channel_type)
            if channel_type is None:
                raise RattlesnakeError(
                    f"Invalid channel type in channel table row {row+1}. Valid "
                    "channel types include 'Acceleration', 'Force', 'Voltage'"
                )

            unit = str(channel.unit).lower()
            valid_accel_units = ("g", "gs", "in/s2", "in/s^2", "m/s^2", "m/s2")
            if channel_type == "Acceleration" and unit.lower() not in valid_accel_units:
                raise RattlesnakeError(
                    f"Invalid unit in channel table row {row + 1}. Acceleration "
                    f"channels must be one of {valid_accel_units}."
                )
            elif channel_type == "Force" and unit not in (
                "lb",
                "pound",
                "pounds",
                "lbf",
                "lbs",
                "lbfs",
                "n",
                "newton",
                "newtons",
                "ns",
            ):
                raise RattlesnakeError(
                    f"Invalid unit in channel table row {row+1}. Force channels "
                    "must be in 'lbs' or 'N'"
                )

            try:
                sensitivity = float(channel.sensitivity)
            except (TypeError, ValueError):
                raise RattlesnakeError(
                    f"Invalid sensitivity in channel table row {row+1}"
                )
            sensitivity_min, sensitivity_max = self.valid_sensitivity(channel_type)
            if not (sensitivity_min <= sensitivity <= sensitivity_max):
                raise RattlesnakeError(
                    f"Sensitivity out of range in channel table row {row+1}. Must "
                    f"be between {sensitivity_min} and {sensitivity_max}"
                )

            try:
                minimum_value = float(channel.minimum_value)
            except (TypeError, ValueError):
                raise RattlesnakeError(
                    f"Invalid minimum value in channel table row {row+1}"
                )
            try:
                maximum_value = float(channel.maximum_value)
            except (TypeError, ValueError):
                raise RattlesnakeError(
                    f"Invalid maximum value in channel table row {row+1}"
                )
            if minimum_value >= maximum_value:
                raise RattlesnakeError(
                    "Minimum value must be less than maximum value in channel "
                    f"table row {row+1}"
                )
            device_min_voltage = float(
                self.valid_min_voltage(
                    channel.physical_device, channel.feedback_device
                )[0]
            )
            device_max_voltage = float(
                self.valid_max_voltage(
                    channel.physical_device, channel.feedback_device
                )[0]
            )
            if minimum_value < device_min_voltage or maximum_value > device_max_voltage:
                raise RattlesnakeError(
                    f"Minimum/maximum value out of range in channel table row "
                    f"{row+1}. Must be between {device_min_voltage} and "
                    f"{device_max_voltage} V"
                )

            if channel.coupling is not None and str(
                channel.coupling
            ).upper() not in self.valid_coupling(channel_type):
                raise RattlesnakeError(
                    f"Invalid coupling in channel table row {row+1}. Valid "
                    f"coupling options include {self.valid_coupling(channel_type)}"
                )

            excitation_source = str(channel.excitation_source).strip().lower()
            if excitation_source in ("", "none", "nan"):
                excitation_source = "none"
            elif excitation_source != "internal":
                raise RattlesnakeError(
                    f"Invalid excitation source in channel table row {row+1}. "
                    "Valid excitation sources include 'Internal' or blank"
                )
            if excitation_source == "internal":
                valid_excitation = self.valid_current_excitation(
                    channel.physical_device, "Internal"
                )
                if str(channel.excitation) not in valid_excitation:
                    raise RattlesnakeError(
                        f"Invalid excitation current in channel table row "
                        f"{row+1}. Valid values include {valid_excitation}"
                    )

            feedback_device = channel.feedback_device
            has_feedback = (
                feedback_device is not None
                and str(feedback_device).strip() != ""
                and not str(feedback_device).strip().startswith("#")
            )
            if has_feedback:
                if feedback_device not in self.valid_physical_devices:
                    raise RattlesnakeError(
                        f"Invalid feedback device in channel table row {row+1}"
                    )
                if channel.feedback_channel not in self.valid_output_channels(
                    feedback_device
                ):
                    raise RattlesnakeError(
                        f"Invalid feedback channel in channel table row {row+1}"
                    )

    @staticmethod
    def normalize_channel_type(channel_type):
        channel_type_str = str(channel_type).strip().lower()
        if channel_type_str in ("accelerometer", "acceleration", "accel"):
            return "Acceleration"
        elif channel_type_str == "force":
            return "Force"
        elif channel_type_str in ("voltage", "volt"):
            return "Voltage"
        return None

    @property
    def assist_mode_modules(self):
        assist_mode_modules = super().assist_mode_modules

        assist_mode_modules["sensitivity"] = HardwareAssistModules.SPINBOX
        assist_mode_modules["unit"] = HardwareAssistModules.COMBOBOX
        assist_mode_modules["physical_device"] = HardwareAssistModules.COMBOBOX
        assist_mode_modules["physical_channel"] = HardwareAssistModules.COMBOBOX
        assist_mode_modules["channel_type"] = HardwareAssistModules.COMBOBOX
        assist_mode_modules["minimum_value"] = HardwareAssistModules.COMBOBOX
        assist_mode_modules["maximum_value"] = HardwareAssistModules.COMBOBOX
        assist_mode_modules["coupling"] = HardwareAssistModules.COMBOBOX
        assist_mode_modules["excitation_source"] = HardwareAssistModules.COMBOBOX
        assist_mode_modules["excitation"] = HardwareAssistModules.COMBOBOX
        assist_mode_modules["feedback_device"] = HardwareAssistModules.COMBOBOX
        assist_mode_modules["feedback_channel"] = HardwareAssistModules.COMBOBOX
        return assist_mode_modules

    def valid_channel_dict(self, channel):
        valid_dict = super().valid_channel_dict(channel)

        valid_dict["sensitivity"] = self.valid_sensitivity(channel.channel_type)
        valid_dict["unit"] = self.valid_engineering_units(channel.channel_type)
        valid_dict["physical_device"] = self.valid_physical_devices
        valid_dict["physical_channel"] = self.valid_input_channels(
            channel.physical_device
        )
        valid_dict["channel_type"] = self.valid_channel_types
        valid_dict["minimum_value"] = self.valid_min_voltage(
            channel.physical_device, channel.feedback_device
        )
        valid_dict["maximum_value"] = self.valid_max_voltage(
            channel.physical_device, channel.feedback_device
        )
        valid_dict["coupling"] = self.valid_coupling(channel.channel_type)
        valid_dict["excitation_source"] = self.valid_excitation_sources
        valid_dict["excitation"] = self.valid_current_excitation(
            channel.physical_device, channel.excitation_source
        )
        valid_dict["feedback_device"] = self.valid_physical_devices
        valid_dict["feedback_channel"] = self.valid_output_channels(
            channel.feedback_device
        )

        return valid_dict

    @property
    def valid_channel_types(self):
        valid_channel_types = ["Acceleration", "Force", "Voltage"]
        return valid_channel_types

    @property
    def valid_physical_devices(self):
        valid_physical_device = self._device_names.copy()
        return valid_physical_device

    @property
    def valid_excitation_sources(self):
        valid_excitation_source = ["", "Internal"]

        return valid_excitation_source

    def valid_coupling(self, channel_type: str = ""):
        if channel_type in list(self._coupling.keys()):
            valid_coupling = self._coupling[channel_type]
        else:
            valid_coupling = [""]
        return valid_coupling

    def valid_sensitivity(self, channel_type: str = ""):
        if str(channel_type).lower() == "voltage":
            valid_sensitivity = [0, 1000]
        else:
            valid_sensitivity = [-1000000, 1000000]
        return valid_sensitivity

    def valid_engineering_units(self, channel_type: str = ""):
        if channel_type in list(self._engineering_units.keys()):
            valid_engineering_units = self._engineering_units[channel_type]
        else:
            valid_engineering_units = []
        return valid_engineering_units

    def valid_input_channels(self, device_name: str = ""):
        if device_name in self._device_names:
            valid_input_channels = self._device_input_channels[device_name]
        else:
            valid_input_channels = []
        return valid_input_channels

    def valid_output_channels(self, device_name: str = ""):
        if device_name in self._device_names:
            valid_output_channels = self._device_output_channels[device_name]
        else:
            valid_output_channels = []
        return valid_output_channels

    def valid_current_excitation(
        self, device_name: str = "", excitation_source: str = ""
    ):
        # If valid device and internal excitation source, check available values
        if device_name in self._device_names:
            if excitation_source == "Internal":
                return self._excitation_current[device_name]

        return [""]

    def valid_min_voltage(self, physical_device: str = "", feedback_device: str = ""):
        if physical_device in self._device_names:
            ai_range = self._ai_voltage_range[physical_device]
            ai_min = min(ai_range) if ai_range else 0
            if feedback_device in self._device_names:
                ao_range = self._ao_voltage_range[feedback_device]
                ao_min = (
                    min(ao_range) if ao_range else ai_min
                )  # if no output, default to ai voltage
            else:
                ao_min = ai_min
            min_voltage = max([ai_min, ao_min])
        else:
            min_voltage = 0

        try:
            min_voltage = str(min_voltage)
        except ValueError:
            min_voltage = str(0)

        return [min_voltage]

    def valid_max_voltage(self, physical_device: str = "", feedback_device: str = ""):
        if physical_device in self._device_names:
            ai_range = self._ai_voltage_range[physical_device]
            ai_max = max(ai_range) if ai_range else 0
            if feedback_device in self._device_names:
                ao_range = self._ao_voltage_range[feedback_device]
                ao_max = (
                    max(ao_range) if ao_range else ai_max
                )  # if no output, default to ai voltage
            else:
                ao_max = ai_max
            max_voltage = min([ai_max, ao_max])
        else:
            max_voltage = 0

        try:
            max_voltage = str(max_voltage)
        except ValueError:
            max_voltage = str(0)

        return [max_voltage]

    def default_current_excitaton(self, excitation_source: str = ""):
        if excitation_source == "Internal":
            default_current_excitation = "0.004"
        else:
            default_current_excitation = ""
        return default_current_excitation

    # endregion

    # region Loading
    def save_metadata_to_netcdf(self, netcdf_dataset: nc4.Dataset):
        super().save_metadata_to_netcdf(netcdf_dataset)

        netcdf_dataset.task_trigger = self.task_trigger
        netcdf_dataset.output_trigger_generator = (
            ""
            if self.output_trigger_generator is None
            else self.output_trigger_generator
        )

    @classmethod
    def load_metadata_from_netcdf(cls, netcdf_dataset: nc4.Dataset):
        (
            hardware_type,
            channel_list,
            sample_rate,
            time_per_read,
            time_per_write,
            output_oversample,
        ) = super().load_metadata_from_netcdf(netcdf_dataset)

        task_trigger = netcdf_dataset.task_trigger
        output_trigger_generator = (
            None
            if netcdf_dataset.output_trigger_generator == ""
            else netcdf_dataset.output_trigger_generator
        )

        return cls(
            channel_list,
            sample_rate,
            time_per_read,
            time_per_write,
            task_trigger,
            output_trigger_generator,
        )

    def save_metadata_to_workbook(self, workbook: openpyxl.workbook.workbook.Workbook):
        super().save_metadata_to_workbook(workbook)

        hardware_worksheet = workbook["Hardware"]
        hardware_worksheet.cell(8, 2, self.task_trigger)
        hardware_worksheet.cell(9, 2, self.output_trigger_generator)

    @classmethod
    def load_metadata_from_workbook(cls, workbook: openpyxl.workbook.workbook.Workbook):
        (
            hardware_type,
            channel_list,
            sample_rate,
            time_per_read,
            time_per_write,
            output_oversample,
        ) = super().load_metadata_from_workbook(workbook)

        task_trigger = None
        output_trigger_generator = None

        hardware_worksheet = workbook["Hardware"]
        for row in hardware_worksheet.rows:
            name = str(row[0].value).lower().strip().replace(" ", "_")
            value = row[1].value
            if value is None or value == "":
                continue
            match name:
                case "task_trigger":
                    task_trigger = value
                case "task_trigger_output_channel":
                    output_trigger_generator = value
                case _:
                    continue

        return cls(
            channel_list,
            sample_rate,
            time_per_read,
            time_per_write,
            task_trigger,
            output_trigger_generator,
        )

    # endregion


# endregion


# region Acqusition
class NIDAQmxAcquisition(HardwareAcquisition):
    """Class defining the interface between the controller and NI hardware

    This class defines the interfaces between the controller and National
    Instruments Hardware that runs the NI-DAQmx library.  It is run by the
    Acquisition process, and must define how to get data from the test
    hardware into the controller."""

    def __init__(self, ping_alive_event: mp.synchronize.Event = None, queue=None):
        """
        Constructs the NIDAQmx Acquisition class and specifies values to null.
        """
        self.tasks = None
        self.channel_task_map = None
        self.read_datas = None
        self.read_data = None
        self.readers = None
        self.acquisition_delay = None
        self.read_triggers = None
        self.has_printed_read_statement = False
        self.trigger_output_task = None
        self.test_data = None

    def initialize_hardware(self, metadata: NIDAQmxMetadata):
        self.task_trigger = metadata.task_trigger
        self.output_trigger_generator = metadata.output_trigger_generator
        self.create_response_channels(metadata.channel_list)
        self.set_parameters(metadata)
        self.test_data = metadata

    def create_response_channels(self, channel_data: List[Channel]):
        """Method to set up response channels

        This function takes channels from the supplied list of channels and
        creates analog inputs on the hardware.

        Parameters
        ----------
        channel_data : List[Channel] :
            A list of ``Channel`` objects defining the channels in the test

        """
        physical_devices = list(
            set(channel.physical_device for channel in channel_data)
        )
        device_tasks = {}
        extra_task_index = 1
        task_names = set([])
        for device in physical_devices:
            if self.task_trigger == 0:
                chassis_number = "all"
            else:
                d = ni.system.device.Device(device)
                try:
                    chassis_number = f"P{d.pxi_chassis_num}"
                except ni.DaqError:
                    try:
                        chassis_number = f"C{d.compact_daq_chassis_device.name}"
                    except ni.DaqError:
                        chassis_number = f"E{extra_task_index}"
                        extra_task_index += 1
            device_tasks[device] = chassis_number
            task_names.add(chassis_number)
        task_names = list(task_names)
        print(f"Input Tasks: {task_names}")
        print("  P: PXI, C: CDAQ, E: Other,  All: All devices on one task")
        self.tasks = [ni.Task() for name in task_names]
        self.read_triggers = [None for name in task_names]
        self.channel_task_map = [[] for name in task_names]
        index = 0
        for channel in channel_data:
            task_name = device_tasks[channel.physical_device]
            task_index = task_names.index(task_name)
            self.channel_task_map[task_index].append(index)
            if self.task_trigger != 0:
                if self.read_triggers[task_index] is None:
                    try:
                        chassis_device = ni.system.device.Device(
                            channel.physical_device
                        ).compact_daq_chassis_device
                        pfi_terminals = [
                            trigger
                            for trigger in chassis_device.terminals
                            if "/PFI0" in trigger
                        ]
                        print(f"PFI Terminals on CDAQ Device:\n{pfi_terminals}")
                        self.read_triggers[task_index] = pfi_terminals[0]
                    except ni.DaqError:
                        self.read_triggers[task_index] = (
                            "/" + channel.physical_device.strip() + "/PFI0"
                        )
            index += 1
            self._create_channel(channel, task_index)
        print(f"Input Mapping: {self.channel_task_map}")

    def set_parameters(self, test_data: NIDAQmxMetadata):
        """Method to set up sampling rate and other test parameters

        This function sets the clock configuration on the NIDAQmx hardware.

        Parameters
        ----------
        test_data : HardwareMetadata :
            A container containing the data acquisition parameters for the
            controller set by the user.

        """
        self.readers = []
        self.read_datas = []
        self.acquisition_delay = BUFFER_SIZE_FACTOR * test_data.samples_per_write
        self.read_data = np.zeros(
            (len(test_data.channel_list), test_data.samples_per_read)
        )
        for i, (task, trigger) in enumerate(zip(self.tasks, self.read_triggers)):
            task.timing.cfg_samp_clk_timing(
                test_data.sample_rate,
                sample_mode=nic.AcquisitionType.CONTINUOUS,
                samps_per_chan=test_data.samples_per_read,
            )
            task.in_stream.wait_mode = nic.WaitMode.POLL
            if trigger is not None:
                task.triggers.start_trigger.dig_edge_src = trigger
                task.triggers.start_trigger.dig_edge_edge = ni.constants.Edge.RISING
                task.triggers.start_trigger.trig_type = (
                    ni.constants.TriggerType.DIGITAL_EDGE
                )
                print(f"Acquisition Task {i} Trigger {trigger}")
            self.readers.append(ni_read.AnalogMultiChannelReader(task.in_stream))
            self.read_datas.append(
                np.zeros((len(task.ai_channels), test_data.samples_per_read))
            )

            print(
                f"Acquisition Task {i} Actual Sample Rate: {task.timing.samp_clk_rate}"
            )

    def start(self):
        """Start acquiring data"""
        for task in self.tasks:
            task.start()
        if self.task_trigger != 0:
            print("Input is Running, waiting for PFI Trigger")
        self.has_printed_read_statement = False
        # Now we're going to output the signal
        if self.task_trigger == 2:
            print("Creating Triggering Task")
            self.trigger_output_task = ni.Task()
            self.trigger_output_task.ao_channels.add_ao_voltage_chan(
                self.output_trigger_generator, min_val=-3.5, max_val=3.5
            )
            self.trigger_output_task.timing.cfg_samp_clk_timing(
                self.test_data.sample_rate,
                sample_mode=nic.AcquisitionType.CONTINUOUS,
                samps_per_chan=self.test_data.samples_per_write,
            )
            self.trigger_output_task.out_stream.regen_mode = (
                nic.RegenerationMode.ALLOW_REGENERATION
            )
            writer = ni_write.AnalogMultiChannelWriter(
                self.trigger_output_task.out_stream, auto_start=False
            )
            writer.write_many_sample(3 * np.ones((1, 100)))
            print("Starting Triggering Task")
            self.trigger_output_task.start()
            writer.write_many_sample(np.zeros((1, 100)))

    def get_acquisition_delay(self) -> int:
        """
        Get the number of samples between output and acquisition.

        This function returns the number of samples that need to be read to
        ensure that the last output is read by the acquisition.  If there is
        buffering in the output, this delay should be adjusted accordingly.

        Returns
        -------
        int
            Number of samples between when a dataset is written to the output
            and when it has finished playing.

        """
        return self.acquisition_delay

    def read(self):
        """Method to read a frame of data from the controller

        Returns
        -------
        read_data :
            2D Data read from the controller with shape ``n_channels`` x
            ``n_samples``
        """
        for reader, read_data, channel_mapping in zip(
            self.readers, self.read_datas, self.channel_task_map
        ):
            reader.read_many_sample(
                read_data,
                number_of_samples_per_channel=read_data.shape[-1],
                timeout=nic.WAIT_INFINITELY,
            )
            self.read_data[channel_mapping] = read_data
        if not self.has_printed_read_statement:
            print("Input Read Data")
            self.has_printed_read_statement = True
        return self.read_data

    def read_remaining(self):
        """Method to read the rest of the data on the acquisition

        Returns
        -------
        read_data :
            2D Data read from the controller with shape ``n_channels`` x
            ``n_samples``
        """
        remaining_data = []
        for task, reader, channel_mapping in zip(
            self.tasks, self.readers, self.channel_task_map
        ):
            read_data = np.zeros(
                (len(task.ai_channels), task.in_stream.avail_samp_per_chan)
            )
            reader.read_many_sample(
                read_data,
                number_of_samples_per_channel=read_data.shape[-1],
                timeout=nic.WAIT_INFINITELY,
            )
            remaining_data.append(read_data)
        max_samples = max([data.shape[-1] for data in remaining_data])
        read_data = np.zeros((self.read_data.shape[0], max_samples))
        for data, channel_mapping in zip(remaining_data, self.channel_task_map):
            read_data[channel_mapping, : data.shape[-1]] = data
        if not self.has_printed_read_statement:
            print("Input Read Data")
            self.has_printed_read_statement = True
        return read_data

    def stop(self):
        """Method to stop the acquisition"""
        print("Stopping Input Tasks")
        for task in self.tasks:
            task.stop()
        print("Input Tasks Stopped")
        if self.task_trigger == 2:
            print("Stopping Triggering Task")
            self.trigger_output_task.stop()
            print("Closing Triggering Task")
            self.trigger_output_task.close()

    def close(self):
        """Method to close down the hardware"""
        print("Closing Input Tasks")
        if self.tasks is not None:
            for task in self.tasks:
                task.close()
        print("Input Tasks Closed")

    def _create_channel(self, channel_data: Channel, task_index: int):
        """Helper function to construct a channel on the hardware.

        Parameters
        ----------
        channel_data: Channel :
            Channel object specifying the channel parameters.
        task_index: int :
            Index of the task to which the channel should be created

        Returns
        -------
            channel :
                A reference to the NIDAQmx channel created by the function
        """
        physical_channel = (
            channel_data.physical_device + "/" + channel_data.physical_channel
        )
        # Parse the channel structure to make sure datatypes are correct
        # Sensitivity
        try:
            sensitivity = float(channel_data.sensitivity)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"{channel_data.sensitivity} not a valid sensitivity"
            ) from e
        # Minimum Value
        try:
            minimum_value = float(channel_data.minimum_value)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"{channel_data.minimum_value} not a valid minimum value"
            ) from e
        # Maximum Value
        try:
            maximum_value = float(channel_data.maximum_value)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"{channel_data.maximum_value} not a valid maximum value"
            ) from e
        # Channel Type and Units
        if str(channel_data.channel_type).lower() in [
            "accelerometer",
            "acceleration",
            "accel",
        ]:
            channel_type = nic.UsageTypeAI.ACCELERATION_ACCELEROMETER_CURRENT_INPUT
            if str(channel_data.unit).lower() in ["g", "gs"]:
                unit = nic.AccelUnits.G
            elif str(channel_data.unit).lower() in ["m/s^2", "m/s2"]:
                # The NI-DAQmx libraries only take sensitivity in mV/G, so we are just pretending
                # to make it so the data acquisition doesn't put some strange scaling on the data
                # So we'll just call it Gs but put our own unit label on it later.
                unit = nic.AccelUnits.G  # METERS_PER_SECOND_SQUARED
            elif str(channel_data.unit).lower() in ["in/s^2", "in/s2"]:
                # The NI-DAQmx libraries only take sensitivity in mV/G, so we are just pretending
                # to make it so the data acquisition doesn't put some strange scaling on the data
                # So we'll just call it Gs but put our own unit label on it later.
                unit = nic.AccelUnits.G  # INCHES_PER_SECOND_SQUARED
            else:
                raise ValueError(
                    f"Accelerometer units must be in G, in/s^2, or m/s^2, not {channel_data.unit}"
                )
        elif str(channel_data.channel_type).lower() == "force":
            channel_type = nic.UsageTypeAI.FORCE_IEPE_SENSOR
            if str(channel_data.unit).lower() in [
                "lb",
                "pound",
                "pounds",
                "lbf",
                "lbs",
                "lbfs",
            ]:
                unit = nic.ForceUnits.POUNDS
            elif str(channel_data.unit).lower() in ["n", "newton", "newtons", "ns"]:
                unit = nic.ForceUnits.NEWTONS
            else:
                raise ValueError(f"Unrecognized Force Unit {channel_data.unit}")
        elif str(channel_data.channel_type).lower() in ["voltage", "volt"]:
            channel_type = nic.UsageTypeAI.VOLTAGE
            unit = None
        else:
            raise ValueError(
                f"{channel_type} not a valid channel type.  "
                'Must be one of ["acceleration","accelerometer","accel","force","voltage","volt"]'
            )
        # Excitation Source
        if str(channel_data.excitation_source).lower() == "internal":
            excitation_source = nic.ExcitationSource.INTERNAL
            try:
                excitation = float(channel_data.excitation)
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"{channel_data.excitation} not a valid excitation"
                ) from e
        elif str(channel_data.excitation_source).lower() == "none":
            excitation_source = nic.ExcitationSource.NONE
            excitation = 0
        else:
            raise ValueError(
                f"{channel_data.excitation_source} not a valid excitation source.  "
                'Must be one of ["internal","none"]'
            )
        # Now go and create the channel
        if channel_type != nic.UsageTypeAI.VOLTAGE:
            min_val = minimum_value * 1000 / sensitivity
            max_val = maximum_value * 1000 / sensitivity
        else:
            min_val = minimum_value
            max_val = maximum_value
        if channel_type == nic.UsageTypeAI.ACCELERATION_ACCELEROMETER_CURRENT_INPUT:
            try:
                channel = self.tasks[task_index].ai_channels.add_ai_accel_chan(
                    physical_channel,
                    min_val=min_val,
                    max_val=max_val,
                    units=unit,
                    sensitivity=sensitivity,
                    sensitivity_units=nic.AccelSensitivityUnits.M_VOLTS_PER_G,
                    current_excit_source=excitation_source,
                    current_excit_val=excitation,
                )
            except AttributeError:
                channel = self.tasks[task_index].ai_channels.add_ai_accel_chan(
                    physical_channel,
                    min_val=min_val,
                    max_val=max_val,
                    units=unit,
                    sensitivity=sensitivity,
                    sensitivity_units=nic.AccelSensitivityUnits.MILLIVOLTS_PER_G,
                    current_excit_source=excitation_source,
                    current_excit_val=excitation,
                )
        elif channel_type == nic.UsageTypeAI.FORCE_IEPE_SENSOR:
            try:
                channel = self.tasks[task_index].ai_channels.add_ai_force_iepe_chan(
                    physical_channel,
                    min_val=min_val,
                    max_val=max_val,
                    units=unit,
                    sensitivity=sensitivity,
                    sensitivity_units=(
                        nic.ForceIEPESensorSensitivityUnits.M_VOLTS_PER_NEWTON
                        if unit == nic.ForceUnits.NEWTONS
                        else nic.ForceIEPESensorSensitivityUnits.M_VOLTS_PER_POUND
                    ),
                    current_excit_source=excitation_source,
                    current_excit_val=excitation,
                )
            except AttributeError:
                channel = self.tasks[task_index].ai_channels.add_ai_force_iepe_chan(
                    physical_channel,
                    min_val=min_val,
                    max_val=max_val,
                    units=unit,
                    sensitivity=sensitivity,
                    sensitivity_units=(
                        nic.ForceIEPESensorSensitivityUnits.MILLIVOLTS_PER_NEWTON
                        if unit == nic.ForceUnits.NEWTONS
                        else nic.ForceIEPESensorSensitivityUnits.MILLIVOLTS_PER_POUND
                    ),
                    current_excit_source=excitation_source,
                    current_excit_val=excitation,
                )
        elif channel_type == nic.UsageTypeAI.VOLTAGE:
            channel = self.tasks[task_index].ai_channels.add_ai_voltage_chan(
                physical_channel,
                min_val=min_val,
                max_val=max_val,
                units=nic.VoltageUnits.VOLTS,
            )
        else:
            raise ValueError(f"Channel Type Not Implemented: {channel_type}")
        return channel


# endregion


# region Output
class NIDAQmxOutput(HardwareOutput):
    """Class defining the interface between the controller and NI hardware

    This class defines the interfaces between the controller and National
    Instruments Hardware that runs the NI-DAQmx library.  It is run by the
    Output process, and must define how to get data from the controller to the
    output hardware."""

    def __init__(self, ping_alive_event: mp.synchronize.Event = None, queue=None):
        """
        Constructs the NIDAQmx Output class and initializes values to null.
        """
        self.tasks = None
        self.channel_task_map = None
        self.writers = None
        self.write_triggers = None
        self.signal_samples = None
        self.sample_rate = None
        self.buffer_size_factor = BUFFER_SIZE_FACTOR
        self.has_printed_write_statement = False

    def initialize_hardware(self, metadata: NIDAQmxMetadata):
        """
        Initialize the hardware and set up sources and sampling properties

        The function must create channels on the hardware corresponding to
        the sources in the test.  It must also set the sampling rates.

        Parameters
        ----------
        test_data : HardwareMetadata :
            A container containing the data acquisition parameters for the
            controller set by the user.
        channel_data : List[Channel] :
            A list of ``Channel`` objects defining the channels in the test

        Returns
        -------
        None.

        """
        self.task_trigger = metadata.task_trigger
        self.output_trigger_generator = metadata.output_trigger_generator
        self.create_sources(metadata.channel_list)
        self.set_parameters(metadata)
        pass

    def create_sources(self, channel_data: List[Channel]):
        """Method to set up excitation sources

        This function takes channels from the supplied list of channels and
        creates analog outputs on the hardware.

        Parameters
        ----------
        channel_data : List[Channel] :
            A list of ``Channel`` objects defining the channels in the test
        """
        # Get pairs of product_types and physical device names
        task_names = set()
        extra_task_index = 1
        for channel in channel_data:
            if not (channel.feedback_device is None) and not (
                channel.feedback_device.strip() == ""
            ):
                device_name = channel.feedback_device
                device = ni.system.device.Device(device_name)
                try:
                    chassis_number = f"P{device.pxi_chassis_num}"
                except ni.DaqError:
                    try:
                        chassis_number = f"C{device.compact_daq_chassis_device.name}"
                    except ni.DaqError:
                        chassis_number = f"E{extra_task_index}"
                        extra_task_index += 1
                product_name = device.product_type
                task_names.add((chassis_number, product_name))
        task_names = list(task_names)
        print(f"Output Tasks: {task_names}")
        print("  P: PXI, C: CDAQ, E: Other,  All: All devices on one task")
        # Check if it's a CDAQ device

        self.tasks = [ni.Task() for name in task_names]
        self.write_triggers = [None for name in task_names]
        self.channel_task_map = [[] for name in task_names]
        index = 0
        extra_task_index = 1
        for channel in channel_data:
            if not (channel.feedback_device is None) and not (
                (
                    channel.feedback_device.startswith("#")
                    or channel.feedback_device.strip() == ""
                )
            ):
                device_name = channel.feedback_device
                device = ni.system.device.Device(device_name)
                try:
                    chassis_number = f"P{device.pxi_chassis_num}"
                except ni.DaqError:
                    try:
                        chassis_number = f"C{device.compact_daq_chassis_device.name}"
                    except ni.DaqError:
                        chassis_number = f"E{extra_task_index}"
                        extra_task_index += 1
                product_name = device.product_type
                task_index = task_names.index((chassis_number, product_name))
                self.channel_task_map[task_index].append(index)
                index += 1
                if self.write_triggers[task_index] is None:
                    if self.task_trigger == 0:
                        try:
                            chassis_device = ni.system.device.Device(
                                channel.feedback_device
                            ).compact_daq_chassis_device
                            self.write_triggers[task_index] = [
                                trigger
                                for trigger in chassis_device.terminals
                                if "ai/StartTrigger" in trigger
                            ][0]
                        except ni.DaqError:
                            self.write_triggers[task_index] = (
                                "/"
                                + channel_data[0].physical_device.strip()
                                + "/ai/StartTrigger"
                            )
                    else:
                        try:
                            chassis_device = ni.system.device.Device(
                                channel.feedback_device
                            ).compact_daq_chassis_device
                            self.write_triggers[task_index] = [
                                trigger
                                for trigger in chassis_device.terminals
                                if "PFI0" in trigger
                            ][0]
                        except ni.DaqError:
                            self.write_triggers[task_index] = (
                                "/" + channel.feedback_device.strip() + "/PFI0"
                            )
                self._create_channel(channel, task_index)
        print(f"Output Mapping: {self.channel_task_map}")

    def set_parameters(self, test_data: NIDAQmxMetadata):
        """Method to set up sampling rate and other test parameters

        This function sets the clock configuration on the NIDAQmx hardware.

        Parameters
        ----------
        test_data : HardwareMetadata :
            A container containing the data acquisition parameters for the
            controller set by the user.
        """
        self.signal_samples = test_data.samples_per_write
        self.sample_rate = test_data.sample_rate
        self.writers = []
        for i, (task, trigger) in enumerate(zip(self.tasks, self.write_triggers)):
            task.timing.cfg_samp_clk_timing(
                test_data.sample_rate,
                sample_mode=nic.AcquisitionType.CONTINUOUS,
                samps_per_chan=test_data.samples_per_write,
            )
            task.out_stream.regen_mode = nic.RegenerationMode.DONT_ALLOW_REGENERATION
            # task.out_stream.relative_to = nic.WriteRelativeTo.CURRENT_WRITE_POSITION
            task.triggers.start_trigger.dig_edge_src = trigger
            task.triggers.start_trigger.dig_edge_edge = ni.constants.Edge.RISING
            task.triggers.start_trigger.trig_type = (
                ni.constants.TriggerType.DIGITAL_EDGE
            )
            print(f"Output Task {i} Trigger {trigger}")
            task.out_stream.output_buf_size = (
                self.buffer_size_factor * test_data.samples_per_write
            )
            self.writers.append(
                ni_write.AnalogMultiChannelWriter(task.out_stream, auto_start=False)
            )
            print(f"Output Task {i} Actual Sample Rate: {task.timing.samp_clk_rate}")

    def start(self):
        """Method to start acquiring data"""
        for task in self.tasks:
            task.start()
        if self.task_trigger != 0:
            print("Output is Running, waiting for PFI Trigger")

    def write(self, data):
        """Method to write a frame of data

        Parameters
        ----------
        data : np.ndarray
            2D Data to be written to the controller with shape ``n_sources`` x
            ``n_samples``

        """
        for i, writer in enumerate(self.writers):
            writer.write_many_sample(
                data[self.channel_task_map[i]], timeout=nic.WAIT_INFINITELY
            )
        if not self.has_printed_write_statement:
            print("Output Wrote Data")
            self.has_printed_write_statement = True

    def stop(self):
        """Method to stop the output"""
        print("Stopping Output Tasks")
        # Need to output everything in the buffer and then some zeros and we'll
        # shut down during the zeros portion
        for i, writer in enumerate(self.writers):
            writer.write_many_sample(
                np.zeros((len(self.channel_task_map[i]), self.signal_samples)),
                timeout=nic.WAIT_INFINITELY,
            )
        # Now figure out how many samples are remaining
        samples_remaining = (
            self.tasks[0].out_stream.curr_write_pos
            - self.tasks[0].out_stream.total_samp_per_chan_generated
            - self.signal_samples
        )  # Subtract off the zeros
        time_remaining = samples_remaining / self.sample_rate
        time.sleep(time_remaining)
        for task in self.tasks:
            task.stop()
        self.has_printed_write_statement = False
        print("Output Tasks Stopped")

    def close(self):
        """Method to close down the hardware"""
        print("Closing Output Tasks")
        if self.tasks is not None:
            for task in self.tasks:
                task.close()
        print("Output Tasks Closed")

    def ready_for_new_output(self):
        """Returns true if the system is ready for new outputs

        Returns
        -------
        bool :
            True if the hardware is accepting the next data to write."""
        return (
            self.tasks[0].out_stream.curr_write_pos
            - self.tasks[0].out_stream.total_samp_per_chan_generated
            < (self.buffer_size_factor - 1) * self.signal_samples
        )

    def _create_channel(self, channel_data: Channel, device_index):
        """
        Helper function to construct a channel on the hardware.

        Parameters
        ----------
        channel_data: Channel :
            Channel object specifying the channel parameters.

        Returns
        -------
            channel :
                A reference to the NIDAQmx channel created by the function
        """
        # Minimum Value
        try:
            minimum_value = float(channel_data.minimum_value)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"{channel_data.minimum_value} not a valid minimum value"
            ) from e
        # Maximum Value
        try:
            maximum_value = float(channel_data.maximum_value)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"{channel_data.maximum_value} not a valid maximum value"
            ) from e
        physical_channel = (
            channel_data.feedback_device + "/" + channel_data.feedback_channel
        )
        channel = self.tasks[device_index].ao_channels.add_ao_voltage_chan(
            physical_channel, min_val=minimum_value, max_val=maximum_value
        )
        return channel


# endregion
