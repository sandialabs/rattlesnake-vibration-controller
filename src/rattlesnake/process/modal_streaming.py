# -*- coding: utf-8 -*-
"""
Modal environment subsystem that handles saving modal data and metadata to
NetCDF4 files on the disk.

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

from enum import Enum
import multiprocessing as mp
import multiprocessing.synchronize  # pylint: disable=unused-import

import netCDF4 as nc4
import numpy as np

from rattlesnake.utilities import (
    GlobalCommands,
    VerboseMessageQueue,
    save_rattlesnake_to_netcdf,
)
from rattlesnake.process.abstract_message_process import AbstractMessageProcess


# region Commands
class ModalStreamingCommands(Enum):
    """Commands that the modal streaming process can send or receive"""

    INITIALIZE = 0
    WRITE_TIME_FRAME = 1
    WRITE_SPECTRAL_DATA = 2
    FINALIZE = 3
    SHUTDOWN_ACHIEVED = 4


# endregion


# region Process Class
class ModalStreaming(AbstractMessageProcess):
    """
    Class containing the functionality to save modal data to disk.

    This class receives time frames and spectral data from the modal environment and
    saves them to a netCDF file.
    """

    def __init__(
        self,
        process_name: str,
        command_queue: VerboseMessageQueue,
        environment_command_queue: VerboseMessageQueue,
        log_file_queue: mp.Queue,
        gui_update_queue: mp.Queue,
    ):
        """
        Constructor for the ModalStreaming class

        Sets up the ``command_map`` and initializes all data members.

        Parameters
        ----------
        process_name : str
            The name of the process.
        command_queue : VerboseMessageQueue
            Queue from which instructions for the process will be pulled
        environment_command_queue : VerboseMessageQueue
            Queue used to send messages back to the modal environment
        log_file_queue : mp.Queue
            Queue to which log file messages should be written
        gui_update_queue : mp.Queue
            Queue to which GUI updates (i.e. errors) will be written
        """
        super().__init__(process_name, log_file_queue, command_queue, gui_update_queue)
        self.map_command(ModalStreamingCommands.INITIALIZE, self.initialize)
        self.map_command(ModalStreamingCommands.WRITE_TIME_FRAME, self.write_time_frame)
        self.map_command(
            ModalStreamingCommands.WRITE_SPECTRAL_DATA, self.write_spectral_data
        )
        self.map_command(ModalStreamingCommands.FINALIZE, self.finalize)
        self.environment_command_queue = environment_command_queue
        self.environment_metadata = None
        self.netcdf_handle = None

    def initialize(self, data):
        """
        Creates a file with all metadata from the modal environment

        If the file cannot be created, the environment is told to stop so that it does
        not run a full test without saving it.

        Parameters
        ----------
        data : tuple
            Tuple containing the filename, HardwareMetadata, ModalMetadata, and a
            dictionary mapping channel index to the ``(node_number, node_direction)`` to
            save in place of the channel table values.
        """
        self.close_file()
        try:
            self.create_file(*data)
        except Exception:
            self.close_file()
            self.environment_command_queue.put(
                self.process_name, (GlobalCommands.STOP_ENVIRONMENT, None)
            )
            raise

    def create_file(
        self, filename, hardware_metadata, environment_metadata, override_table
    ):
        """Creates the netCDF file, see ``initialize`` for the arguments"""
        self.environment_metadata = environment_metadata
        environment_name = environment_metadata.environment_name
        self.netcdf_handle = nc4.Dataset(  # pylint: disable=no-member
            filename, "w", format="NETCDF4", clobber=True
        )
        save_rattlesnake_to_netcdf(
            self.netcdf_handle,
            hardware_metadata,
            {environment_name: environment_metadata},
        )

        channel_group = self.netcdf_handle.groups["channels"]
        for index, (node_number, node_direction) in override_table.items():
            channel_group.variables["node_number"][index] = str(node_number)
            channel_group.variables["node_direction"][index] = str(node_direction)

        group_handle = self.netcdf_handle.groups[environment_name]
        group_handle.createDimension("fft_lines", environment_metadata.fft_lines)
        group_handle.createVariable(
            "frf_data_real",
            "f8",
            ("fft_lines", "response_channels", "reference_channels"),
        )
        group_handle.createVariable(
            "frf_data_imag",
            "f8",
            ("fft_lines", "response_channels", "reference_channels"),
        )
        group_handle.createVariable(
            "coherence", "f8", ("fft_lines", "response_channels")
        )
        self.log(f"Saving modal data to {filename}")

    def write_time_frame(self, data):
        """
        Writes a measurement frame to the netCDF file

        Parameters
        ----------
        data : np.ndarray
            The measurement frame to write
        """
        if self.netcdf_handle is None:
            return
        num_timesteps = self.netcdf_handle.dimensions["time_samples"].size
        current_frame = num_timesteps // self.environment_metadata.samples_per_frame
        if current_frame < self.environment_metadata.num_averages:
            timesteps = slice(num_timesteps, None, None)
            self.netcdf_handle.variables["time_data"][:, timesteps] = data

    def write_spectral_data(self, data):
        """
        Writes the current FRF and coherence to the netCDF file

        Parameters
        ----------
        data : tuple
            Tuple containing the complex FRFs (frequency lines x responses x references)
            and the coherence (frequency lines x responses)
        """
        if self.netcdf_handle is None:
            return
        frf, coherence = data
        group_handle = self.netcdf_handle.groups[
            self.environment_metadata.environment_name
        ]
        group_handle.variables["frf_data_real"][:] = np.real(frf)
        group_handle.variables["frf_data_imag"][:] = np.imag(frf)
        group_handle.variables["coherence"][:] = coherence

    def finalize(self, data):  # pylint: disable=unused-argument
        """
        Closes the netCDF file and tells the environment that it is closed

        Parameters
        ----------
        data : Ignored
            This parameter is not used by the function but must be present due to the
            calling signature of functions called through the ``command_map``
        """
        try:
            self.close_file()
        finally:
            # The environment cannot shut down until it receives this
            self.environment_command_queue.put(
                self.process_name, (ModalStreamingCommands.SHUTDOWN_ACHIEVED, None)
            )

    def close_file(self):
        """Closes the netCDF file, if one is open"""
        if self.netcdf_handle is not None:
            netcdf_handle, self.netcdf_handle = self.netcdf_handle, None
            netcdf_handle.close()

    def quit(self, data):
        """
        Stops the process.

        Parameters
        ----------
        data : Ignored
            This parameter is not used by the function but must be present due to the
            calling signature of functions called through the ``command_map``
        """
        self.close_file()
        return True


# endregion


# region Process
def modal_streaming_process(
    environment_name: str,
    command_queue: VerboseMessageQueue,
    environment_command_queue: VerboseMessageQueue,
    log_file_queue: mp.Queue,
    gui_update_queue: mp.Queue,
    shutdown_event: mp.synchronize.Event = None,
):
    """
    Function passed to multiprocessing as the modal streaming process

    This process creates the ``ModalStreaming`` object and calls the ``run`` command.

    Parameters
    ----------
    environment_name : str
        Name of the modal environment that this process belongs to
    command_queue : VerboseMessageQueue
        Queue from which instructions for the process will be pulled
    environment_command_queue : VerboseMessageQueue
        Queue used to send messages back to the modal environment
    log_file_queue : mp.Queue
        Queue to which log file messages should be written
    gui_update_queue : mp.Queue
        Queue to which GUI updates will be written
    shutdown_event : mp.synchronize.Event
        Event that forces the process to close when set
    """

    streaming_instance = ModalStreaming(
        environment_name + " Modal Streaming",
        command_queue,
        environment_command_queue,
        log_file_queue,
        gui_update_queue,
    )

    streaming_instance.run(shutdown_event)
    # The run loop exits without calling quit if the shutdown event is set
    streaming_instance.close_file()


# endregion
