"""The NI tasks behind a galvo scan: AO drives the mirrors and is the clock every other
task follows."""

# These only fail on the instrument, so change them with a rig to test on.

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

import nidaqmx as nx
import nidaqmx.errors
import numpy as np
from nidaqmx.constants import AcquisitionType
from nidaqmx.stream_readers import AnalogMultiChannelReader

from pyrpoc.plugins.devices import DAQ, DaqError, Galvo
from pyrpoc.plugins.programs.building_blocks.settings import AiRange

# Allowed beyond the scan's own length before a wait gives up.
TIMEOUT_MARGIN_S = 5.0


def galvo_channels(galvo: Galvo) -> tuple[int, int]:
    """The galvo's ``(fast, slow)`` AO channel numbers."""
    return (galvo.config.fast_ao, galvo.config.slow_ao)


def add_ao_channels(task: nx.Task, device_name: str, ao_channels: tuple[int, ...]) -> None:
    for index in ao_channels:
        task.ao_channels.add_ao_voltage_chan(f"{device_name}/ao{index}")


def clock_galvos(
    task: nx.Task,
    device_name: str,
    ao_channels: tuple[int, ...],
    sample_rate_hz: float,
    total_samples: int,
) -> None:
    """The AO channels on a finite sample clock of their own."""
    add_ao_channels(task, device_name, ao_channels)
    task.timing.cfg_samp_clk_timing(
        rate=sample_rate_hz, sample_mode=AcquisitionType.FINITE, samps_per_chan=total_samples
    )


def follow_galvo_clock(
    task: nx.Task, device_name: str, sample_rate_hz: float, total_samples: int
) -> None:
    task.timing.cfg_samp_clk_timing(
        rate=sample_rate_hz,
        source=f"/{device_name}/ao/SampleClock",
        sample_mode=AcquisitionType.FINITE,
        samps_per_chan=total_samples,
    )


def play(galvos: nx.Task, followers: list[nx.Task], waveform: np.ndarray, timeout: float) -> None:
    """Start the followers, then the galvo clock."""
    # Followers first, so they are armed when the galvo clock starts.
    # Many samples per channel, so write() does not auto-start.
    galvos.write(waveform)
    for task in followers:
        task.start()
    galvos.start()
    galvos.wait_until_done(timeout=timeout)
    for task in followers:
        task.wait_until_done(timeout=timeout)


def scan_timeout(total_samples: int, sample_rate_hz: float) -> float:
    return total_samples / sample_rate_hz + TIMEOUT_MARGIN_S


def is_clocked(channel: str) -> bool:
    """Only port 0 is hardware-timed on these cards; other ports can only hold a level."""
    return "/port0/" in channel.lower()


@contextmanager
def held_lines(levels: dict[str, bool]) -> Iterator[None]:
    """Unclocked lines held at ``levels`` for the scan, then inverted."""
    with nx.Task() as task:
        for channel in levels:
            task.do_channels.add_do_chan(channel)
        # One sample per line, so write() auto-starts.
        task.write(list(levels.values()))
        try:
            yield
        finally:
            task.write([not level for level in levels.values()])


def add_clocked_lines(
    task: nx.Task,
    device_name: str,
    signals: dict[str, np.ndarray],
    sample_rate_hz: float,
    total_samples: int,
) -> None:
    for channel in signals:
        task.do_channels.add_do_chan(channel)
    follow_galvo_clock(task, device_name, sample_rate_hz, total_samples)
    payload = [signal.tolist() for signal in signals.values()]
    # Many samples per line, so write() does not auto-start.
    task.write(payload[0] if len(payload) == 1 else payload)


def acquire(
    daq: DAQ,
    ao_channels: tuple[int, ...],
    ai_channels: tuple[int, ...],
    waveform: np.ndarray,
    ttl: dict[str, np.ndarray],
    sample_rate_hz: float,
    ai_range: AiRange,
) -> np.ndarray:
    """Play ``waveform`` on ``ao_channels`` and read the analog inputs ``ai_channels``, expecting
    ``ai_range``, on its clock, with ``ttl`` on the digital lines: the raw ``(channels, samples)``
    stream."""
    device = daq.config.device_name
    total = waveform.shape[1]
    clocked = {channel: signal for channel, signal in ttl.items() if is_clocked(channel)}
    held = {channel: bool(signal[0]) for channel, signal in ttl.items() if not is_clocked(channel)}
    try:
        with ExitStack() as stack:
            if held:
                stack.enter_context(held_lines(held))
            galvos = stack.enter_context(nx.Task())
            clock_galvos(galvos, device, ao_channels, sample_rate_hz, total)
            inputs = stack.enter_context(nx.Task())
            for index in ai_channels:
                inputs.ai_channels.add_ai_voltage_chan(
                    f"{device}/ai{index}", min_val=ai_range.min_v, max_val=ai_range.max_v
                )
            follow_galvo_clock(inputs, device, sample_rate_hz, total)
            followers = [inputs]
            if clocked:
                lines = stack.enter_context(nx.Task())
                add_clocked_lines(lines, device, clocked, sample_rate_hz, total)
                followers.append(lines)
            play(galvos, followers, waveform, scan_timeout(total, sample_rate_hz))
            return read_inputs(inputs, total)
    except nidaqmx.errors.Error as exc:
        raise DaqError(f"NI-DAQ acquisition failed: {exc}") from exc


@contextmanager
def sweeping(
    daq: DAQ, ao_channels: tuple[int, ...], waveform: np.ndarray, sample_rate_hz: float
) -> Iterator[float]:
    """Loop ``waveform`` on ``ao_channels`` until the block exits, yielding the
    ``time.monotonic()`` it started at."""
    # The card regenerates the waveform from its buffer, so the sweep never pauses between passes;
    # nothing is read.
    try:
        with nx.Task() as galvos:
            add_ao_channels(galvos, daq.config.device_name, ao_channels)
            galvos.timing.cfg_samp_clk_timing(
                rate=sample_rate_hz,
                sample_mode=AcquisitionType.CONTINUOUS,
                samps_per_chan=waveform.shape[1],
            )
            # Many samples per channel, so write() does not auto-start.
            galvos.write(waveform)
            galvos.start()
            yield time.monotonic()
    except nidaqmx.errors.Error as exc:
        raise DaqError(f"NI-DAQ sweep failed: {exc}") from exc


def read_inputs(task: nx.Task, total_samples: int) -> np.ndarray:
    # Task.read is typed to accept no sample count; the stream reader takes
    # one, and always fills (channels, samples).
    raw = np.empty((task.number_of_channels, total_samples), dtype=np.float64)
    AnalogMultiChannelReader(task.in_stream).read_many_sample(
        raw, number_of_samples_per_channel=total_samples
    )
    return raw
