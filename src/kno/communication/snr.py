
"""
Signal-to-noise ratio utilities for KERR_NEUTRON_OBSERVATORY.

This module provides baseline signal-to-noise calculations for sampled
signals and frequency-domain strain data.

It distinguishes:

- time-domain signal and noise power;
- amplitude SNR;
- optimal matched-filter SNR for a one-sided noise power spectral density;
- a simplified broadband SNR estimate.

The module does not implement a detector response, calibration model,
noise estimation pipeline, or statistical detection threshold.

Conventions
-----------
- NumPy arrays represent sampled real-valued time series unless stated.
- The one-sided PSD is defined for non-negative frequencies.
- The matched-filter convention is:
      rho^2 = 4 integral_0^infinity |h_tilde(f)|^2 / S_n(f) df
- Fourier transforms use NumPy's continuous-transform approximation:
      h_tilde = dt * rfft(h)

Physical units of the PSD must be consistent with the signal and time units.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


class SNRError(ValueError):
    """Raised when an SNR input is invalid."""


@dataclass(frozen=True, slots=True)
class SNRResult:
    """Container for signal-to-noise measurements."""

    snr: float
    signal_power: float
    noise_power: float
    method: str


def _as_finite_array(
    values: np.ndarray,
    name: str,
    *,
    minimum_size: int = 1,
) -> np.ndarray:
    array = np.asarray(values, dtype=float)

    if array.ndim != 1:
        raise SNRError(f"{name} must be a one-dimensional array.")

    if array.size < minimum_size:
        raise SNRError(
            f"{name} must contain at least {minimum_size} samples."
        )

    if not np.all(np.isfinite(array)):
        raise SNRError(f"{name} must contain only finite values.")

    return array


def _validate_sampling_interval(dt: float) -> float:
    interval = float(dt)

    if not np.isfinite(interval) or interval <= 0.0:
        raise SNRError(
            "Sampling interval dt must be finite and positive."
        )

    return interval


def time_domain_snr(
    signal: np.ndarray,
    noise: np.ndarray,
) -> SNRResult:
    """
    Calculate RMS amplitude SNR from separate signal and noise arrays.

    SNR = sqrt(mean(signal^2) / mean(noise^2))

    The input arrays must represent comparable sampling intervals and
    compatible physical units. They need not have identical lengths.
    """

    h = _as_finite_array(signal, "Signal")
    n = _as_finite_array(noise, "Noise")

    signal_power = float(np.mean(h**2))
    noise_power = float(np.mean(n**2))

    if noise_power == 0.0:
        if signal_power == 0.0:
            raise SNRError(
                "SNR is undefined when both signal and noise are zero."
            )

        snr = float("inf")
    else:
        snr = float(np.sqrt(signal_power / noise_power))

    return SNRResult(
        snr=snr,
        signal_power=signal_power,
        noise_power=noise_power,
        method="time_domain_rms",
    )


def amplitude_snr(
    signal_amplitude: float,
    noise_amplitude: float,
) -> float:
    """
    Return the ratio of two non-negative amplitude scales.

    This is an amplitude ratio, not a power ratio.
    """

    signal = float(signal_amplitude)
    noise = float(noise_amplitude)

    if (
        not np.isfinite(signal)
        or not np.isfinite(noise)
        or signal < 0.0
        or noise < 0.0
    ):
        raise SNRError(
            "Signal and noise amplitudes must be finite and non-negative."
        )

    if noise == 0.0:
        if signal == 0.0:
            raise SNRError("SNR is undefined for two zero amplitudes.")
        return float("inf")

    return float(signal / noise)


def optimal_matched_filter_snr(
    signal: np.ndarray,
    sampling_interval: float,
    frequencies: np.ndarray,
    noise_psd: np.ndarray,
) -> float:
    """
    Calculate optimal matched-filter SNR from a one-sided PSD.

    The signal is transformed using dt * rfft(signal). The supplied
    frequencies and PSD must correspond exactly to the rFFT frequency
    grid produced by numpy.fft.rfftfreq.

    DC and Nyquist bins are handled with their appropriate half weights
    relative to interior bins.
    """

    h = _as_finite_array(
        signal,
        "Signal",
        minimum_size=2,
    )

    dt = _validate_sampling_interval(sampling_interval)

    f = _as_finite_array(
        frequencies,
        "Frequencies",
        minimum_size=2,
    )

    psd = _as_finite_array(
        noise_psd,
        "Noise PSD",
        minimum_size=2,
    )

    expected_frequencies = np.fft.rfftfreq(
        h.size,
        d=dt,
    )

    if f.shape != expected_frequencies.shape:
        raise SNRError(
            "Frequency array has an incompatible shape."
        )

    if psd.shape != expected_frequencies.shape:
        raise SNRError(
            "Noise PSD has an incompatible shape."
        )

    if not np.allclose(
        f,
        expected_frequencies,
        rtol=1e-10,
        atol=1e-12,
    ):
        raise SNRError(
            "Frequencies do not match the signal's rFFT frequency grid."
        )

    if np.any(psd <= 0.0):
        raise SNRError(
            "Noise PSD values must be strictly positive."
        )

    h_tilde = dt * np.fft.rfft(h)

    integrand = np.abs(h_tilde) ** 2 / psd

    # Trapezoidal integration supplies half weights at both endpoints.
    integral = float(np.trapezoid(integrand, f))

    if not np.isfinite(integral) or integral < 0.0:
        raise SNRError(
            "Matched-filter integral is numerically invalid."
        )

    return float(np.sqrt(4.0 * integral))


def broadband_frequency_domain_snr(
    signal: np.ndarray,
    sampling_interval: float,
    noise_psd: np.ndarray,
) -> float:
    """
    Convenience wrapper using the signal's own rFFT frequency grid.

    This is a simplified optimal-SNR estimate. It assumes that the
    supplied PSD is already one-sided and correctly calibrated.
    """

    h = _as_finite_array(
        signal,
        "Signal",
        minimum_size=2,
    )

    dt = _validate_sampling_interval(sampling_interval)

    frequencies = np.fft.rfftfreq(
        h.size,
        d=dt,
    )

    psd = _as_finite_array(
        noise_psd,
        "Noise PSD",
        minimum_size=2,
    )

    return optimal_matched_filter_snr(
        signal=h,
        sampling_interval=dt,
        frequencies=frequencies,
        noise_psd=psd,
    )


def _run_self_tests() -> None:
    """Run basic analytical and numerical checks."""

    signal = np.ones(128)
    noise = np.full(128, 0.5)

    result = time_domain_snr(signal, noise)

    assert np.isclose(result.snr, 2.0)
    assert np.isclose(result.signal_power, 1.0)
    assert np.isclose(result.noise_power, 0.25)

    assert np.isclose(
        amplitude_snr(2.0, 0.5),
        4.0,
    )

    # A zero-noise case has formally infinite SNR.
    assert np.isinf(
        amplitude_snr(1.0, 0.0)
    )

    # A finite constant signal and white PSD must give a finite result.
    dt = 0.01
    frequencies = np.fft.rfftfreq(
        signal.size,
        d=dt,
    )

    psd = np.ones_like(frequencies)

    rho = optimal_matched_filter_snr(
        signal=signal,
        sampling_interval=dt,
        frequencies=frequencies,
        noise_psd=psd,
    )

    assert np.isfinite(rho)
    assert rho >= 0.0

    # Broadband wrapper must use the same frequency grid.
    rho_wrapper = broadband_frequency_domain_snr(
        signal=signal,
        sampling_interval=dt,
        noise_psd=psd,
    )

    assert np.isclose(rho, rho_wrapper)

    invalid_calls = (
        lambda: time_domain_snr(
            np.array([1.0, np.nan]),
            np.array([0.1, 0.2]),
        ),
        lambda: amplitude_snr(-1.0, 0.5),
        lambda: amplitude_snr(1.0, -0.5),
        lambda: optimal_matched_filter_snr(
            signal,
            0.0,
            frequencies,
            psd,
        ),
        lambda: optimal_matched_filter_snr(
            signal,
            dt,
            frequencies,
            np.zeros_like(psd),
        ),
        lambda: optimal_matched_filter_snr(
            signal,
            dt,
            frequencies + 1.0,
            psd,
        ),
    )

    for call in invalid_calls:
        try:
            call()
        except SNRError:
            pass
        else:
            raise AssertionError("Invalid SNR input was accepted.")


if __name__ == "__main__":
    _run_self_tests()
    print("snr.py: self-tests passed.")
