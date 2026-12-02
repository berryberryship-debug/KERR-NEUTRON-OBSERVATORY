
"""
gw_observables.py

Extraction et caractérisation des observables d'une onde gravitationnelle.

Responsabilités :
    - fréquence instantanée à partir d'une phase temporelle ;
    - amplitude caractéristique ;
    - durée d'un signal échantillonné ;
    - résumé des polarisations ;
    - calcul d'un SNR adapté à un signal discret lorsque le PSD
      instrumental est fourni.

Conventions :
    - temps en secondes ;
    - fréquence en Hz ;
    - amplitude de strain sans dimension ;
    - PSD unilatéral en strain^2 / Hz ;
    - G et c ne sont pas fixés ici : les données d'entrée sont
      supposées déjà converties dans des unités cohérentes.

Limites :
    - pas de réponse instrumentale ;
    - pas de filtrage ni de calibration ;
    - pas de gestion des fenêtres ou des fuites spectrales ;
    - pas de likelihood ni d'inférence bayésienne ;
    - le SNR calculé est un SNR optimal simplifié, pas une
      statistique de détection opérationnelle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class GWObservableSummary:
    """Résumé des observables extraites d'un signal."""

    duration: float
    sample_count: int
    sample_rate: float
    peak_amplitude: float
    rms_amplitude: float
    initial_frequency: Optional[float]
    final_frequency: Optional[float]
    mean_frequency: Optional[float]


@dataclass(frozen=True)
class PolarizationSummary:
    """Résumé des deux polarisations."""

    plus_peak: float
    cross_peak: float
    plus_rms: float
    cross_rms: float
    combined_peak: float


@dataclass(frozen=True)
class SNRResult:
    """Résultat d'une estimation simplifiée du rapport signal sur bruit."""

    snr: float
    signal_norm: float
    frequency_min: float
    frequency_max: float
    frequency_bins_used: int


def _validate_time_series(
    time: Array,
    signal: Array,
) -> tuple[Array, Array]:
    """Valide deux séries temporelles de même longueur."""

    time = np.asarray(time, dtype=float)
    signal = np.asarray(signal, dtype=float)

    if time.ndim != 1 or signal.ndim != 1:
        raise ValueError("time et signal doivent être unidimensionnels.")

    if len(time) != len(signal):
        raise ValueError("time et signal doivent avoir la même longueur.")

    if len(time) < 2:
        raise ValueError("Au moins deux échantillons sont nécessaires.")

    if not np.all(np.isfinite(time)):
        raise ValueError("time contient une valeur non finie.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("signal contient une valeur non finie.")

    intervals = np.diff(time)

    if np.any(intervals <= 0.0):
        raise ValueError("time doit être strictement croissant.")

    if not np.allclose(
        intervals,
        intervals[0],
        rtol=1e-5,
        atol=1e-12,
    ):
        raise ValueError(
            "Cette fonction exige un échantillonnage temporel uniforme."
        )

    return time, signal


def sampling_rate(time: Array) -> float:
    """Retourne la fréquence d'échantillonnage en Hz."""

    time = np.asarray(time, dtype=float)

    if time.ndim != 1 or len(time) < 2:
        raise ValueError("time doit contenir au moins deux points.")

    if not np.all(np.isfinite(time)):
        raise ValueError("time contient une valeur non finie.")

    intervals = np.diff(time)

    if np.any(intervals <= 0.0):
        raise ValueError("time doit être strictement croissant.")

    if not np.allclose(
        intervals,
        intervals[0],
        rtol=1e-5,
        atol=1e-12,
    ):
        raise ValueError("L'échantillonnage doit être uniforme.")

    return 1.0 / float(intervals[0])


def instantaneous_frequency(
    time: Array,
    phase: Array,
) -> Array:
    """
    Calcule la fréquence instantanée à partir de la phase.

    Convention :
        f(t) = (1 / 2π) dφ/dt

    La phase doit être exprimée en radians et déroulée
    (sans sauts artificiels de 2π).
    """

    time, phase = _validate_time_series(time, phase)

    frequency = np.gradient(phase, time) / (2.0 * np.pi)

    return frequency


def amplitude_observables(signal: Array) -> tuple[float, float]:
    """Retourne l'amplitude maximale absolue et l'amplitude RMS."""

    signal = np.asarray(signal, dtype=float)

    if signal.ndim != 1 or len(signal) == 0:
        raise ValueError("signal doit être un vecteur non vide.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("signal contient une valeur non finie.")

    peak = float(np.max(np.abs(signal)))
    rms = float(np.sqrt(np.mean(signal**2)))

    return peak, rms


def summarize_signal(
    time: Array,
    signal: Array,
    phase: Optional[Array] = None,
) -> GWObservableSummary:
    """
    Produit un résumé temporel et fréquentiel.

    Si phase est fournie, elle doit être déroulée et avoir
    la même longueur que time.
    """

    time, signal = _validate_time_series(time, signal)

    dt = float(time[1] - time[0])
    rate = 1.0 / dt

    peak, rms = amplitude_observables(signal)

    initial_frequency = None
    final_frequency = None
    mean_frequency = None

    if phase is not None:
        phase = np.asarray(phase, dtype=float)

        if phase.shape != time.shape:
            raise ValueError(
                "phase doit avoir la même forme que time."
            )

        if not np.all(np.isfinite(phase)):
            raise ValueError("phase contient une valeur non finie.")

        frequency = instantaneous_frequency(time, phase)

        initial_frequency = float(frequency[0])
        final_frequency = float(frequency[-1])
        mean_frequency = float(np.mean(frequency))

    return GWObservableSummary(
        duration=float(time[-1] - time[0]),
        sample_count=int(len(time)),
        sample_rate=rate,
        peak_amplitude=peak,
        rms_amplitude=rms,
        initial_frequency=initial_frequency,
        final_frequency=final_frequency,
        mean_frequency=mean_frequency,
    )


def summarize_polarizations(
    h_plus: Array,
    h_cross: Array,
) -> PolarizationSummary:
    """Caractérise les deux polarisations d'un signal."""

    h_plus = np.asarray(h_plus, dtype=float)
    h_cross = np.asarray(h_cross, dtype=float)

    if h_plus.ndim != 1 or h_cross.ndim != 1:
        raise ValueError("Les polarisations doivent être unidimensionnelles.")

    if h_plus.shape != h_cross.shape:
        raise ValueError(
            "Les deux polarisations doivent avoir la même longueur."
        )

    if len(h_plus) == 0:
        raise ValueError("Les polarisations ne peuvent pas être vides.")

    if not np.all(np.isfinite(h_plus)):
        raise ValueError("h_plus contient une valeur non finie.")

    if not np.all(np.isfinite(h_cross)):
        raise ValueError("h_cross contient une valeur non finie.")

    plus_peak, plus_rms = amplitude_observables(h_plus)
    cross_peak, cross_rms = amplitude_observables(h_cross)

    combined = np.sqrt(h_plus**2 + h_cross**2)

    combined_peak = float(np.max(combined))

    return PolarizationSummary(
        plus_peak=plus_peak,
        cross_peak=cross_peak,
        plus_rms=plus_rms,
        cross_rms=cross_rms,
        combined_peak=combined_peak,
    )


def optimal_snr(
    time: Array,
    signal: Array,
    frequency: Array,
    psd: Array,
    f_min: float,
    f_max: float,
) -> SNRResult:
    """
    Estime le SNR optimal d'un signal réel avec un PSD unilatéral.

    Convention continue :
        rho^2 = 4 ∫ |h~(f)|^2 / S_n(f) df

    La transformée de Fourier utilisée est :
        h~(f) = dt * rfft(h)

    Le calcul discret utilise une intégration trapézoïdale
    sur les fréquences positives.

    Le PSD fourni doit être défini sur les fréquences retournées
    par rfftfreq pour l'échantillonnage de time.

    Aucune interpolation du PSD n'est effectuée.
    """

    time, signal = _validate_time_series(time, signal)

    frequency = np.asarray(frequency, dtype=float)
    psd = np.asarray(psd, dtype=float)

    if frequency.ndim != 1 or psd.ndim != 1:
        raise ValueError("frequency et psd doivent être unidimensionnels.")

    if frequency.shape != psd.shape:
        raise ValueError("frequency et psd doivent avoir la même forme.")

    if not np.all(np.isfinite(frequency)):
        raise ValueError("frequency contient une valeur non finie.")

    if not np.all(np.isfinite(psd)):
        raise ValueError("psd contient une valeur non finie.")

    if np.any(frequency < 0.0):
        raise ValueError("Les fréquences doivent être positives ou nulles.")

    if np.any(psd <= 0.0):
        raise ValueError("Le PSD doit être strictement positif.")

    if np.any(np.diff(frequency) <= 0.0):
        raise ValueError("frequency doit être strictement croissante.")

    f_min = float(f_min)
    f_max = float(f_max)

    if (
        not np.isfinite(f_min)
        or not np.isfinite(f_max)
        or f_min < 0.0
        or f_max <= f_min
    ):
        raise ValueError("La bande fréquentielle est invalide.")

    dt = float(time[1] - time[0])
    expected_frequency = np.fft.rfftfreq(len(signal), d=dt)

    if frequency.shape != expected_frequency.shape:
        raise ValueError(
            "frequency doit correspondre à np.fft.rfftfreq "
            "pour la série temporelle fournie."
        )

    if not np.allclose(
        frequency,
        expected_frequency,
        rtol=1e-8,
        atol=1e-12,
    ):
        raise ValueError(
            "frequency ne correspond pas à la grille FFT attendue."
        )

    # La moyenne est retirée pour réduire la composante DC.
    centered_signal = signal - np.mean(signal)

    spectrum = dt * np.fft.rfft(centered_signal)

    mask = (
        (frequency >= f_min)
        & (frequency <= f_max)
    )

    if np.count_nonzero(mask) < 2:
        raise ValueError(
            "La bande choisie doit contenir au moins deux bins."
        )

    integrand = (
        4.0
        * np.abs(spectrum[mask]) ** 2
        / psd[mask]
    )

    snr_squared = float(
        np.trapezoid(integrand, frequency[mask])
    )

    if not np.isfinite(snr_squared) or snr_squared < 0.0:
        raise ValueError("Le SNR calculé est invalide.")

    snr = float(np.sqrt(snr_squared))

    return SNRResult(
        snr=snr,
        signal_norm=snr_squared,
        frequency_min=float(frequency[mask][0]),
        frequency_max=float(frequency[mask][-1]),
        frequency_bins_used=int(np.count_nonzero(mask)),
    )


def self_test() -> None:
    """Tests analytiques élémentaires du module."""

    sample_rate = 1024.0
    duration = 1.0

    time = np.arange(
        0.0,
        duration,
        1.0 / sample_rate,
    )

    frequency_value = 64.0
    phase = 2.0 * np.pi * frequency_value * time

    signal = np.sin(phase)

    # Fréquence instantanée d'une phase linéaire.
    frequency = instantaneous_frequency(time, phase)

    assert np.allclose(
        frequency,
        frequency_value,
        rtol=1e-10,
        atol=1e-8,
    )

    # Amplitude sinusoïdale.
    peak, rms = amplitude_observables(signal)

    assert np.isclose(peak, 1.0, atol=1e-12)
    assert np.isclose(rms, np.sqrt(0.5), atol=2e-3)

    # Résumé temporel.
    summary = summarize_signal(
        time=time,
        signal=signal,
        phase=phase,
    )

    assert summary.sample_count == len(time)
    assert np.isclose(summary.sample_rate, sample_rate)
    assert np.isclose(summary.mean_frequency, frequency_value)

    # Polarisations.
    polarization = summarize_polarizations(
        h_plus=signal,
        h_cross=0.5 * signal,
    )

    assert np.isclose(polarization.plus_peak, 1.0)
    assert np.isclose(polarization.cross_peak, 0.5)

    # PSD constant strictement positif.
    fft_frequency = np.fft.rfftfreq(
        len(signal),
        d=1.0 / sample_rate,
    )

    psd = np.ones_like(fft_frequency)

    snr_result = optimal_snr(
        time=time,
        signal=signal,
        frequency=fft_frequency,
        psd=psd,
        f_min=10.0,
        f_max=200.0,
    )

    assert np.isfinite(snr_result.snr)
    assert snr_result.snr > 0.0

    # Rejet d'un temps non uniforme.
    invalid_time = time.copy()
    invalid_time[10] += 0.001

    try:
        summarize_signal(invalid_time, signal)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Un échantillonnage non uniforme aurait dû être rejeté."
        )


if __name__ == "__main__":
    self_test()
    print("gw_observables.py : self-test terminé.")
