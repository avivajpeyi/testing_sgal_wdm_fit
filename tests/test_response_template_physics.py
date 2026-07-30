"""Integration checks on the real TDI response, skipped without ``backgrounds``.

These are the properties the whole response-normalized path rests on, and none of
them can be checked against a synthetic surface: that the template's nulls are
where the instrument's are, and that the OMS transfer function -- not the
test-mass one -- is the normalizer that flattens the surface.
"""

import numpy as np
import pytest

pytest.importorskip("backgrounds")
pytest.importorskip("lisaorbits")

from realistic_data import analytic_noise_diagonal, write_orbits  # noqa: E402
from response_template import log_log_curvature, normalized_template  # noqa: E402

TIMES = np.array([2.0e6, 8.0e6])


@pytest.fixture(scope="module")
def orbits(tmp_path_factory):
    path = tmp_path_factory.mktemp("orbits") / "keplerian.h5"
    return write_orbits(path, float(TIMES[-1]) + 1.0e6)


def test_template_is_positive_and_unit_geometric_mean(orbits):
    frequency = np.linspace(1.0e-4, 1.0e-1, 1200)
    template = normalized_template(frequency, TIMES, orbits)

    assert template.shape == (3, TIMES.size, frequency.size)
    assert np.all(np.isfinite(template)) and np.all(template > 0)
    for channel in template:
        assert np.exp(np.mean(np.log(channel))) == pytest.approx(1.0, rel=1.0e-10)


def test_template_nulls_sit_at_the_arm_length_harmonics(orbits):
    # Zeros of the TDI-2 AET transfer function fall at multiples of c / (4 L).
    # Locate them as the minimum of each contiguous deep corridor, then check the
    # spacing against the arm length the orbit file was written with.
    import h5py
    from backgrounds.noise import c

    frequency = np.linspace(2.0e-2, 7.0e-2, 20000)
    template = normalized_template(frequency, TIMES, orbits)[0, 0]
    deep = template < 1.0e-3 * np.median(template)
    assert np.any(deep)

    edges = np.flatnonzero(np.diff(deep.astype(int)))
    bounds = np.concatenate(([0], edges + 1, [deep.size]))
    centres = [
        frequency[start + int(np.argmin(template[start:stop]))]
        for start, stop in zip(bounds[:-1], bounds[1:])
        if deep[start]
    ]
    assert len(centres) >= 2

    with h5py.File(orbits) as handle:
        arm_length = float(handle.attrs["L"])
    fundamental = c / (4.0 * arm_length)
    for harmonic, centre in enumerate(centres, start=1):
        assert centre == pytest.approx(harmonic * fundamental, rel=0.02)


def test_oms_template_flattens_the_instrument_surface_and_tm_does_not(orbits):
    frequency = np.linspace(2.0e-2, 1.0e-1, 6000)
    surface = analytic_noise_diagonal(frequency, TIMES, orbits)[:, :, 0]
    raw = float(np.median(log_log_curvature(surface, frequency)))

    curvature = {}
    for kind in ("oms", "tm"):
        template = normalized_template(frequency, TIMES, orbits, kind=kind)[0]
        curvature[kind] = float(np.median(log_log_curvature(surface / template, frequency)))

    assert curvature["oms"] < 1.0e-3 * raw
    assert curvature["oms"] < 1.0e-3 * curvature["tm"]
