"""Check the angle labels against samples read back from the actual Zarr stores."""

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from datagenerator.Seismic import SeismicVolume


@pytest.mark.parametrize(
    "qc, requested",
    [
        (False, (7, 15, 24)),
        (True, (7, 15, 24)),
        (True, (0, 15, 24)),
        (True, (7, 15, 45)),
        (True, (24, 0, 45)),
    ],
)
def test_angle_outputs(tmp_path, qc, requested):
    factors = (2, 3, 4)
    cfg = SimpleNamespace(
        incident_angles=requested,
        model_qc_volumes=qc,
        noise_ss=np.random.SeedSequence(1),
        verbose=False,
        model_store={"faulted_depth": np.empty((2, 3, 129))},
        create_array=lambda name, shape: np.empty(shape),
        rpm_scaling_factors=dict(nearfactor=2, midfactor=3, farfactor=4),
        work_subfolder=str(tmp_path),
        digi=4,
        date_stamp="test",
    )
    volume = SeismicVolume(cfg, None, None)
    data = np.random.default_rng(123).normal(size=volume.rfc_raw.shape)
    expected = volume._scale_seismic(data)
    normalized = volume.write_final_cubes_to_disk(data, "rfc")

    folder = tmp_path / "seismic"
    assert len(list(folder.glob("*.zarr"))) == 2 * len(requested)
    for angle, factor in zip(requested, factors):
        index = volume.angles.index(angle)
        for suffix, samples in [
            ("", expected[index] * factor),
            ("_normalized", normalized[index]),
        ]:
            path = folder / f"rfc_{angle}_degrees{suffix}_test.zarr"
            with xr.open_zarr(path) as ds:
                assert ds.amplitude.attrs["angle_deg"] == angle
                np.testing.assert_allclose(ds.amplitude.values, samples)


def test_qc_augmentations_preserve_requested_stacks(monkeypatch):
    volume = SeismicVolume.__new__(SeismicVolume)
    volume.cfg = SimpleNamespace(
        incident_angles=(7, 15, 24), cube_shape=(1, 1, 8), digi=4
    )
    volume.angles = (0, 7, 15, 24, 45)
    volume.faults = SimpleNamespace(faulted_depth_maps=np.zeros((1, 1, 1)))
    data = np.arange(40.0).reshape(5, 1, 1, 8)
    # Identity moveout and stretch isolate selection from the random transforms.
    monkeypatch.setattr(
        volume,
        "compute_randomRMO_1D",
        lambda n, angles, **kw: np.tile(np.arange(n), (len(angles), 1)).T,
    )
    monkeypatch.setattr(volume, "write_final_cubes_to_disk", lambda arr, name: arr)
    moved = volume.apply_rmo(data)
    np.testing.assert_array_equal(moved[1:4], data[1:4])

    written = {}
    monkeypatch.setattr(
        volume, "augment_data_and_labels", lambda arr, seabed: (arr, None)
    )
    monkeypatch.setattr(
        volume, "write_cube_to_disk", lambda arr, name: written.update({name: arr})
    )
    volume.apply_augmentations(moved)
    for index, angle in enumerate(volume.cfg.incident_angles, start=1):
        np.testing.assert_array_equal(
            written[f"seismicCubes_cumsum_{angle}_degrees_normalized_augmented"],
            data[index],
        )
