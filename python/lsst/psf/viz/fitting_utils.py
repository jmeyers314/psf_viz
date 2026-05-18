"""Shared utilities for danish-based PSF/wavefront fitting PipelineTasks."""

from dataclasses import dataclass, replace as dc_replace
from pathlib import Path

import astropy.units as u
import batoid
import danish
import numpy as np
import os
import yaml
from astropy.coordinates import Angle
from astropy.table import QTable
from networkx import NetworkXError
from numpy.typing import NDArray
from scipy.special import erfinv

from lsst.afw.cameraGeom import Camera, PIXELS, FIELD_ANGLE
from lsst.daf.butler import DataCoordinate
from lsst.geom import Point2D

from StarSharp import FieldCoords, RaytracedOpticalModel, State, StateFactory


__all__ = [
    "EXTRA_DETNUMS",
    "INTRA_DETNUMS",
    "Triplet",
    "str_to_array",
    "iqr_var",
    "compute_donut_stats",
    "get_star",
    "get_donut_quality",
    "get_triplets",
    "make_donut_factory",
    "get_batoid_zref",
    "get_donut_table",
    "get_star_table",
    "get_model",
    "get_sensitivity",
    "attach_zref",
    "attach_zref_cwfs",
    "adjust_triplet_quanta",
]

EXTRA_DETNUMS = [191, 195, 199, 203]
INTRA_DETNUMS = [192, 196, 200, 204]


@dataclass(frozen=True)
class Triplet:
    intra_stamp: NDArray   # CCS
    extra_stamp: NDArray   # CCS
    focus_stamp: NDArray   # CCS
    detector: int
    x: float               # CCS pixels
    y: float               # CCS pixels
    thx: float             # radians, CCS
    thy: float             # radians, CCS
    intra_quality: float
    extra_quality: float
    bad_focus: bool


def str_to_array(s):
    """Parse a comma/range string like '0-9,10-18,30-38' into a numpy integer array."""
    if isinstance(s, (list, np.ndarray)):
        return np.array(s)
    result = []
    for part in s.split(","):
        if "-" in part:
            start, end = map(int, part.split("-"))
            result.extend(range(start, end + 1))
        else:
            result.append(int(part))
    return np.array(result)


def iqr_var(arr):
    """Variance estimate from the inter-quartile range (robust against outliers)."""
    q25, q75 = np.nanquantile(arr, [0.25, 0.75])
    constant = 2 * np.sqrt(2) * erfinv(0.5)  # ~1.349 for normal distribution
    return ((q75 - q25) / constant) ** 2


def compute_donut_stats(donut_arr, mask):
    """Compute SNR and quality flags for a single donut image.

    Returns (var, bkg, flux, flux_err, bad_mask, selected).
    Donut region: 30 < r < 79 pixels.  Background: r > 100 pixels.
    Selection: 500 < flux/flux_err < 1e6 and no bad pixels.
    """
    bitmask = mask.getPlaneBitMask(["BAD", "CR", "INTRP", "SAT", "SUSPECT", "NO_DATA"])
    bad_mask = np.mean((mask.array & bitmask) != 0) > 0.1

    n = donut_arr.shape[0]
    x = np.linspace(-n / 2, n / 2, n)
    xx, yy = np.meshgrid(x, x)
    rr = np.hypot(xx, yy)
    donut_mask = (rr > 30) & (rr < 79)
    corners = rr > 100

    bkg = np.nanmedian(donut_arr[corners])
    subtracted = donut_arr - bkg
    var = iqr_var((subtracted[1:] - subtracted[:-1])[~donut_mask[1:]]) / 2
    flux = np.sum(subtracted[donut_mask])
    flux_err = np.sqrt(np.sum(donut_mask) * var)
    selected = (flux / flux_err > 500) and (flux / flux_err < 1_000_000) and not bad_mask
    return var, bkg, flux, flux_err, bad_mask, selected


def get_star(pvi, x, y, n=16):
    """Extract a 2n×2n CCS stamp centered on (x,y) with centroid refinement.

    pvi : loaded Exposure in DVCS orientation.
    x, y : CCS coordinates.
    Returns (stamp, bad) where bad=True if any masked pixels are present.
    """
    n0 = int(n * 1.5)
    stamp0 = pvi.image.array.T[
        int(y) - n0:int(y) + n0,
        int(x) - n0:int(x) + n0,
    ]
    xx = np.arange(-n0, n0)
    xx, yy = np.meshgrid(xx, xx)
    sum0 = np.sum(stamp0)
    x0 = int(np.sum(stamp0 * xx) / sum0) + x
    y0 = int(np.sum(stamp0 * yy) / sum0) + y
    stamp = pvi.image.array.T[
        int(y0) - n:int(y0) + n,
        int(x0) - n:int(x0) + n,
    ]
    mask = pvi.mask.array.T[
        int(y0) - n:int(y0) + n,
        int(x0) - n:int(x0) + n,
    ]
    bitmask = pvi.mask.getPlaneBitMask(["BAD", "CR", "INTRP", "SAT", "SUSPECT", "NO_DATA"])
    bad = (mask & bitmask) != 0
    return stamp, np.any(bad)


def get_donut_quality(stamp):
    """Fraction of flux in the donut annulus vs inner hole and outer wings (higher = better)."""
    xx = np.arange(-stamp.shape[0] // 2, stamp.shape[0] // 2)
    xx, yy = np.meshgrid(xx, xx)
    rr = np.hypot(xx, yy)
    tot = np.sum(stamp)
    inner = np.sum(stamp * (rr < 25))
    outer = np.sum(stamp * ((rr > 81) & (rr < 85)))
    return 1 - (inner + outer) / tot


def get_triplets(intra_stamps, extra_stamps, focus_pvi, detector, max_stars=3, n_focus=10):
    """Find matched intra/extra/focus triplets for a single detector.

    Parameters
    ----------
    intra_stamps, extra_stamps : DonutStamps (loaded)
    focus_pvi : loaded Exposure for the focal visit
    detector : Camera detector object
    max_stars : maximum number of triplets to return (sorted by quality)
    n_focus : half-size of focus stamp in pixels

    Returns list of Triplet objects, highest quality first.
    """
    stars = []
    for in_stamp, (in_y, in_x) in zip(intra_stamps, intra_stamps.getCentroidPositions()):  # DVCS -> CCS
        for ex_stamp, (ex_y, ex_x) in zip(extra_stamps, extra_stamps.getCentroidPositions()):
            dist = np.hypot(in_x - ex_x, in_y - ex_y)
            if dist >= 50:
                continue
            x = np.mean([in_x, ex_x])
            y = np.mean([in_y, ex_y])
            # CCS -> DVCS -> field -> CCS (see star_triplet.py coordinate convention)
            thy, thx = detector.transform(Point2D(y, x), PIXELS, FIELD_ANGLE)
            try:
                focus_stamp, bad_focus = get_star(focus_pvi, x, y, n=n_focus)
            except (ValueError, IndexError):
                continue
            expected = 2 * n_focus
            if focus_stamp.shape != (expected, expected):
                continue
            intra_stamp = in_stamp.stamp_im.image.array[1:, 1:].T  # DVCS -> CCS
            extra_stamp = ex_stamp.stamp_im.image.array[1:, 1:].T  # DVCS -> CCS
            stars.append(Triplet(
                intra_stamp=intra_stamp,
                extra_stamp=extra_stamp,
                focus_stamp=focus_stamp,
                detector=detector.getId(),
                x=x,
                y=y,
                thx=thx,
                thy=thy,
                intra_quality=get_donut_quality(intra_stamp),
                extra_quality=get_donut_quality(extra_stamp),
                bad_focus=bad_focus,
            ))
    stars = [s for s in stars if not s.bad_focus]
    stars.sort(key=lambda s: (s.intra_quality + s.extra_quality) / 2, reverse=True)
    return stars[:max_stars]


def make_donut_factory():
    """Construct a danish.DonutFactory with the Rubin telescope obscuration parameters."""
    path = Path(danish.datadir) / "RubinObsc.yaml"
    with open(path) as f:
        mask_params = yaml.safe_load(f)
    return danish.DonutFactory(mask_params=mask_params)


def get_batoid_zref(telescope, thx, thy, wavelength_nm, jmax=66):
    """Compute reference Zernike coefficients (meters) at a single field angle via batoid."""
    return batoid.zernikeTA(
        telescope,
        thx, thy,
        wavelength_nm * 1e-9,
        eps=0.612,
        focal_length=10.31,
        jmax=jmax,
    ) * wavelength_nm * 1e-9


def get_donut_table(stampss, camera, max_donut_per_ccd=2):
    """Extract donut images and compute field angles from a list of stamp handles.

    Returns a QTable with columns: detector, x, y, arr, var, bkg, flux, flux_err,
    bad_mask, selected, thx, thy.
    """
    from tqdm import tqdm

    rows = []
    for stamps_handle in tqdm(stampss, desc="Processing donuts"):
        det = stamps_handle.dataId["detector"]
        stamps = stamps_handle.get()
        for i, (stamp, (y, x)) in enumerate(zip(stamps, stamps.getCentroidPositions())):
            donut_arr = stamp.wep_im.image[1:, 1:]
            mask = stamp.stamp_im.mask
            var, bkg, flux, flux_err, bad_mask, selected = compute_donut_stats(donut_arr, mask)
            rows.append((det, x, y, donut_arr, var, bkg, flux, flux_err, bad_mask, selected))
            if i >= max_donut_per_ccd - 1:
                break
    donut_table = QTable(
        rows=rows,
        names=["detector", "x", "y", "arr", "var", "bkg", "flux", "flux_err", "bad_mask", "selected"],
    )
    thxs = []
    thys = []
    for row in donut_table:
        fc_pix = Point2D(row["y"], row["x"])  # CCS -> DVCS
        fc_field_angle = camera[row["detector"]].transform(fc_pix, PIXELS, FIELD_ANGLE)  # DVCS
        thy, thx = fc_field_angle  # -> CCS
        thxs.append(thx)
        thys.append(thy)
    donut_table["thx"] = thxs * u.rad
    donut_table["thy"] = thys * u.rad
    return donut_table


def get_star_table(pvis, starcats, camera, max_stars_per_det=10, n=16):
    """Extract focus PSF star cutouts and compute field angles.

    Returns a QTable with columns: detector, x, y, arr, bad, thx, thy.
    Stars are selected from calib_psf_used, sorted by SNR, top max_stars_per_det taken.
    """
    from tqdm import tqdm

    rows = []
    for pvi_handle in tqdm(pvis, desc="Processing PSF stars"):
        det = pvi_handle.dataId["detector"]
        starcat_handle = next(
            (c for c in starcats if c.dataId["detector"] == det), None
        )
        if starcat_handle is None:
            continue
        starcat = starcat_handle.get()
        pvi = pvi_handle.get()
        starcat = starcat[starcat["calib_psf_used"]]
        starcat["snr"] = (
            starcat["base_GaussianFlux_instFlux"] /
            starcat["base_GaussianFlux_instFluxErr"]
        )
        starcat.sort("snr", reverse=True)
        for row in starcat[:max_stars_per_det]:
            x = row["slot_Centroid_y"]  # DVCS -> CCS
            y = row["slot_Centroid_x"]
            try:
                star_arr, bad = get_star(pvi, x, y, n=n)
            except (ValueError, IndexError):
                continue
            if star_arr.shape != (2 * n, 2 * n):
                continue
            rows.append((det, x, y, star_arr, bad))
    star_table = QTable(
        rows=rows,
        names=["detector", "x", "y", "arr", "bad"],
    )
    thxs = []
    thys = []
    for row in star_table:
        fc_pix = Point2D(row["y"], row["x"])  # CCS -> DVCS
        fc_field_angle = camera[row["detector"]].transform(fc_pix, PIXELS, FIELD_ANGLE)  # DVCS
        thy, thx = fc_field_angle  # -> CCS
        thxs.append(thx)
        thys.append(thy)
    star_table["thx"] = thxs * u.rad
    star_table["thy"] = thys * u.rad
    return star_table


def get_model(rtp, band, camera):
    """Build a StarSharp RaytracedOpticalModel and auto-focus on science sensors."""
    import time
    from batoid_rubin import LSSTBuilder

    fiducial = batoid.Optic.fromYaml(f"Rubin_v3.14_{band}.yaml")
    builder = LSSTBuilder(
        fiducial,
        dof_coord_system="OCS",
        flip_m2_bending_modes=False,
        dof_angle_units="degree",
        inex_optic="Detector",
    )
    wavelength = dict(
        u=370.9, g=476.7, r=619.4, i=753.9, z=866.8, y=973.9,
    )[band] * u.nm
    model = RaytracedOpticalModel(builder, rtp=rtp, wavelength=wavelength, camera=camera)
    t0 = time.time()
    fc_optimize = model.make_ccd_field(detnums=list(range(4, 189, 9)))
    guess = State([0.0, 0.0, 0.0], basis="x", use_dof=[5, 8, 9], n_dof=50)
    offset = model.optimize(guess, field=fc_optimize)
    model = RaytracedOpticalModel(builder, rtp=rtp, wavelength=wavelength, camera=camera, offset=offset)
    print(f"Initial focus took {time.time() - t0:.1f} seconds")
    return model


def get_sensitivity(use_dof_array, n_keep):
    """Load the MTAOS sensitivity matrix and construct a StateFactory.

    Returns (danish_sensitivity, state_factory) where danish_sensitivity has
    shape (n_keep, kmax+1, jmax+1) suitable for DZBasisMultiDonutModel.
    """
    mttcs_dir = Path(os.environ["TS_CONFIG_MTTCS_DIR"])
    mtaos_dir = mttcs_dir / "MTAOS/v13/ofc/"
    senspath = mtaos_dir / "sensitivity_matrix" / "lsst_sensitivity_dz_31_29_50.yaml"
    with open(senspath) as f:
        sens = np.array(yaml.safe_load(f))
    normpath = mtaos_dir / "normalization_weights" / "range-fwhm.yaml"
    with open(normpath) as f:
        norm = np.array(yaml.safe_load(f))
    ss = -np.array(sens)
    nn = np.array(norm)
    sf = StateFactory(ss, nn, use_dof=use_dof_array, n_keep=n_keep)
    kmax = 10
    danish_sensitivity = ss[:kmax + 1, :, use_dof_array] @ sf.Vh.T * 1e-6  # micron -> meters
    return danish_sensitivity, sf


def attach_zref(table, model, rtp, camera, ref_jmax=66, focus="intra"):
    """Compute per-row reference Zernikes via StarSharp for a single focus type.

    Attaches a 'z_ref' column (shape: (ref_jmax+1,) per row) to the table.
    focus : "intra", "extra", or "focal"
    """
    fc = FieldCoords.from_builder(
        table["thx"], table["thy"],
        builder=model.builder,
        wavelength=model.wavelength,
        frame="ccs",
        rtp=rtp,
        camera=camera,
    )
    z_ref_obj = model.zernikes(fc, jmax=ref_jmax, algorithm="ta", focus=focus)
    table["z_ref"] = z_ref_obj.coefs
    return table


def attach_zref_cwfs(donut_table, model, rtp, camera, ref_jmax=66):
    """Compute per-row reference Zernikes for a mixed intra/extra CWFS donut table.

    Identifies intra/extra sensors by detector number (INTRA_DETNUMS / EXTRA_DETNUMS)
    and attaches a 'z_ref' column.
    """
    fc = FieldCoords.from_builder(
        donut_table["thx"], donut_table["thy"],
        builder=model.builder,
        wavelength=model.wavelength,
        frame="ccs",
        rtp=rtp,
        camera=camera,
    )
    extra_mask = np.isin(donut_table["detector"], EXTRA_DETNUMS)
    intra_mask = np.isin(donut_table["detector"], INTRA_DETNUMS)

    extra_z_ref = model.zernikes(
        fc[extra_mask], jmax=ref_jmax, algorithm="ta", focus="extra",
    )
    intra_z_ref = model.zernikes(
        fc[intra_mask], jmax=ref_jmax, algorithm="ta", focus="intra",
    )

    z_ref_coefs = np.zeros((len(fc), ref_jmax + 1))
    z_ref_coefs[extra_mask] = extra_z_ref.coefs.to_value(u.micron)
    z_ref_coefs[intra_mask] = intra_z_ref.coefs.to_value(u.micron)

    z_ref_combined = dc_replace(
        intra_z_ref,
        coefs=z_ref_coefs * u.micron,
        field=fc,
    )
    donut_table["z_ref"] = z_ref_combined.coefs
    return donut_table


def get_rtp(stamps_handle):
    """Extract the rotated telescope position angle from stamp metadata."""
    stamps = stamps_handle.get()
    parallactic_angle = Angle(stamps.metadata["BORESIGHT_PAR_ANGLE_RAD"] * u.radian)
    rsp = Angle(stamps.metadata["BORESIGHT_ROT_ANGLE_RAD"] * u.radian)
    return parallactic_angle - rsp - Angle(90 * u.deg)


def adjust_triplet_quanta(adjuster, copy_from_focal=()):
    """Merge focal-group quanta into intra/extra quanta for triplet tasks.

    For each intra/extra quantum (group containing '#'), finds the corresponding
    focal quantum (same group without '#'), copies pvis and any connections named
    in copy_from_focal, then removes the focal quantum.

    Parameters
    ----------
    copy_from_focal : iterable of str
        Additional connection names to copy from the focal quantum (e.g. ("starcats",)).
    """
    quanta_to_remove = []
    for quantum_id in adjuster.iter_data_ids():
        if "#" in quantum_id["group"]:
            pvi_quantum_id = DataCoordinate.standardize(
                quantum_id, group=quantum_id["group"].split("#")[0]
            )
            try:
                pvi_ids = adjuster.get_inputs(pvi_quantum_id)["pvis"]
            except NetworkXError:
                quanta_to_remove.append(quantum_id)
                continue
            stamp_ids = adjuster.get_inputs(quantum_id)["stamps"]
            if len(stamp_ids) == 0 or len(pvi_ids) == 0:
                quanta_to_remove.append(quantum_id)
                continue
            extra_visit_id = max(s["visit"] for s in stamp_ids)
            focal_visit_id = extra_visit_id + 1

            # Collect extra connection inputs from the focal quantum
            extra_conn_ids = {}
            for conn_name in copy_from_focal:
                try:
                    extra_conn_ids[conn_name] = adjuster.get_inputs(pvi_quantum_id)[conn_name]
                except (NetworkXError, KeyError):
                    extra_conn_ids[conn_name] = []

            for detector in set(s["detector"] for s in stamp_ids):
                pvi_id = DataCoordinate.standardize(
                    stamp_ids[0], visit=focal_visit_id, detector=detector,
                )
                if pvi_id in pvi_ids:
                    adjuster.add_input(quantum_id, "pvis", DataCoordinate.standardize(pvi_id))
                for conn_name, conn_ids in extra_conn_ids.items():
                    target_id = DataCoordinate.standardize(
                        stamp_ids[0], visit=focal_visit_id, detector=detector,
                    )
                    if target_id in conn_ids:
                        adjuster.add_input(
                            quantum_id, conn_name, DataCoordinate.standardize(target_id)
                        )
        else:
            quanta_to_remove.append(quantum_id)
    for quantum_id in quanta_to_remove:
        adjuster.remove_quantum(quantum_id)
