from dataclasses import replace

import astropy.units as u
import batoid
import danish
import numpy as np
import time
import os
import yaml
from astropy.coordinates import Angle
from astropy.table import QTable
from batoid_rubin import LSSTBuilder
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from pathlib import Path
from scipy.optimize import least_squares
from scipy.special import erfinv
from StarSharp import FieldCoords, RaytracedOpticalModel, State, StateFactory
from tqdm import tqdm

import lsst.pex.config as pexConfig
import lsst.pipe.base as pipeBase
import lsst.pipe.base.connectionTypes as ct
from lsst.afw.cameraGeom import Camera, PIXELS, FIELD_ANGLE
from lsst.daf.butler import DeferredDatasetHandle
from lsst.geom import Point2D


DOF_NAMES = []
for component in ["M2", "Cam"]:
    for dof in ["dz", "dx", "dy", "rx", "ry"]:
        DOF_NAMES.append(f"{component} {dof}")
for component in ["M1M3", "M2"]:
    for dof in range(1, 21):
        DOF_NAMES.append(f"{component} B{dof}")
EXTRA_DETNUMS = [191, 195, 199, 203]
INTRA_DETNUMS = [192, 196, 200, 204]


def str_to_array(s):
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
    q25, q75 = np.nanquantile(arr, [0.25, 0.75])
    constant = 2 * np.sqrt(2) * erfinv(0.5)  # ~1.349 for normal distribution
    return ((q75-q25)/constant)**2


def compute_donut_stats(donut_arr, mask):
    """
    var: variance estimate from shift-and-subtract in not-the-donut region
    bkg: background level estimate from edge pixels
    flux: total flux in the donut region after background subtraction
    flux_err: flux error estimate from var and number of pixels in the donut region
    bad_mask: boolean flag indicating whether any pixels in the donut are masked as bad
    selected: boolean flag indicating whether this donut passes selection criteria based on SNR and variance ratio
    """
    bitmask = mask.getPlaneBitMask(["BAD", "CR", "INTRP", "SAT", "SUSPECT", "NO_DATA"])
    bad_mask = np.mean((mask.array & bitmask) != 0) > 0.1

    n = donut_arr.shape[0]
    x = np.linspace(-n/2, n/2, n)
    xx, yy = np.meshgrid(x, x)
    rr = np.hypot(xx, yy)
    donut_mask = (rr > 30) & (rr < 79)
    corners = rr > 100

    # Estimate variance from shift-and-subtract in mask
    bkg = np.nanmedian(donut_arr[corners])
    subtracted = donut_arr - bkg
    var = iqr_var((subtracted[1:] - subtracted[:-1])[~donut_mask[1:]]) / 2
    flux = np.sum(subtracted[donut_mask])
    flux_err = np.sqrt(np.sum(donut_mask) * var)
    selected = (flux/flux_err > 500) and (flux/flux_err < 1_000_000) and not bad_mask
    return var, bkg, flux, flux_err, bad_mask, selected


def get_star(pvi, x, y, n=16):
    n0 = int(n * 1.5)
    stamp0 = pvi.image.array.T[
        int(y)-n0:int(y)+n0,
        int(x)-n0:int(x)+n0,
    ]
    xx = np.arange(-n0, n0)
    xx, yy = np.meshgrid(xx, xx)
    sum0 = np.sum(stamp0)
    x0 = int(np.sum(stamp0*xx)/sum0) + x
    y0 = int(np.sum(stamp0*yy)/sum0) + y
    stamp = pvi.image.array.T[
        int(y0)-n:int(y0)+n,
        int(x0)-n:int(x0)+n,
    ]
    mask = pvi.mask.array.T[
        int(y0)-n:int(y0)+n,
        int(x0)-n:int(x0)+n,
    ]
    bitmask = pvi.mask.getPlaneBitMask(["BAD", "CR", "INTRP", "SAT", "SUSPECT", "NO_DATA"])
    bad = ((mask & bitmask) != 0)
    return stamp, np.any(bad)  # transpose DVCS => CCS


class DonutPsfProjection(
    pipeBase.PipelineTaskConnections,
    dimensions=("instrument", "visit")
):
    pvis = ct.Input(
        name="preliminary_visit_image",
        doc="science images",
        dimensions=("instrument", "visit", "detector"),
        storageClass="Exposure",
        multiple=True,
        deferLoad=True,
        deferGraphConstraint=True,
    )
    starcats = ct.Input(
        name="single_visit_psf_star",
        doc="star catalogs",
        dimensions=("instrument", "visit", "detector"),
        storageClass="ArrowAstropy",
        multiple=True,
        deferLoad=True,
        deferGraphConstraint=True,
    )
    stampss = ct.Input(
        name="donutStampsCwfs",
        doc="donut stamps",
        dimensions=("instrument", "visit", "detector"),
        storageClass="StampsBase",
        multiple=True,
        deferLoad=True,
        deferGraphConstraint=True,
    )
    camera = ct.PrerequisiteInput(
        name="camera",
        doc="camera geometry",
        dimensions=("instrument",),
        storageClass="Camera",
        isCalibration=True,
    )
    multi_spot_plot = ct.Output(
        doc="Multi-spot plot",
        dimensions=("instrument", "visit"),
        storageClass="Plot",
        name="donut_psf_projection_spot_plot",
    )


class DonutPsfProjectionConfig(
    pipeBase.PipelineTaskConfig,
    pipelineConnections=DonutPsfProjection,
):
    use_dof = pexConfig.Field[str](
        doc="which degree of freedom to use for the projection",
        # default="0-9,10-16,30-34",
        default="0-9,10-18,30-38",
    )
    n_keep = pexConfig.Field[int](
        doc="number of vmodes to keep",
        default=14,
    )
    max_donut_per_ccd = pexConfig.Field[int](
        doc="maximum number of donuts to use per CCD",
        default=2,
    )
    ref_jmax = pexConfig.Field[int](
        doc="maximum j index for reference zernike calculation",
        default=66,
    )


class DonutPsfProjection(pipeBase.PipelineTask):
    ConfigClass = DonutPsfProjectionConfig
    _DefaultName = "donutPsfProjection"

    def get_rtp(self, stampss):
        stamps = stampss[0].get()
        parallactic_angle = Angle(stamps.metadata["BORESIGHT_PAR_ANGLE_RAD"] * u.radian)
        rsp = Angle(stamps.metadata["BORESIGHT_ROT_ANGLE_RAD"] * u.radian)
        rtp = parallactic_angle - rsp - Angle(90 * u.deg)
        return rtp

    def get_donut_table(self, stampss, camera):
        rows = []
        for stamps in tqdm(stampss, desc="Processing corners"):
            det = stamps.dataId["detector"]
            stamps = stamps.get()
            for i, (stamp, (y, x)) in enumerate(zip(stamps, stamps.getCentroidPositions())):
                donut_arr = stamp.wep_im.image[1:, 1:]
                mask = stamp.stamp_im.mask
                var, bkg, flux, flux_err, bad_mask, selected = compute_donut_stats(donut_arr, mask)
                rows.append((det, x, y, donut_arr, var, bkg, flux, flux_err, bad_mask, selected))
                if i >= self.config.max_donut_per_ccd - 1:
                    break
        donut_table = QTable(
            rows=rows,
            names=["detector", "x", "y", "arr", "var", "bkg", "flux", "flux_err", "bad_mask", "selected"]
        )
        thxs = []
        thys = []
        for row in donut_table:
            fc_pix = Point2D(row["y"], row["x"]) # transpose CCS -> DVCS
            fc_field_angle = camera[row["detector"]].transform(fc_pix, PIXELS, FIELD_ANGLE) # DVCS
            thy, thx = fc_field_angle # -> CCS
            thxs.append(thx)
            thys.append(thy)
        donut_table["thx"] = thxs * u.rad
        donut_table["thy"] = thys * u.rad
        return donut_table

    def get_star_table(self, pvis, starcats, camera):
        rows = []
        for pvi in tqdm(pvis, desc="Processing ccds"):
            det = pvi.dataId["detector"]
            for starcat in starcats:
                if det == starcat.dataId["detector"]:
                    break
            else:
                continue
            starcat = starcat.get()
            pvi = pvi.get()
            starcat = starcat[starcat["calib_psf_used"]]
            starcat["snr"] = (
                starcat["base_GaussianFlux_instFlux"] /
                starcat["base_GaussianFlux_instFluxErr"]
            )
            starcat.sort("snr", reverse=True)
            # Just always choose the 10 brightest
            for row in starcat[:10]:
                # DVCS => CCS
                x = row["slot_Centroid_y"]
                y = row["slot_Centroid_x"]
                try:
                    star_arr, bad = get_star(pvi, x, y, n=16)
                except ValueError:
                    continue
                if star_arr.shape != (32, 32):
                    continue
                rows.append((det, x, y, star_arr, bad))
        star_table = QTable(
            rows=rows,
            names=["detector", "x", "y", "arr", "bad"]
        )
        thxs = []
        thys = []
        for row in star_table:
            fc_pix = Point2D(row["y"], row["x"]) # transpose CCS -> DVCS
            fc_field_angle = camera[row["detector"]].transform(fc_pix, PIXELS, FIELD_ANGLE) # DVCS
            thy, thx = fc_field_angle # -> CCS
            thxs.append(thx)
            thys.append(thy)
        star_table["thx"] = thxs * u.rad
        star_table["thy"] = thys * u.rad
        return star_table

    def plot_donuts(self, donut_table) -> Figure:
        """Return a 4x4 Figure showing all donuts with selection statistics.

        Each cell displays the donut image with flux/flux_err, var1, and var2
        annotated.  Donuts that fail selection are crossed out with red lines.
        """
        import matplotlib.pyplot as plt

        nrows, ncols = 4, 4
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3, nrows * 3))
        axes = np.array(axes)

        for idx, ax in enumerate(axes.flat):
            ax.set_xticks([])
            ax.set_yticks([])
            if idx >= len(donut_table):
                ax.axis("off")
                continue

            row = donut_table[idx]
            arr = row["arr"]
            vmax = np.nanquantile(arr, 0.995)
            ax.imshow(
                arr,
                origin="lower",
                vmin=-vmax, vmax=vmax,
                cmap="berlin_r",
                aspect="equal",
            )

            # Add circles at radii 30, 79, 100 pixels
            center = arr.shape[0] / 2 - 0.5
            for radius in [30, 79, 100]:
                circle = Circle((center, center), radius, fill=False, edgecolor="white", linewidth=0.5, alpha=0.7)
                ax.add_patch(circle)

            ax.set_xlim(-0.5, arr.shape[1] - 0.5)
            ax.set_ylim(-0.5, arr.shape[0] - 0.5)

            snr = float(row["flux"] / row["flux_err"])
            var = float(row["var"])
            bkg = float(row["bkg"])
            ax.set_title(
                f"SNR={snr:.1f}\nvar={var:.1f} bkg={bkg:.1f} bad_mask={row['bad_mask']}",
                fontsize=7,
                pad=2,
            )

            if not row["selected"]:
                ax.plot(
                    [0, 1], [0, 1],
                    transform=ax.transAxes,
                    color="red", linewidth=2,
                )
                ax.plot(
                    [0, 1], [1, 0],
                    transform=ax.transAxes,
                    color="red", linewidth=2,
                )

        fig.tight_layout()
        return fig

    def plot_stars(self, star_table) -> Figure:
        """Return a 14x15 Figure showing all stars with bad-star indicators.

        Stars marked as bad are crossed out with red lines.
        """
        import matplotlib.pyplot as plt

        nrows, ncols = 14, 15
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.5, nrows * 1.5))
        axes = np.array(axes)

        for idx, ax in enumerate(axes.flat):
            ax.set_xticks([])
            ax.set_yticks([])
            if idx >= len(star_table):
                ax.axis("off")
                continue

            row = star_table[idx]
            arr = row["arr"]
            vmax = np.nanquantile(arr, 0.995)
            ax.imshow(
                arr,
                origin="lower",
                vmin=-vmax, vmax=vmax,
                cmap="berlin_r",
                aspect="equal",
            )

            # Add circles at radii 30, 70, 100 pixels
            center = arr.shape[0] / 2 - 0.5
            for radius in [30, 70, 100]:
                circle = Circle((center, center), radius, fill=False, edgecolor="white", linewidth=0.5, alpha=0.7)
                ax.add_patch(circle)

            ax.set_xlim(-0.5, arr.shape[1] - 0.5)
            ax.set_ylim(-0.5, arr.shape[0] - 0.5)

            if row["bad"]:
                ax.plot(
                    [0, 1], [0, 1],
                    transform=ax.transAxes,
                    color="red", linewidth=2,
                )
                ax.plot(
                    [0, 1], [1, 0],
                    transform=ax.transAxes,
                    color="red", linewidth=2,
                )

        fig.tight_layout()
        return fig

    def runQuantum(self, butlerQC, inputRefs, outputRefs):
        inputs = butlerQC.get(inputRefs)
        outputs = self.run(**inputs)
        butlerQC.put(outputs, outputRefs)

    def get_model(self, rtp, band, camera):
        fiducial = batoid.Optic.fromYaml(f"Rubin_v3.14_{band}.yaml")
        builder = LSSTBuilder(
            fiducial,
            dof_coord_system="OCS",
            flip_m2_bending_modes=False,
            dof_angle_units="degree",
            inex_optic="Detector",
        )
        wavelength = dict(
            u=370.9,
            g=476.7,
            r=619.4,
            i=753.9,
            z=866.8,
            y=973.9,
        )[band] * u.nm
        model = RaytracedOpticalModel(
            builder,
            rtp = rtp,
            wavelength = wavelength,
            camera = camera,
        )
        t0 = time.time()
        fc_optimize = model.make_ccd_field(detnums=list(range(4, 189, 9)))
        guess = State([0.0, 0.0, 0.0], basis="x", use_dof=[5,8,9], n_dof=50)
        offset = model.optimize(guess, field=fc_optimize)
        model = RaytracedOpticalModel(
            builder,
            rtp = rtp,
            wavelength = wavelength,
            camera = camera,
            offset = offset,
        )
        t1 = time.time()
        print(f"Initial focus took {t1-t0:.1f} seconds")

        return model

    def get_sensitivity(self, use_dof):
        # Load MTAOS sensitivity matrix
        mttcs_dir = Path(os.environ["TS_CONFIG_MTTCS_DIR"])
        mtaos_dir = mttcs_dir / "MTAOS/v13/ofc/"

        senspath = mtaos_dir / "sensitivity_matrix" / "lsst_sensitivity_dz_31_29_50.yaml"
        with open(senspath, "r") as f:
            sens = np.array(yaml.safe_load(f))
        normpath = mtaos_dir / "normalization_weights" / "range-fwhm.yaml"
        with open(normpath, "r") as f:
            norm = np.array(yaml.safe_load(f))

        n_keep = self.config.n_keep
        ss = -np.array(sens)
        nn = np.array(norm)
        sf = StateFactory(
            ss,
            nn,
            use_dof=use_dof,
            n_keep=n_keep,
        )
        kmax = 10
        danish_sensitivity = ss[:kmax+1, :, use_dof] @ sf.Vh.T * 1e-6 # micron -> meters
        return danish_sensitivity, sf

    def attach_zref(self, donut_table, model, rtp, camera):
        fc = FieldCoords.from_builder(
            donut_table["thx"], donut_table["thy"],
            builder=model.builder,
            wavelength=model.wavelength,
            frame="ccs",
            rtp=rtp,
            camera=camera
        )
        extra_z_ref = model.zernikes(
            fc[np.isin(fc.detnum, EXTRA_DETNUMS)],
            jmax=self.config.ref_jmax,
            algorithm="ta",
            focus="extra",
        )
        intra_z_ref = model.zernikes(
            fc[np.isin(fc.detnum, INTRA_DETNUMS)],
            jmax=self.config.ref_jmax,
            algorithm="ta",
            focus="intra",
        )

        z_ref_coefs = np.zeros((len(fc), self.config.ref_jmax+1))
        z_ref_coefs[np.isin(fc.detnum, EXTRA_DETNUMS)] = extra_z_ref.coefs.to_value(u.micron)
        z_ref_coefs[np.isin(fc.detnum, INTRA_DETNUMS)] = intra_z_ref.coefs.to_value(u.micron)
        z_ref = replace(
            intra_z_ref,
            coefs = z_ref_coefs * u.micron,
            field = fc,
        )
        donut_table["z_ref"] = z_ref.coefs
        return donut_table

    def fit(
        self,
        sensitivity,
        donut_table,
        sf,
    ):
        with open(Path(danish.datadir) / "RubinObsc.yaml") as f:
            mask_params = yaml.safe_load(f)
        factory = danish.DonutFactory(
            mask_params = mask_params
        )
        fitter = danish.DZBasisMultiDonutModel(
            factory,
            sensitivity = sensitivity.transpose(2,0,1),
            bkg_order = 0,
            z_refs = donut_table["z_ref"].to_value(u.meter),
            thxs = donut_table["thx"].to_value(u.rad),
            thys = donut_table["thy"].to_value(u.rad),
            field_radius=np.deg2rad(1.75),
            npix = 159,
        )

        guess = fitter.pack_params(
            fluxes = np.array(donut_table["flux"][donut_table["selected"]], dtype=float),
            dxs = [0.0]*len(donut_table),
            dys = [0.0]*len(donut_table),
            fwhm = 1.0,
            wavefront_params=[0.0]*sf.n_keep,
            bkgs = [(0.0,)]*len(donut_table)
        )

        t0 = time.time()
        result = least_squares(
            fitter.chi,
            guess,
            jac=fitter.jac,
            x_scale="jac",
            verbose=2,
            xtol=1e-3,
            ftol=1e-3,
            gtol=1e-3,
            args = (donut_table["arr"], donut_table["var"]),
        )
        t1 = time.time()
        optimization_time = t1 - t0

        wavefront_params = fitter.unpack_params(result.x)["wavefront_params"]
        fit = sf.from_v(wavefront_params)
        params = fitter.unpack_params(result.x)
        mods = fitter.model(**params)
        return fit, mods, optimization_time

    def run(
        self,
        pvis: list[DeferredDatasetHandle],
        starcats: list[DeferredDatasetHandle],
        stampss: list[DeferredDatasetHandle],
        camera: Camera,
    ) -> None:
        dataId = pvis[0].dataId
        band = dataId["physical_filter"][0]

        rtp = self.get_rtp(stampss)
        donut_table = self.get_donut_table(stampss, camera)
        star_table = self.get_star_table(pvis, starcats, camera)

        # self.plot_donuts(donut_table).savefig(f"donut_selection_{dataId['visit']}.png")
        # self.plot_stars(star_table).savefig(f"star_selection_{dataId['visit']}.png")

        donut_table = donut_table[donut_table["selected"]]
        star_table = star_table[~star_table["bad"]]

        model = self.get_model(rtp, band, camera)

        use_dof = str_to_array(self.config.use_dof)
        sensitivity, sf = self.get_sensitivity(use_dof)

        donut_table = self.attach_zref(donut_table, model, rtp, camera)

        fit, mods, optimization_time = self.fit(sensitivity, donut_table, sf)
        print(f"Optimization took {optimization_time:.1f} seconds")

        for i in range(len(use_dof)):
            print(f"{DOF_NAMES[use_dof[i]]}: {fit.x.value[i]:.3f}")

        star_fc = FieldCoords.from_builder(
            star_table["thx"], star_table["thy"],
            builder=model.builder,
            wavelength=model.wavelength,
            frame="ccs",
            rtp=rtp,
            camera=camera
        )
        spots = model.spots(
            star_fc,
            state=fit,
            include_chip_heights=True,
            focus="focal",
            nrad=5
        )

        # Group donut indices by their corner position in the 5x5 grid
        corner_positions = {(0, 0), (0, 4), (4, 0), (4, 4)}
        corner_donut_idxs = {k: [] for k in corner_positions}
        for i, drow in enumerate(donut_table):
            detname = camera[drow["detector"]].getName()
            rc = (4 - int(detname[1]), int(detname[2]))
            if rc in corner_donut_idxs:
                corner_donut_idxs[rc].append(i)

        spot_fig = Figure(figsize=(12, 13), constrained_layout=True)
        spot_fig.get_layout_engine().set(rect=[0, 0, 1, 12/13])
        gs = spot_fig.add_gridspec(5, 5)

        # Donut data / model / residual in each corner (3 rows x 4 cols)
        for (r_corner, c_corner), idxs in corner_donut_idxs.items():
            sub_gs = gs[r_corner, c_corner].subgridspec(3, 4, hspace=0.05, wspace=0.05)
            for col, i in enumerate(idxs[:4]):
                arr = donut_table["arr"][i]
                mod = mods[i]
                vmax = np.nanquantile(arr, 0.995)
                for row_idx, (data, vscale) in enumerate(
                    [(arr, 1.0), (mod, 1.0), (arr - mod, 1/3)]
                ):
                    ax = spot_fig.add_subplot(sub_gs[row_idx, col])
                    ax.imshow(
                        data,
                        extent=[-79.5, 79.5, -79.5, 79.5],
                        origin="lower",
                        vmin=-vmax * vscale, vmax=vmax * vscale,
                        cmap="berlin_r",
                    )
                    ax.set_aspect("equal")
                    ax.set_xticks([])
                    ax.set_yticks([])

        # Star PSF spot plots in the 21 non-corner cells
        seen = []
        for i, row in enumerate(star_table):
            detnum = row["detector"]
            detname = camera[detnum].getName()
            raftname = detname[:3]
            if raftname in seen:
                continue
            seen.append(raftname)
            r = 4 - int(detname[1])
            c = int(detname[2])
            if (r, c) in corner_positions:
                continue
            ax = spot_fig.add_subplot(gs[r, c])
            vmax = np.nanquantile(row["arr"], 0.995)
            ax.imshow(
                row["arr"].T[6:-6, 6:-6],  # transpose CCS -> DVCS and trim edges
                origin="lower",
                vmin=-vmax, vmax=vmax, cmap="berlin_r",
                extent=[-100, 100, -100, 100]
            )
            ax.set_xlim(-100, 100)
            ax.set_ylim(-100, 100)
            spot = spots[i]
            ax.scatter(
                spot.dvcs.dx.to_value(u.micron)[~spot.vignetted],
                spot.dvcs.dy.to_value(u.micron)[~spot.vignetted],
                s=1, c="r", alpha=0.5,
            )
            ax.set_xticks([])
            ax.set_yticks([])

        spot_fig.text(
            0.5, 0.975,
            f"Visit {dataId['visit']} - Band {band} - Optimization time: {optimization_time:.1f} sec",
            ha="center", va="top", fontsize=14
        )

        spot_fig.savefig(f"donut_psf_projection_spots_{dataId['visit']}.png")

        return pipeBase.Struct(
            multi_spot_plot = spot_fig,
        )