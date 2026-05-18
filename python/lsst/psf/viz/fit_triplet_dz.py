"""PipelineTask for multi-star Double-Zernike or vmode fitting over a triplet sequence."""

import time

import astropy.units as u
import batoid
import danish
import numpy as np
from astropy.table import Table
from scipy.optimize import least_squares

import lsst.pipe.base as pipeBase
import lsst.pipe.base.connectionTypes as ct
import lsst.pex.config as pexConfig
from lsst.afw.cameraGeom import Camera
from lsst.daf.butler import DeferredDatasetHandle

from .fitting_utils import (
    adjust_triplet_quanta,
    attach_zref,
    get_donut_table,
    get_model,
    get_rtp,
    get_sensitivity,
    get_star_table,
    str_to_array,
)


__all__ = [
    "FitTripletDZConnections",
    "FitTripletDZConfig",
    "FitTripletDZ",
]


class FitTripletDZConnections(
    pipeBase.PipelineTaskConnections,
    dimensions=("instrument", "group"),
):
    dummy = ct.Input(
        name="raw",
        doc="dummy input to anchor the group dimension",
        dimensions=("instrument", "exposure", "detector"),
        storageClass="Exposure",
        multiple=True,
        deferLoad=True,
        deferGraphConstraint=True,
    )
    pvis = ct.Input(
        name="preliminary_visit_image",
        doc="focal visit science images",
        dimensions=("instrument", "visit", "detector"),
        storageClass="Exposure",
        multiple=True,
        deferLoad=True,
        deferGraphConstraint=True,
    )
    stamps = ct.Input(
        name="donutStampsScienceSensor",
        doc="intra/extra-focal donut stamps from science sensors",
        dimensions=("instrument", "visit", "detector"),
        storageClass="StampsBase",
        multiple=True,
        deferLoad=True,
        deferGraphConstraint=True,
    )
    starcats = ct.Input(
        name="single_visit_psf_star",
        doc="PSF star catalogs for the focal visit",
        dimensions=("instrument", "visit", "detector"),
        storageClass="ArrowAstropy",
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
    triplet_dz_fit = ct.Output(
        name="triplet_dz_fit",
        doc="wavefront parameters from multi-star Double Zernike or vmode triplet fit",
        dimensions=("instrument", "group"),
        storageClass="ArrowAstropy",
    )

    def adjust_all_quanta(self, adjuster: pipeBase.QuantaAdjuster) -> None:
        adjust_triplet_quanta(adjuster, copy_from_focal=("starcats",))


class FitTripletDZConfig(
    pipeBase.PipelineTaskConfig,
    pipelineConnections=FitTripletDZConnections,
):
    parameterization = pexConfig.ChoiceField[str](
        doc="wavefront parameterization: 'dz' for direct Double Zernike, "
            "'vmode' for sensitivity-matrix modes",
        default="dz",
        allowed={"dz": "direct Double Zernike", "vmode": "MTAOS sensitivity-matrix modes"},
    )
    dz_kmax = pexConfig.Field[int](
        doc="maximum pupil Zernike order for DZ terms (dz mode only)",
        default=3,
    )
    dz_jmax = pexConfig.Field[int](
        doc="maximum field Zernike order for DZ terms, j>=4 (dz mode only)",
        default=11,
    )
    use_dof = pexConfig.Field[str](
        doc="DOF string for vmode sensitivity matrix (vmode only)",
        default="0-9,10-18,30-38",
    )
    n_keep = pexConfig.Field[int](
        doc="number of vmodes to retain from the StateFactory (vmode only)",
        default=14,
    )
    max_donuts_per_det = pexConfig.Field[int](
        doc="maximum donuts per detector per intra/extra visit",
        default=3,
    )
    max_stars_per_det = pexConfig.Field[int](
        doc="maximum focus stars per detector",
        default=5,
    )
    npix_donut = pexConfig.Field[int](
        doc="donut image size for the DZMultiDonutModel",
        default=159,
    )
    npix_spot = pexConfig.Field[int](
        doc="focus spot image half-size; final stamp is (2*npix_spot x 2*npix_spot)",
        default=16,
    )
    spot_weight = pexConfig.Field[float](
        doc="relative chi-squared weight for the focus spot sub-model",
        default=1.0,
    )
    ref_jmax = pexConfig.Field[int](
        doc="maximum j index for reference Zernike computation",
        default=66,
    )


class FitTripletDZ(pipeBase.PipelineTask):
    """Multi-star Double Zernike or vmode wavefront fit over a triplet exposure sequence.

    Intra donuts and extra donuts are extracted from donutStampsScienceSensor for their
    respective visits.  Focus PSF stars are extracted from the focal visit.  Stars need
    not be the same across exposures: each star contributes independently to the shared
    wavefront likelihood.

    With parameterization='dz', fits a DZJointModel (direct Double Zernike coefficients).
    With parameterization='vmode', fits a DZBasisJointModel using the MTAOS sensitivity
    matrix projected onto n_keep orthogonal modes.
    """

    ConfigClass = FitTripletDZConfig
    _DefaultName = "fitTripletDZ"

    def runQuantum(self, butlerQC, inputRefs, outputRefs):
        inputs = butlerQC.get(inputRefs)
        del inputs["dummy"]
        outputs = self.run(**inputs)
        butlerQC.put(outputs, outputRefs)

    def run(
        self,
        pvis: list[DeferredDatasetHandle],
        stamps: list[DeferredDatasetHandle],
        starcats: list[DeferredDatasetHandle],
        camera: Camera,
    ) -> pipeBase.Struct:
        dataId = pvis[0].dataId
        band = dataId["physical_filter"][0]

        focal_visit = max(p.dataId["visit"] for p in pvis)
        intra_visit = focal_visit - 2
        extra_visit = focal_visit - 1

        intra_stamp_handles = [s for s in stamps if s.dataId["visit"] == intra_visit]
        extra_stamp_handles = [s for s in stamps if s.dataId["visit"] == extra_visit]
        focal_pvi_handles = [p for p in pvis if p.dataId["visit"] == focal_visit]
        focal_starcat_handles = [c for c in starcats if c.dataId["visit"] == focal_visit]

        rtp = get_rtp(stamps[0])
        model = get_model(rtp, band, camera)

        # Extract donut tables for intra and extra
        intra_table = get_donut_table(
            intra_stamp_handles, camera, max_donut_per_ccd=self.config.max_donuts_per_det
        )
        extra_table = get_donut_table(
            extra_stamp_handles, camera, max_donut_per_ccd=self.config.max_donuts_per_det
        )

        # Attach reference Zernikes per focus type
        if len(intra_table) > 0:
            intra_table = attach_zref(
                intra_table, model, rtp, camera,
                ref_jmax=self.config.ref_jmax, focus="intra",
            )
        if len(extra_table) > 0:
            extra_table = attach_zref(
                extra_table, model, rtp, camera,
                ref_jmax=self.config.ref_jmax, focus="extra",
            )

        # Extract focus star table
        star_table = get_star_table(
            focal_pvi_handles, focal_starcat_handles, camera,
            max_stars_per_det=self.config.max_stars_per_det,
            n=self.config.npix_spot,
        )
        if len(star_table) > 0:
            star_table = star_table[~star_table["bad"]]
        if len(star_table) > 0:
            star_table = attach_zref(
                star_table, model, rtp, camera,
                ref_jmax=self.config.ref_jmax, focus="focal",
            )

        # Filter donuts by selection criterion
        intra_sel = intra_table[intra_table["selected"]] if len(intra_table) > 0 else intra_table
        extra_sel = extra_table[extra_table["selected"]] if len(extra_table) > 0 else extra_table

        # Combine intra and extra donut tables
        from astropy.table import vstack as atbl_vstack
        if len(intra_sel) > 0 and len(extra_sel) > 0:
            donut_table = atbl_vstack([intra_sel, extra_sel], metadata_conflicts="silent")
        elif len(intra_sel) > 0:
            donut_table = intra_sel
        elif len(extra_sel) > 0:
            donut_table = extra_sel
        else:
            self.log.warning("No usable donuts found for this triplet group.")
            return pipeBase.Struct(triplet_dz_fit=self._empty_result(dataId))

        n_donuts = len(donut_table)
        n_spots = len(star_table)

        fit_result = self._fit(donut_table, star_table, n_donuts, n_spots)
        out_table = self._make_output_table(dataId, fit_result, n_donuts, n_spots)
        return pipeBase.Struct(triplet_dz_fit=out_table)

    def _fit(self, donut_table, star_table, n_donuts, n_spots):
        from danish.joint_model import DZJointModel, DZBasisJointModel

        cfg = self.config
        z_refs_d = donut_table["z_ref"].to_value(u.meter)
        thxs_d = donut_table["thx"].to_value(u.rad)
        thys_d = donut_table["thy"].to_value(u.rad)
        donut_imgs = np.array(donut_table["arr"])
        donut_vars = np.array(donut_table["var"])

        has_spots = n_spots > 0 and len(star_table) > 0
        if has_spots:
            z_refs_s = star_table["z_ref"].to_value(u.meter)
            thxs_s = star_table["thx"].to_value(u.rad)
            thys_s = star_table["thy"].to_value(u.rad)
            spot_imgs = np.array(star_table["arr"])
            spot_vars = np.full(n_spots, 100.0)
        else:
            z_refs_s = thxs_s = thys_s = spot_imgs = spot_vars = None

        from .fitting_utils import make_donut_factory
        factory = make_donut_factory()

        if cfg.parameterization == "dz":
            dz_terms = [
                (k, j)
                for k in range(1, cfg.dz_kmax + 1)
                for j in range(4, cfg.dz_jmax + 1)
            ]
            donut_model = danish.DZMultiDonutModel(
                factory,
                dz_terms=dz_terms,
                bkg_order=0,
                z_refs=z_refs_d,
                field_radius=np.deg2rad(1.75),
                thxs=thxs_d,
                thys=thys_d,
                npix=cfg.npix_donut,
            )
            if has_spots:
                spot_model = danish.DZMultiSpotModel(
                    factory,
                    dz_terms=dz_terms,
                    z_refs=z_refs_s,
                    field_radius=np.deg2rad(1.75),
                    thxs=thxs_s,
                    thys=thys_s,
                    npix=2 * cfg.npix_spot,
                    spot_nrad=5,
                )
                joint = DZJointModel(donut_model, spot_model, spot_weight=cfg.spot_weight)
            else:
                joint = None
            wavefront_meta = {"dz_terms": dz_terms, "n_params": len(dz_terms)}

        else:  # vmode
            use_dof = str_to_array(cfg.use_dof)
            danish_sens, sf = get_sensitivity(use_dof, cfg.n_keep)
            sens_transposed = danish_sens.transpose(2, 0, 1)
            donut_model = danish.DZBasisMultiDonutModel(
                factory,
                sensitivity=sens_transposed,
                bkg_order=0,
                z_refs=z_refs_d,
                field_radius=np.deg2rad(1.75),
                thxs=thxs_d,
                thys=thys_d,
                npix=cfg.npix_donut,
            )
            if has_spots:
                spot_model = danish.DZBasisMultiSpotModel(
                    factory,
                    sensitivity=sens_transposed,
                    z_refs=z_refs_s,
                    field_radius=np.deg2rad(1.75),
                    thxs=thxs_s,
                    thys=thys_s,
                    npix=2 * cfg.npix_spot,
                    spot_nrad=5,
                )
                joint = DZBasisJointModel(donut_model, spot_model, spot_weight=cfg.spot_weight)
            else:
                joint = None
                sf = sf  # keep reference for sf.from_v
            wavefront_meta = {"use_dof": list(use_dof), "n_params": cfg.n_keep}

        nwf = wavefront_meta["n_params"]
        fluxes_d = [float(np.sum(arr)) for arr in donut_table["arr"]]

        t0 = time.time()
        if joint is not None:
            fluxes_s = [float(np.sum(arr)) for arr in star_table["arr"]]
            guess = joint.pack_params(
                d_fluxes=fluxes_d,
                d_dxs=[0.0] * n_donuts,
                d_dys=[0.0] * n_donuts,
                s_fluxes=fluxes_s,
                s_dxs=[0.0] * n_spots,
                s_dys=[0.0] * n_spots,
                fwhm=1.0,
                wavefront_params=[0.0] * nwf,
                d_bkgs=[(0.0,)] * n_donuts,
                s_bkgs=[(0.0,)] * n_spots,
            )
            result = least_squares(
                joint.chi,
                guess,
                jac=joint.jac,
                x_scale="jac",
                ftol=1e-3, gtol=1e-3, xtol=1e-3,
                args=(donut_imgs, donut_vars, spot_imgs, spot_vars),
            )
            wavefront_params = joint.unpack_params(result.x)["wavefront_params"]
        else:
            guess = donut_model.pack_params(
                fluxes=fluxes_d,
                dxs=[0.0] * n_donuts,
                dys=[0.0] * n_donuts,
                fwhm=1.0,
                wavefront_params=[0.0] * nwf,
                bkgs=[(0.0,)] * n_donuts,
            )
            result = least_squares(
                donut_model.chi,
                guess,
                jac=donut_model.jac,
                x_scale="jac",
                ftol=1e-3, gtol=1e-3, xtol=1e-3,
                args=(donut_imgs, donut_vars),
            )
            wavefront_params = donut_model.unpack_params(result.x)["wavefront_params"]

        elapsed = time.time() - t0
        self.log.info(f"Fit completed in {elapsed:.1f}s, cost={result.cost:.4g}")

        return {
            "wavefront_params": np.array(wavefront_params),
            "wavefront_meta": wavefront_meta,
            "fit_cost": float(result.cost),
            "converged": bool(result.success),
            "optimization_time_s": elapsed,
        }

    def _make_output_table(self, dataId, fit, n_donuts, n_spots):
        wp = fit["wavefront_params"]
        meta = fit["wavefront_meta"]
        row = {
            "visit_focal": [int(max(dataId["visit"], 0))],
            "n_donuts": [n_donuts],
            "n_spots": [n_spots],
            "parameterization": [self.config.parameterization],
            "wavefront_params": [wp],
            "fit_cost": [fit["fit_cost"]],
            "converged": [fit["converged"]],
            "optimization_time_s": [fit["optimization_time_s"]],
        }
        if self.config.parameterization == "dz":
            dz_k = np.array([t[0] for t in meta["dz_terms"]])
            dz_j = np.array([t[1] for t in meta["dz_terms"]])
            row["dz_k"] = [dz_k]
            row["dz_j"] = [dz_j]
        else:
            row["vmode_dof"] = [np.array(meta["use_dof"])]
        return Table(row)

    def _empty_result(self, dataId):
        return Table({
            "visit_focal": [int(dataId.get("visit", 0))],
            "n_donuts": [0],
            "n_spots": [0],
            "parameterization": [self.config.parameterization],
            "wavefront_params": [np.array([])],
            "fit_cost": [np.nan],
            "converged": [False],
            "optimization_time_s": [0.0],
        })
