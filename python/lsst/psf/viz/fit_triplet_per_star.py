"""PipelineTask for joint per-star Zernike fitting of intra+extra+focus triplets."""

import batoid
import danish
import numpy as np
from astropy.table import Table, vstack
from scipy.optimize import least_squares

import lsst.pipe.base as pipeBase
import lsst.pipe.base.connectionTypes as ct
import lsst.pex.config as pexConfig
from lsst.afw.cameraGeom import Camera
from lsst.daf.butler import DeferredDatasetHandle

from .fitting_utils import (
    Triplet,
    adjust_triplet_quanta,
    get_batoid_zref,
    get_triplets,
    make_donut_factory,
)


__all__ = [
    "FitTripletPerStarConnections",
    "FitTripletPerStarConfig",
    "FitTripletPerStar",
]


class FitTripletPerStarConnections(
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
    camera = ct.PrerequisiteInput(
        name="camera",
        doc="camera geometry",
        dimensions=("instrument",),
        storageClass="Camera",
        isCalibration=True,
    )
    triplet_per_star_fit = ct.Output(
        name="triplet_per_star_fit",
        doc="per-star Zernike estimates from joint intra+extra+focus fitting",
        dimensions=("instrument", "group"),
        storageClass="ArrowAstropy",
    )

    def adjust_all_quanta(self, adjuster: pipeBase.QuantaAdjuster) -> None:
        adjust_triplet_quanta(adjuster)


class FitTripletPerStarConfig(
    pipeBase.PipelineTaskConfig,
    pipelineConnections=FitTripletPerStarConnections,
):
    npix_donut = pexConfig.Field[int](
        doc="donut stamp size passed to DZMultiDonutModel",
        default=199,
    )
    npix_spot = pexConfig.Field[int](
        doc="half-size of focus stamp; final stamp is (2*npix_spot x 2*npix_spot)",
        default=10,
    )
    jmax_zernike = pexConfig.Field[int](
        doc="maximum Zernike j-index to fit (4 through jmax_zernike inclusive)",
        default=28,
    )
    max_stars_per_raft = pexConfig.Field[int](
        doc="maximum number of triplet stars to fit per raft",
        default=3,
    )
    spot_weight = pexConfig.Field[float](
        doc="relative chi-squared weight for the focus spot sub-model",
        default=1.0,
    )


class FitTripletPerStar(pipeBase.PipelineTask):
    """Jointly fit intra+extra+focus triplets one star at a time.

    For each matched intra/extra donut pair and corresponding focus PSF stamp,
    runs a DZJointModel fit using dz_terms=[(1,j) for j in 4..jmax], which at a
    single field position reduces to individual pupil Zernike amplitudes.
    Outputs a per-star table of fitted Zernike coefficients.
    """

    ConfigClass = FitTripletPerStarConfig
    _DefaultName = "fitTripletPerStar"

    def runQuantum(self, butlerQC, inputRefs, outputRefs):
        inputs = butlerQC.get(inputRefs)
        del inputs["dummy"]
        outputs = self.run(**inputs)
        butlerQC.put(outputs, outputRefs)

    def run(
        self,
        pvis: list[DeferredDatasetHandle],
        stamps: list[DeferredDatasetHandle],
        camera: Camera,
    ) -> pipeBase.Struct:
        dataId = pvis[0].dataId
        band = dataId["band"]
        wavelength_nm = dict(u=410, g=480, r=620, i=750, z=870, y=970)[band]

        telescope = batoid.Optic.fromYaml(f"LSST_{band}.yaml")
        intra_tel = telescope.withGloballyShiftedOptic("LSSTCamera", [0.0, 0.0, -1.5e-3])
        extra_tel = telescope.withGloballyShiftedOptic("LSSTCamera", [0.0, 0.0, +1.5e-3])

        focal_visit = max(p.dataId["visit"] for p in pvis)
        intra_visit = focal_visit - 2
        extra_visit = focal_visit - 1

        intra_handles = {s.dataId["detector"]: s for s in stamps if s.dataId["visit"] == intra_visit}
        extra_handles = {s.dataId["detector"]: s for s in stamps if s.dataId["visit"] == extra_visit}
        focal_handles = {p.dataId["detector"]: p for p in pvis}

        factory = make_donut_factory()
        dz_terms = [(1, j) for j in range(4, self.config.jmax_zernike + 1)]

        rows = []
        seen_rafts = set()
        for det_id in sorted(focal_handles.keys()):
            if det_id not in intra_handles or det_id not in extra_handles:
                continue
            det = camera[det_id]
            raft = det.getName()[:3]

            intra_stamps_loaded = intra_handles[det_id].get()
            extra_stamps_loaded = extra_handles[det_id].get()
            focal_pvi = focal_handles[det_id].get()

            triplets = get_triplets(
                intra_stamps_loaded, extra_stamps_loaded, focal_pvi, det,
                max_stars=self.config.max_stars_per_raft,
                n_focus=self.config.npix_spot,
            )
            if not triplets:
                continue

            raft_stars = 0
            for triplet in triplets:
                if raft_stars >= self.config.max_stars_per_raft:
                    break
                row = self._fit_triplet(
                    telescope, intra_tel, extra_tel, wavelength_nm,
                    factory, dz_terms, triplet, raft,
                )
                if row is not None:
                    rows.append(row)
                    raft_stars += 1

        if rows:
            out_table = vstack(rows, metadata_conflicts="silent")
        else:
            col_names = (
                ["raft", "detector", "thx_rad", "thy_rad"]
                + [f"zk_{j}" for j in range(4, self.config.jmax_zernike + 1)]
                + ["intra_quality", "extra_quality", "fit_cost", "converged", "n_iter"]
            )
            out_table = Table(names=col_names)

        return pipeBase.Struct(triplet_per_star_fit=out_table)

    def _fit_triplet(
        self, telescope, intra_tel, extra_tel, wavelength_nm,
        factory, dz_terms, triplet: Triplet, raft: str,
    ):
        intra_zref = get_batoid_zref(intra_tel, triplet.thx, triplet.thy, wavelength_nm)
        extra_zref = get_batoid_zref(extra_tel, triplet.thx, triplet.thy, wavelength_nm)
        focus_zref = get_batoid_zref(telescope, triplet.thx, triplet.thy, wavelength_nm)

        npix_donut = self.config.npix_donut
        npix_spot = 2 * self.config.npix_spot

        donut_model = danish.DZMultiDonutModel(
            factory,
            dz_terms=dz_terms,
            bkg_order=0,
            z_refs=[intra_zref, extra_zref],
            field_radius=np.deg2rad(1.75),
            thxs=[triplet.thx, triplet.thx],
            thys=[triplet.thy, triplet.thy],
            npix=npix_donut,
        )
        spot_model = danish.DZMultiSpotModel(
            factory,
            dz_terms=dz_terms,
            z_refs=[focus_zref],
            field_radius=np.deg2rad(1.75),
            thxs=[triplet.thx],
            thys=[triplet.thy],
            npix=npix_spot,
            spot_nrad=5,
        )
        joint_model = danish.DZJointModel(donut_model, spot_model, spot_weight=self.config.spot_weight)

        f_intra = float(np.sum(triplet.intra_stamp))
        f_extra = float(np.sum(triplet.extra_stamp))
        f_focus = float(np.sum(triplet.focus_stamp))
        nwf = len(dz_terms)

        guess = joint_model.pack_params(
            d_fluxes=[f_intra, f_extra],
            d_dxs=[0.0, 0.0],
            d_dys=[0.0, 0.0],
            s_fluxes=[f_focus],
            s_dxs=[0.0],
            s_dys=[0.0],
            fwhm=1.0,
            wavefront_params=[0.0] * nwf,
            d_bkgs=[(0.0,)] * 2,
            s_bkgs=[(0.0,)],
        )
        lower = joint_model.pack_params(
            d_fluxes=[0.01 * f_intra, 0.01 * f_extra],
            d_dxs=[-2.0, -2.0],
            d_dys=[-2.0, -2.0],
            s_fluxes=[0.01 * f_focus],
            s_dxs=[-2.0],
            s_dys=[-2.0],
            fwhm=0.3,
            wavefront_params=[-500e-9] * nwf,
            d_bkgs=[(-1000.0,)] * 2,
            s_bkgs=[(-1000.0,)],
        )
        upper = joint_model.pack_params(
            d_fluxes=[100 * f_intra, 100 * f_extra],
            d_dxs=[2.0, 2.0],
            d_dys=[2.0, 2.0],
            s_fluxes=[100 * f_focus],
            s_dxs=[2.0],
            s_dys=[2.0],
            fwhm=5.0,
            wavefront_params=[500e-9] * nwf,
            d_bkgs=[(1000.0,)] * 2,
            s_bkgs=[(1000.0,)],
        )

        # Variance estimates: background-level estimate from stamp edges
        var_d = float(np.var(triplet.intra_stamp[:4, :]))
        var_s = float(np.var(triplet.focus_stamp[:2, :]))
        var_d = max(var_d, 100.0)
        var_s = max(var_s, 10.0)

        try:
            result = least_squares(
                joint_model.chi,
                guess,
                jac=joint_model.jac,
                x_scale="jac",
                ftol=1e-3,
                gtol=1e-3,
                xtol=1e-3,
                bounds=(lower, upper),
                args=(
                    [triplet.intra_stamp, triplet.extra_stamp],
                    [var_d, var_d],
                    [triplet.focus_stamp],
                    [var_s],
                ),
            )
        except Exception as e:
            self.log.warning(
                f"Fit failed for raft {raft}, det {triplet.detector}: {e}"
            )
            return None

        params = joint_model.unpack_params(result.x)
        zk = np.array(params["wavefront_params"])

        row_data = {
            "raft": [raft],
            "detector": [triplet.detector],
            "thx_rad": [triplet.thx],
            "thy_rad": [triplet.thy],
        }
        for i, j in enumerate(range(4, self.config.jmax_zernike + 1)):
            row_data[f"zk_{j}"] = [zk[i] if i < len(zk) else 0.0]
        row_data["intra_quality"] = [triplet.intra_quality]
        row_data["extra_quality"] = [triplet.extra_quality]
        row_data["fit_cost"] = [float(result.cost)]
        row_data["converged"] = [bool(result.success)]
        row_data["n_iter"] = [int(result.nfev)]

        return Table(row_data)
