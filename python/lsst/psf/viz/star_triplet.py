from dataclasses import dataclass
from pathlib import Path

import batoid
import danish
import numpy as np
import yaml
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from networkx import NetworkXError
from numpy.typing import NDArray
from scipy.optimize import least_squares

import lsst.pipe.base.connectionTypes as ct
import lsst.pipe.base as pipeBase
from lsst.afw.cameraGeom import Camera, PIXELS, FIELD_ANGLE
from lsst.daf.butler import DeferredDatasetHandle, DataCoordinate
from lsst.geom import Point2D


__all__ = ["StarTripletConnections", "StarTripletConfig", "StarTriplet"]


@dataclass(frozen=True)
class Triplet:
    intra_stamp: NDArray
    extra_stamp: NDArray
    focus_stamp: NDArray
    det: int
    x: float
    y: float
    bad_focus: bool
    intra_quality: float
    extra_quality: float
    thx: float
    thy: float


class StarTripletConnections(
    pipeBase.PipelineTaskConnections,
    dimensions=("instrument", "group"),
):
    dummy = ct.Input(
        name="raw",
        dimensions=("instrument", "exposure", "detector"),
        storageClass="Exposure",
        multiple=True,
        deferLoad=True,
        deferGraphConstraint=True,
    )
    pvis = ct.Input(
        name="preliminary_visit_image",
        doc="input exposures",
        dimensions=("instrument", "visit", "detector"),
        storageClass="Exposure",
        multiple=True,
        deferLoad=True,
        deferGraphConstraint=True,
    )
    stamps = ct.Input(
        name="donutStampsScienceSensor",
        doc="input donut stamps",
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

    def adjust_all_quanta(self, adjuster: pipeBase.QuantaAdjuster) -> None:
        # The general pattern for group names while marching with triplets is as below
        #
        #           group            focus
        # --------------------------------
        # 2025-05-24T05:28:42.884#1  intra
        # 2025-05-24T05:28:42.884#1  extra
        #   2025-05-24T05:28:42.884  focal
        # 2025-05-24T05:28:42.884#2  intra
        # 2025-05-24T05:28:42.884#2  extra
        #   2025-05-24T05:28:42.884  focal
        # 2025-05-24T05:28:42.884#3  intra
        # 2025-05-24T05:28:42.884#3  extra
        #   2025-05-24T05:28:42.884  focal
        # 2025-05-24T05:28:42.884#4  intra
        # 2025-05-24T05:28:42.884#4  extra
        #   2025-05-24T05:28:42.884  focal
        # 2025-05-24T05:28:42.884#5  intra
        # 2025-05-24T05:28:42.884#5  extra
        #   2025-05-24T05:28:42.884  focal

        # for quantum_id in adjuster.iter_data_ids():
        #     from pprint import pprint
        #     print()
        #     print(quantum_id)
        #     print("inputs")
        #     pprint(adjuster.get_inputs(quantum_id))
        #     print("outputs")
        #     pprint(adjuster.get_outputs(quantum_id))

        # So the intra/extra exposures are already appropriately grouped.  We need to
        # find the appropriate focal exposures and add them to the intra/extra quanta,
        # and then remove the focal quantum.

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
                for detector in set(s["detector"] for s in stamp_ids):
                    pvi_id = DataCoordinate.standardize(
                        stamp_ids[0],
                        visit = focal_visit_id,
                        detector = detector
                    )
                    if pvi_id in pvi_ids:
                        adjuster.add_input(
                            quantum_id,
                            "pvis",
                            DataCoordinate.standardize(pvi_id),
                        )
            else:
                quanta_to_remove.append(quantum_id)
        for quantum_id in quanta_to_remove:
            adjuster.remove_quantum(quantum_id)
        # for quantum_id in adjuster.iter_data_ids():
        #     from pprint import pprint
        #     print()
        #     print(quantum_id)
        #     print("inputs")
        #     pprint(adjuster.get_inputs(quantum_id))
        #     print("outputs")
        #     pprint(adjuster.get_outputs(quantum_id))


class StarTripletConfig(
    pipeBase.PipelineTaskConfig,
    pipelineConnections=StarTripletConnections,
):
    pass


class StarTriplet(pipeBase.PipelineTask):
    """"""

    ConfigClass = StarTripletConfig
    _DefaultName = "starTriplet"

    def runQuantum(self, butlerQC, inputRefs, outputRefs):
        inputs = butlerQC.get(inputRefs)
        del inputs["dummy"]
        outputs = self.run(**inputs)
        # butlerQC.put(outputs, outputRefs)

    def run(
        self,
        pvis: list[DeferredDatasetHandle],
        stamps: list[DeferredDatasetHandle],
        camera: Camera,
    ):
        dataId = pvis[0].dataId
        band = dataId["band"]
        telescope = batoid.Optic.fromYaml(f"LSST_{band}.yaml")
        wavelength = dict(u=410, g=480, r=620, i=750, z=870, y=970)[band]
        intra = telescope.withGloballyShiftedOptic("LSSTCamera", [0.0, 0.0, -1.5e-3])
        extra = telescope.withGloballyShiftedOptic("LSSTCamera", [0.0, 0.0, +1.5e-3])

        # We'll use the first detector we see from each raft.
        inexfocdet = {}
        for pvi in pvis:
            detnum = pvi.dataId["detector"]
            det = camera[detnum]
            raft = det.getName()[:3]
            if raft in inexfocdet:
                continue
            # Find the corresponding intra and extra focal stamp
            intra_stamp = None
            extra_stamp = None
            for stamp in stamps:
                if stamp.dataId["detector"] != pvi.dataId["detector"]:
                    continue
                if stamp.dataId["visit"] == pvi.dataId["visit"] - 1:
                    extra_stamp = stamp
                elif stamp.dataId["visit"] == pvi.dataId["visit"] - 2:
                    intra_stamp = stamp
            if intra_stamp is None or extra_stamp is None:
                continue
            inexfocdet[raft] = (intra_stamp, extra_stamp, pvi, det)

        triplets = {}
        for raft, (intra_handle, extra_handle, pvi_handle, det) in inexfocdet.items():
            intra_stamps = intra_handle.get()
            extra_stamps = extra_handle.get()
            focus_pvi = pvi_handle.get()
            try:
                triplet = self.get_triplet(intra_stamps, extra_stamps, focus_pvi, det)
                triplets[raft] = triplet, det
            except RuntimeError as e:
                self.log.warn(f"Failed to get triplet for detector {intra_stamp.dataId['detector']}: {e}")

        path = Path(danish.datadir) / "RubinObsc.yaml"
        with open(path) as f:
            obsc = yaml.safe_load(f)
        factory = danish.DonutFactory(
            R_outer=4.18,
            R_inner=4.18*0.612,
            focal_length=10.31,
            mask_params=obsc
        )

        results = {}
        for raft, (triplet, det) in triplets.items():
            intra_zref, extra_zref = self.get_star_triplet_zref(
                intra, extra, wavelength, triplet
            )
            params, mods, sx, sy = self.fit_star_triplet(
                telescope, wavelength, factory, intra_zref, extra_zref, triplet
            )
            results[raft] = (triplet, det, params, mods, sx, sy)

        fig = Figure(figsize=(20, 21))
        fig.suptitle(f"Visit {dataId['visit']}  {band}-band", fontsize=20)
        outer_gs = gridspec.GridSpec(
            5, 5, figure=fig, wspace=0.1, hspace=0.1,
            top=0.95, bottom=0.02, left=0.02, right=0.98
        )
        axs = np.empty((15, 15), dtype=object)
        for bi in range(5):
            for bj in range(5):
                inner_gs = gridspec.GridSpecFromSubplotSpec(
                    3, 3, subplot_spec=outer_gs[bi, bj], wspace=0, hspace=0
                )
                for ri in range(3):
                    for rj in range(3):
                        ax = fig.add_subplot(inner_gs[ri, rj])
                        ax.set_axis_off()
                        ax.set_aspect("equal")
                        axs[3*bi + ri, 3*bj + rj] = ax

        for raft, (triplet, det, params, mods, sx, sy) in results.items():
            col = int(raft[2])
            row = 4 - int(raft[1])
            ii = 3*row
            jj = 3*col

            # Intra
            vmax = np.quantile(mods[0], 0.99)
            norm = TwoSlopeNorm(vmin=-vmax/10, vcenter=0, vmax=vmax)
            axs[ii, jj].imshow(triplet.intra_stamp.T, origin="lower", cmap="bwr", norm=norm)
            axs[ii, jj+1].imshow(mods[0].T, origin="lower", cmap="bwr", norm=norm)
            axs[ii, jj+2].imshow(triplet.intra_stamp.T - mods[0].T, origin="lower", cmap="bwr", vmin=-vmax/3, vmax=vmax/3)

            # Extra
            vmax = np.quantile(mods[1], 0.99)
            norm = TwoSlopeNorm(vmin=-vmax/10, vcenter=0, vmax=vmax)
            axs[ii+1, jj].imshow(triplet.extra_stamp.T, origin="lower", cmap="bwr", norm=norm)
            axs[ii+1, jj+1].imshow(mods[1].T, origin="lower", cmap="bwr", norm=norm)
            axs[ii+1, jj+2].imshow(triplet.extra_stamp.T - mods[1].T, origin="lower", cmap="bwr", vmin=-vmax/3, vmax=vmax/3)

            # Focus
            vmax = np.quantile(triplet.focus_stamp, 0.99)
            norm = TwoSlopeNorm(vmin=-vmax/10, vcenter=0, vmax=vmax)
            axs[ii+2, jj].imshow(triplet.focus_stamp.T, origin="lower", cmap="Grays", norm=norm, extent=[-10, 10, -10, 10])
            axs[ii+2, jj+1].scatter(sy, sx, color="r", s=1, alpha=0.1)
            axs[ii+2, jj+2].imshow(triplet.focus_stamp.T, origin="lower", cmap="Grays", norm=norm, extent=[-10, 10, -10, 10])
            axs[ii+2, jj+2].scatter(sy, sx, color="r", s=1, alpha=0.1)
            for ax in axs[ii+2, jj:jj+3]:
                ax.set_xlim(-10, 10)
                ax.set_ylim(-10, 10)

        fig.savefig(f"star_triplet_{dataId['visit']}.png", dpi=150)

    def get_star(self, pvi, x, y, n=10):
        n0 = int(n * 1.5)
        stamp0 = pvi.image.array.T[
            int(y)-n0:int(y)+n0,
            int(x)-n0:int(x)+n0,
        ]
        # Centroid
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

    def get_donut_quality(self, stamp):
        xx = np.arange(-stamp.shape[0]//2, stamp.shape[0]//2)
        xx, yy = np.meshgrid(xx, xx)
        rr = np.hypot(xx, yy)
        tot = np.sum(stamp)
        inner = np.sum(stamp * (rr < 25))
        outer = np.sum(stamp * ((rr > 81) & (rr < 85)))
        return 1 - (inner + outer)/tot

    def get_triplet(self, intra_stamps, extra_stamps, focus_pvi, detector):
        if len(intra_stamps) == 0 or len(extra_stamps) == 0:
            raise RuntimeError("No donut stamps found for this detector")
        stars = []
        for in_stamp, (in_y, in_x) in zip(intra_stamps, intra_stamps.getCentroidPositions()): # DVCS -> CCS
            for ex_stamp, (ex_y, ex_x) in zip(extra_stamps, extra_stamps.getCentroidPositions()):
                dist = np.hypot(in_x - ex_x, in_y - ex_y)
                if dist < 50:
                    x = np.mean([in_x, ex_x])
                    y = np.mean([in_y, ex_y])
                    thy, thx = detector.transform(Point2D(y, x), PIXELS, FIELD_ANGLE) # Careful, we're doing CCS -> DVCS -> field -> CCS
                    focus_stamp, bad_focus = self.get_star(focus_pvi, x, y)
                    intra_stamp = in_stamp.stamp_im.image.array[1:, 1:].T # transpose DVCS => CCS
                    extra_stamp = ex_stamp.stamp_im.image.array[1:, 1:].T
                    intra_quality = self.get_donut_quality(intra_stamp)
                    extra_quality = self.get_donut_quality(extra_stamp)

                    stars.append(
                        Triplet(
                            intra_stamp,  # CCS
                            extra_stamp,
                            focus_stamp,  # CCS
                            detector.getId(),
                            x, # CCS
                            y,
                            bad_focus,
                            intra_quality,
                            extra_quality,
                            thx, # CCS
                            thy,
                        )
                    )
        # Throw out bad focus stars
        stars = [s for s in stars if not s.bad_focus]
        # Sort by mean quality
        stars.sort(key=lambda s: (s.intra_quality + s.extra_quality)/2, reverse=True)
        if len(stars) == 0:
            raise RuntimeError("No good stars found for this detector")
        return stars[0]

    def get_star_triplet_zref(self, intra, extra, wavelength, star_triplet):
        # Estimate field angle
        intra_zref = batoid.zernikeTA(
            intra,
            star_triplet.thx, star_triplet.thy,
            wavelength * 1e-9,
            eps=0.612,
            focal_length=10.31,
            jmax=66,
        ) * wavelength * 1e-9

        extra_zref = batoid.zernikeTA(
            extra,
            star_triplet.thx, star_triplet.thy,
            wavelength * 1e-9,
            eps=0.612,
            focal_length=10.31,
            jmax=66,
        ) * wavelength * 1e-9

        return intra_zref, extra_zref

    def fit_star_triplet(
        self, telescope, wavelength, factory,
        intra_zref, extra_zref,
        triplet
    ):
        dz_terms = [(1, j) for j in range(4, 29)]
        model = danish.DZMultiDonutModel(
            factory,
            dz_terms = dz_terms,
            bkg_order = 0,
            z_refs = [intra_zref, extra_zref],
            field_radius = np.deg2rad(1.75),
            thxs=[triplet.thx, triplet.thx],
            thys=[triplet.thy, triplet.thy],
            npix=199
        )
        f1 = np.sum(triplet.intra_stamp)
        f2 = np.sum(triplet.extra_stamp)
        guess = model.pack_params(
            fluxes=[f1, f2],
            dxs=[0.0, 0.0],
            dys=[0.0, 0.0],
            fwhm=1.0,
            wavefront_params=[0.0]*len(dz_terms),
            bkgs=[(0.0,)]*2
        )
        lower_bounds = model.pack_params(
            fluxes=[0.01*f1, 0.01*f2],
            dxs=[-2.0, -2.0],
            dys=[-2.0, -2.0],
            fwhm=0.5,
            wavefront_params=[-10e-6]*len(dz_terms),
            bkgs=[(-100.0,)]*2
        )
        upper_bounds = model.pack_params(
            fluxes=[100*f1, 100*f2],
            dxs=[2.0, 2.0],
            dys=[2.0, 2.0],
            fwhm=10.0,
            wavefront_params=[10e-6]*len(dz_terms),
            bkgs=[(100.0,)]*2
        )
        result = least_squares(
            model.chi,
            guess,
            jac=model.jac,
            x_scale='jac',
            ftol=1e-3,
            gtol=1e-3,
            xtol=1e-3,
            args=([triplet.intra_stamp, triplet.extra_stamp], [1000.0, 1000.0]),
            bounds=(lower_bounds, upper_bounds)
        )
        params = model.unpack_params(result.x)
        mods = model.model(**params)

        zk = np.zeros(29, dtype=float)
        zk[4:] = params["wavefront_params"]
        zk_telescope = telescope.withInsertedOptic(
            before = "M1",
            item=batoid.OPDScreen(
                name='Screen',
                surface=batoid.Plane(),
                screen=batoid.Zernike(-zk, R_outer=4.18, R_inner=4.18*0.612),
                coordSys=telescope.stopSurface.coordSys,
            )
        )
        sx, sy = batoid.spot(
            zk_telescope,
            triplet.thx, triplet.thy,
            wavelength * 1e-9,
            nx=64,
            reference="mean"
        )
        sx *= 1e6/10
        sy *= 1e6/10

        return params, mods, sx, sy