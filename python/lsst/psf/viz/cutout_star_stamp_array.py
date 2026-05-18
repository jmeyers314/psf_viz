import numpy as np
from tqdm import tqdm

import lsst.pipe.base.connectionTypes as ct
import lsst.pipe.base as pipeBase
import lsst.pex.config as pexConfig
from lsst.daf.butler import DeferredDatasetHandle
from astropy.table import Table, vstack
from lsst.geom import Box2I, Point2I, Extent2I


__all__ = ["CutoutStarStampArrayConnections", "CutoutStarStampArrayConfig", "CutoutStarStampArray"]


class CutoutStarStampArrayConnections(
    pipeBase.PipelineTaskConnections,
    dimensions=("instrument", "visit"),
):
    exposures = ct.Input(
        name="preliminary_visit_image",
        doc="input exposures",
        dimensions=("instrument", "visit", "detector"),
        storageClass="Exposure",
        multiple=True,
        deferLoad=True,
    )
    tables = ct.Input(
        name="single_visit_psf_star",
        doc="input PSF star tables",
        dimensions=("instrument", "visit", "detector"),
        storageClass="ArrowAstropy",
        multiple=True,
        deferLoad=True,
    )
    cutout_star_stamp_array = ct.Output(
        name="cutout_star_stamp_array",
        doc="cutout stamps of PSF stars",
        dimensions=("instrument", "visit"),
        storageClass="ArrowAstropy",
    )
    cutout_star_stamp_table = ct.Output(
        name="cutout_star_stamp_table",
        doc="table of metadata for cutout stamps of PSF stars",
        dimensions=("instrument", "visit"),
        storageClass="ArrowAstropy",
    )


class CutoutStarStampArrayConfig(
    pipeBase.PipelineTaskConfig,
    pipelineConnections=CutoutStarStampArrayConnections,
):
    stamp_size = pexConfig.Field[int](
        doc="size of cutout stamps in pixels (stamp_size x stamp_size)",
        default=32,
    )
    max_stamps = pexConfig.Field[int](
        doc="Maximum number of cutouts to produce per detector",
        default=10,
    )


class CutoutStarStampArray(pipeBase.PipelineTask):
    """Make cutout stamps centered on the PSF stars in the input exposures."""

    ConfigClass = CutoutStarStampArrayConfig
    _DefaultName = "CutoutStarStampArray"

    def runQuantum(
        self,
        butlerQC: pipeBase.QuantumContext,
        inputRefs: pipeBase.InputQuantizedConnection,
        outputRefs: pipeBase.OutputQuantizedConnection,
    ) -> None:
        inputs = butlerQC.get(inputRefs)
        outputs = self.run(**inputs)
        butlerQC.put(outputs, outputRefs)

    def run(
        self,
        exposures: list[DeferredDatasetHandle],
        tables: list[DeferredDatasetHandle],
    ) -> pipeBase.Struct:
        # Make congruent.  Not sure if this is required, but doesn't hurt.
        data = {}
        for exp in exposures:
            for table in tables:
                if exp.dataId == table.dataId:
                    data[exp.dataId["detector"]] = (exp, table)
                    break
            else:
                raise ValueError(f"No matching table found for exposure with dataId {exp.dataId}")

        # Preallocate stamps array
        shape = (self.config.max_stamps * len(data), self.config.stamp_size, self.config.stamp_size)
        stamp_array = np.empty(shape, dtype=np.float32)
        selected_tables = []
        stamp_idx = 0
        for detector, (exp, table) in tqdm(data.items(), desc="Processing detectors"):
            table = table.get()
            select = (
                table["calib_psf_candidate"]
                & ~table["slot_GaussianFlux_flag"]
                & ~table["slot_Centroid_flag"]
                & np.isfinite(table["slot_Centroid_x"])
                & np.isfinite(table["slot_Centroid_y"])
                & np.isfinite(table["slot_GaussianFlux_instFlux"])
                & np.isfinite(table["slot_GaussianFlux_instFluxErr"])
            )
            table = table[select]
            table["snr"] = table["slot_GaussianFlux_instFlux"] / table["slot_GaussianFlux_instFluxErr"]
            table.sort("snr", reverse=True)
            table["detector"] = detector
            selected = table[:self.config.max_stamps]
            if len(selected) == 0:
                continue

            selected_tables.append(selected.copy())

            xvals = np.asarray(selected["slot_Centroid_x"], dtype=int)
            yvals = np.asarray(selected["slot_Centroid_y"], dtype=int)

            exp = exp.get()
            for x, y in zip(xvals, yvals):
                bbox = Box2I(Point2I(x, y), Extent2I(2, 2))
                bbox.grow(self.config.stamp_size // 2 - 1)
                cutout = exp[bbox]
                stamp_array[stamp_idx] = cutout.image.array
                stamp_idx += 1
        stamp_table = vstack(selected_tables, metadata_conflicts="silent") if selected_tables else Table()
        # Hide array in single-row table for serialization convenience.
        stamp_array = Table({
            "stamp_array": [stamp_array[:stamp_idx]],
        })

        return pipeBase.Struct(
            cutout_star_stamp_array=stamp_array,
            cutout_star_stamp_table=stamp_table,
        )
