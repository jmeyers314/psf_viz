from tqdm import tqdm
from matplotlib.figure import Figure
import numpy as np

import lsst.pex.config as pexConfig
import lsst.pipe.base as pipeBase
import lsst.pipe.base.connectionTypes as ct
from lsst.daf.butler import DeferredDatasetHandle
from lsst.afw.image import Exposure
from lsst.geom import Box2I, Point2I, Extent2I

__all__ = ["CutoutArrayPlotConnections", "CutoutArrayPlotConfig", "CutoutArrayPlot"]


class CutoutArrayPlotConnections(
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
    cutout_array_plot = ct.Output(
        name="cutout_array_plot",
        doc="cutout array plot",
        dimensions=("instrument", "visit"),
        storageClass="Plot",
    )


class CutoutArrayPlotConfig(
    pipeBase.PipelineTaskConfig,
    pipelineConnections=CutoutArrayPlotConnections,
):
    cutout_size = pexConfig.Field[int](
        doc="size of cutout array in pixels (cutout_size x cutout_size)",
        default=300,
    )
    one_per_raft = pexConfig.Field[bool](
        doc="whether to produce one cutout per raft instead of one per detector",
        default=False,
    )


class CutoutArrayPlot(pipeBase.PipelineTask):
    """Make an array of cutouts centered on the sources in the input exposures."""

    ConfigClass = CutoutArrayPlotConfig
    _DefaultName = "CutoutArrayPlot"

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
        exposures: list[DeferredDatasetHandle | Exposure],
    ) -> pipeBase.Struct:
        outarr = np.zeros(
            (self.config.cutout_size*15, self.config.cutout_size*15),
            dtype=np.float32,
        )
        cutouts = []  # store for computing vmin/vmax for plotting
        for exp in tqdm(exposures):
            if exp.dataId["detector"] >= 189:
                continue
            bbox = (
                exp.getBBox()
                if isinstance(exp, Exposure)
                else exp.get(component="bbox")
            )
            cutout_bbox = Box2I(Point2I(bbox.getCenter()), Extent2I(2, 2))
            cutout_bbox.grow(self.config.cutout_size // 2 - 1)
            cutout = (
                exp[cutout_bbox]
                if isinstance(exp, Exposure)
                else exp.get(parameters={"bbox": cutout_bbox})
            )
            detector = cutout.detector

            name = detector.getName()
            raft, slot = name.split("_")[:2]
            raft_col = int(raft[1])
            raft_row = int(raft[2])
            slot_col = int(slot[1])
            slot_row = int(slot[2])

            y0 = (raft_row * 3 + slot_row) * self.config.cutout_size
            x0 = (raft_col * 3 + slot_col) * self.config.cutout_size

            y1 = y0 + self.config.cutout_size
            x1 = x0 + self.config.cutout_size
            if y0 < 0 or x0 < 0 or y1 > outarr.shape[0] or x1 > outarr.shape[1]:
                raise ValueError(
                    f"Computed cutout placement for detector {name} is out of bounds: "
                    f"x=[{x0}, {x1}), y=[{y0}, {y1}), outarr shape={outarr.shape}"
                )

            arr = cutout.image.array.T
            outarr[y0:y1, x0:x1] = arr
            cutouts.append(arr)

        vmin, vmax = np.nanquantile(np.array(cutouts), [0.07, 0.9995])

        itl_rafts = [
            (0, 1), (0, 2),
            (1, 0), (1, 4),
            (2, 0), (2, 4),
            (3, 0), (3, 4)
        ]
        e2v_rafts = [
            (0, 3),
            (1, 1), (1, 2), (1, 3),
            (2, 1), (2, 2), (2, 3),
            (3, 1), (3, 2), (3, 3),
            (4, 1), (4, 2), (4, 3),
        ]

        overlay = np.zeros(outarr.shape+(3,), dtype=np.float32)
        rafts = np.zeros_like(overlay)
        for row, col in itl_rafts:
            y0 = row * 3 * self.config.cutout_size
            x0 = col * 3 * self.config.cutout_size
            y1 = y0 + 3 * self.config.cutout_size
            x1 = x0 + 3 * self.config.cutout_size
            overlay[y0:y1, x0:x1] = [0, 0.5, 0.5] # cyan
            # Highlight the raft edges a bit
            rafts[y0:y1, x0:x0+1] = [1, 1, 1]
            rafts[y0:y1, x1:x1+1] = [1, 1, 1]
            rafts[y0:y0+1, x0:x1] = [1, 1, 1]
            rafts[y1:y1+1, x0:x1] = [1, 1, 1]
        for row, col in e2v_rafts:
            y0 = row * 3 * self.config.cutout_size
            x0 = col * 3 * self.config.cutout_size
            y1 = y0 + 3 * self.config.cutout_size
            x1 = x0 + 3 * self.config.cutout_size
            overlay[y0:y1, x0:x1] = [0, 0, 1] # blue
            # Highlight the raft edges a bit
            rafts[y0:y1, x0:x0+1] = [1, 1, 1]
            rafts[y0:y1, x1:x1+1] = [1, 1, 1]
            rafts[y0:y0+1, x0:x1] = [1, 1, 1]
            rafts[y1:y1+1, x0:x1] = [1, 1, 1]

        fig = Figure(figsize=(20, 20), dpi=225)
        ax = fig.add_subplot(111)
        fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
        ax.imshow(outarr, origin="lower", cmap="Greys_r", vmin=vmin, vmax=vmax, interpolation="none")
        ax.imshow(overlay, origin="upper", alpha=0.04, interpolation="none")
        ax.imshow(rafts, origin="upper", alpha=0.2, interpolation="none")
        ax.set_xticks([])
        ax.set_yticks([])

        return pipeBase.Struct(
            cutout_array_plot=fig,
        )
