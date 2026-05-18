from collections import defaultdict
import numpy as np
from matplotlib.figure import Figure

import lsst.pipe.base.connectionTypes as ct
import lsst.pipe.base as pipeBase
import lsst.pex.config as pexConfig
from lsst.geom import Point2D
from lsst.afw.cameraGeom import Camera, PIXELS, FIELD_ANGLE
from astropy.table import Table

__all_ = ["StarStampPlotConnections", "StarStampPlotConfig", "StarStampPlot"]


class StarStampPlotConnections(
    pipeBase.PipelineTaskConnections,
    dimensions=("instrument", "visit"),
):
    cutout_star_stamp_array = ct.Input(
        name="cutout_star_stamp_array",
        doc="cutout stamps of stars",
        dimensions=("instrument", "visit"),
        storageClass="ArrowAstropy",
    )
    cutout_star_stamp_table = ct.Input(
        name="cutout_star_stamp_table",
        doc="table of metadata for cutout stamps of stars",
        dimensions=("instrument", "visit"),
        storageClass="ArrowAstropy",
    )
    camera = ct.PrerequisiteInput(
        name="camera",
        doc="Input camera to construct complete exposures.",
        dimensions=["instrument"],
        storageClass="Camera",
        isCalibration=True,
    )
    cutout_star_stamp_plot = ct.Output(
        name="cutout_star_stamp_plot",
        doc="plot of cutout stamps of stars",
        dimensions=("instrument", "visit"),
        storageClass="Plot",
    )


class StarStampPlotConfig(
    pipeBase.PipelineTaskConfig,
    pipelineConnections=StarStampPlotConnections,
):
    max_stamps_per_detector = pexConfig.Field[int](
        doc="Maximum number of stamps to plot per detector",
        default=2,
    )
    max_stamps = pexConfig.Field[int](
        doc="Maximum number of stamps to plot in total",
        default=50,
    )
    plot_size = pexConfig.Field[int](
        doc="size of plot in pixels (plot_size x plot_size)",
        default=400,
    )
    stamp_size = pexConfig.Field[int](
        doc="size of cutout stamps in pixels (stamp_size x stamp_size)",
        default=24,
    )


class StarStampPlot(pipeBase.PipelineTask):
    """Make a plot of cutout stamps of stars."""

    ConfigClass = StarStampPlotConfig
    _DefaultName = "StarStampPlot"

    def runQuantum(
        self,
        butlerQC: pipeBase.QuantumContext,
        inputRefs: pipeBase.InputQuantizedConnection,
        outputRefs: pipeBase.OutputQuantizedConnection,
    ) -> None:
        inputs = butlerQC.get(inputRefs)
        outputs = self.run(**inputs)
        # butlerQC.put(outputs, outputRefs)

    def run(
        self,
        cutout_star_stamp_array: Table,
        cutout_star_stamp_table: Table,
        camera: Camera,
    ) -> pipeBase.Struct:
        cutout_star_stamp_array = cutout_star_stamp_array["stamp_array"][0]

        # Hard code 1.8 degrees as the plot extent.

        outarr = np.zeros((self.config.plot_size, self.config.plot_size))
        nstamps_per_detector = defaultdict(int)
        nstamps = 0
        rng = np.random.default_rng(cutout_star_stamp_table["id"][0])
        permutation = rng.permutation(len(cutout_star_stamp_table))
        for idx in permutation:
            if nstamps >= self.config.max_stamps:
                break
            row = cutout_star_stamp_table[idx]
            detNum = row["detector"]
            if nstamps_per_detector[detNum] >= self.config.max_stamps_per_detector:
                continue
            detector = camera[detNum]
            fy, fx = np.rad2deg(  # Transpose EDCS -> DVCS
                detector.transform(
                    Point2D(row["slot_Centroid_x"], row["slot_Centroid_y"]),
                    PIXELS,
                    FIELD_ANGLE
                )
            )
            fy = -fy  # We want fy to point down.

            plotx = int((fx + 1.8) / 3.6 * self.config.plot_size)
            ploty = int((fy + 1.8) / 3.6 * self.config.plot_size)

            arr = np.flipud(cutout_star_stamp_array[idx].T)
            if arr.shape > (self.config.stamp_size, self.config.stamp_size):
                x0 = (arr.shape[0] - self.config.stamp_size) // 2
                y0 = (arr.shape[1] - self.config.stamp_size) // 2
                arr = arr[x0:x0+self.config.stamp_size, y0:y0+self.config.stamp_size]

            xmin = plotx - self.config.stamp_size // 2
            xmax = plotx + self.config.stamp_size // 2
            ymin = ploty - self.config.stamp_size // 2
            ymax = ploty + self.config.stamp_size // 2

            if 0 <= xmin and xmax <= self.config.plot_size and 0 <= ymin and ymax <= self.config.plot_size:
                # view = outarr[xmin:xmax, ymin:ymax]
                view = outarr[ymin:ymax, xmin:xmax]
                view[...] = np.maximum(view, arr/arr.max())
                nstamps_per_detector[detNum] += 1
                nstamps += 1

        fig = Figure(figsize=(20, 20))
        ax = fig.add_subplot(111)
        fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
        ax.imshow(outarr, origin="lower", cmap="gray", vmin=0.1, vmax=1.0, interpolation="none", extent=(-1.8, 1.8, -1.8, 1.8))
        ax.set_xticks([])
        ax.set_yticks([])

        fig.savefig("test.png", dpi=100)
        return pipeBase.Struct(cutout_star_stamp_plot=fig)