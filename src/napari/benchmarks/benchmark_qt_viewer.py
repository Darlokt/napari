# See "Writing benchmarks" in the asv docs for more information.
# https://asv.readthedocs.io/en/latest/writing_benchmarks.html
# or the napari documentation on benchmarking
# https://github.com/napari/napari/blob/main/docs/BENCHMARKS.md
import numpy as np
from vispy.geometry import create_sphere

import napari


class QtViewerSuite:
    """Benchmarks for viewing images in the viewer."""

    def setup(self):
        self.viewer = None

    def teardown(self):
        self.viewer.window.close()

    def time_create_viewer(self):
        """Time to create the viewer."""
        self.viewer = napari.Viewer()


class QtViewerSurfaceSuite:
    """Update vertex colors on a fixed, smooth-shaded mesh."""

    params = [128, 512]
    param_names = ['resolution']

    def setup(self, resolution):
        mesh = create_sphere(rows=resolution, cols=resolution)
        vertices = mesh.get_vertices()
        values = np.zeros((2, len(vertices)), dtype=np.float32)
        colors = np.random.default_rng(0).random(
            (*values.shape, 4), dtype=np.float32
        )
        self.viewer = napari.Viewer(ndisplay=3, show=False)
        with self.viewer._layer_slicer.force_sync():
            self.viewer.add_surface(
                (vertices, mesh.get_faces(), values),
                vertex_colors=colors,
                shading='smooth',
                contrast_limits=(0, 1),
            )
            self.viewer.dims.set_current_step(0, 0)

    def time_rgba_frame(self, resolution):
        """Time a slider change through the VisPy update, excluding drawing."""
        with self.viewer._layer_slicer.force_sync():
            dims = self.viewer.dims
            dims.set_current_step(0, 1 - dims.current_step[0])

    def teardown(self, resolution):
        self.viewer.close()


if __name__ == '__main__':
    from utils import run_benchmark

    run_benchmark()
