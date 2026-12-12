# See "Writing benchmarks" in the asv docs for more information.
# https://asv.readthedocs.io/en/latest/writing_benchmarks.html
# or the napari documentation on benchmarking
# https://github.com/napari/napari/blob/main/docs/BENCHMARKS.md
import numpy as np

from napari.components.dims import Dims
from napari.layers import Surface


class Surface2DSuite:
    """Benchmarks for the Surface layer with 2D data"""

    params = [2**i for i in range(4, 18, 2)]

    def setup(self, n):
        np.random.seed(0)
        self.data = (
            np.random.random((n, 2)),
            np.random.randint(n, size=(n, 3)),
            np.random.random(n),
        )
        self.layer = Surface(self.data)

    def time_create_layer(self, n):
        """Time to create an image layer."""
        Surface(self.data)

    def time_refresh(self, n):
        """Time to refresh view."""
        self.layer.refresh()

    def time_set_view_slice(self, n):
        """Time to set view slice."""
        if hasattr(self.layer, '_slicing_state'):
            self.layer._slicing_state._set_view_slice()
        else:
            # before https://github.com/napari/napari/pull/8254
            self.layer._set_view_slice()

    def time_update_thumbnail(self, n):
        """Time to update thumbnail."""
        self.layer._update_thumbnail()

    def time_get_value(self, n):
        """Time to get current value."""
        self.layer.get_value((0,) * 2)

    def mem_layer(self, n):
        """Memory used by layer."""
        return self.layer

    def mem_data(self, n):
        """Memory used by raw data."""
        return self.data


class Surface3DSuite:
    """Benchmarks for the Surface layer with 3D data."""

    params = [2**i for i in range(4, 18, 2)]

    def setup(self, n):
        np.random.seed(0)
        self.data = (
            np.random.random((n, 3)),
            np.random.randint(n, size=(n, 3)),
            np.random.random(n),
        )
        self.layer = Surface(self.data)

    def time_create_layer(self, n):
        """Time to create a layer."""
        Surface(self.data)

    def time_refresh(self, n):
        """Time to refresh view."""
        self.layer.refresh()

    def time_set_view_slice(self, n):
        """Time to set view slice."""
        if hasattr(self.layer, '_slicing_state'):
            self.layer._slicing_state._set_view_slice()
        else:
            # before https://github.com/napari/napari/pull/8254
            self.layer._set_view_slice()

    def time_update_thumbnail(self, n):
        """Time to update thumbnail."""
        self.layer._update_thumbnail()

    def time_get_value(self, n):
        """Time to get current value."""
        self.layer.get_value((0,) * 3)

    def mem_layer(self, n):
        """Memory used by layer."""
        return self.layer

    def mem_data(self, n):
        """Memory used by raw data."""
        return self.data


class SurfaceSliceSuite:
    """Slice a scalar time series on a grid with four rows per Z plane."""

    params = [181, 513]
    param_names = ['side']

    def setup(self, side):
        y, x = np.indices((side, side), dtype=np.float32)
        vertices = np.column_stack(((y // 4).ravel(), y.ravel(), x.ravel()))
        # Split each grid cell into two triangles.
        corner = np.arange(side**2, dtype=np.int32).reshape(side, side)
        a = corner[:-1, :-1].ravel()
        faces = np.vstack(
            [
                np.column_stack((a, a + 1, a + side)),
                np.column_stack((a + 1, a + side + 1, a + side)),
            ]
        )
        values = np.stack((y.ravel(), x.ravel()))
        layer = Surface((vertices, faces, values))
        dims = Dims(
            ndim=4,
            ndisplay=3,
            range=((0, side - 1, 1),) * 4,
            point=(1, side // 8, 0, 0),
        )
        self.frame = layer._slicing_state._make_slice_request(dims)
        dims.ndisplay = 2
        self.slab = layer._slicing_state._make_slice_request(dims)

    def time_scalar_frame(self, side):
        self.frame()

    def time_thin_slab(self, side):
        self.slab()


if __name__ == '__main__':
    from utils import run_benchmark

    run_benchmark()
