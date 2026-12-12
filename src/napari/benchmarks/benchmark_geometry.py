"""Public 3D picking benchmarks for layers backed by triangle meshes."""

import numpy as np

from napari.components.dims import Dims
from napari.layers import Shapes, Surface


class MeshPickingSuite:
    params = ['surface', 'sparse_surface', 'shapes']
    param_names = ['mesh']

    def setup(self, mesh):
        if mesh == 'shapes':
            # Place one rectangle on each of two planes at each grid point.
            z, y, x = np.indices((2, 10, 100)).reshape(3, -1)
            origins = np.column_stack((z, 4 * y, 4 * x))
            corners = np.array([[0, 0, 0], [0, 0, 2], [0, 2, 2], [0, 2, 0]])
            self.layer = Shapes(
                origins[:, None, :] + corners, shape_type='rectangle'
            )
        else:
            side = 513
            y, x = np.indices((side, side), dtype=np.float32).reshape(2, -1)
            vertices = np.column_stack((y / 4, y, x))
            i = (
                np.arange(side**2, dtype=np.int32)
                .reshape(side, side)[:-1, :-1]
                .ravel()
            )
            faces = np.vstack(
                (
                    np.column_stack((i, i + 1, i + side)),
                    np.column_stack((i + 1, i + side + 1, i + side)),
                )
            )
            if mesh == 'sparse_surface':
                faces = faces[::100]
            self.layer = Surface((vertices, faces, x + y))
        self.layer._slice_dims(Dims(ndim=3, ndisplay=3))

    def time_get_value_3d(self, mesh):
        self.layer.get_value(
            position=[0, 0.4, 0.4],
            view_direction=[1, 0, 0],
            dims_displayed=[0, 1, 2],
            world=False,
        )


if __name__ == '__main__':
    from utils import run_benchmark

    run_benchmark()
