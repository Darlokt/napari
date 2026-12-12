from dataclasses import replace

import dask
import dask.array as da
import numpy as np
import pytest

from napari.components.dims import Dims
from napari.layers import Surface
from napari.layers.surface import _slice


@pytest.fixture
def tracked_arrays():
    calls = []

    def lazy(name, array):
        @dask.delayed
        def read():
            calls.append(name)
            return array

        return da.from_delayed(read(), shape=array.shape, dtype=array.dtype)

    return calls, lazy


@pytest.mark.parametrize('ndisplay', [2, 3])
@pytest.mark.parametrize('colors', [False, True])
def test_lazy_surface_frame(tracked_arrays, ndisplay, colors):
    """Read each needed block once, including a shared source for UVs."""
    calls, lazy = tracked_arrays
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    faces = np.array([[1, 2, 3], [0, 2, 3]])
    values = np.arange(8).reshape(2, 4)
    layer = Surface((vertices, faces, values))
    dims = Dims(ndim=4, ndisplay=ndisplay, point=(1, 0, 0, 0))
    request = layer._slicing_state._make_slice_request(dims)

    rgba = np.arange(16).reshape(4, 4) / 16
    shared = lazy('rgba', rgba)
    mesh = lazy('mesh', np.vstack((vertices, faces)))
    request = replace(
        request,
        data=(
            mesh[:4],
            mesh[4:],
            da.stack([lazy('first', values[0]), lazy('second', values[1])]),
        ),
        vertex_colors=da.stack([lazy('unused', rgba), shared])
        if colors
        else None,
        texcoords=shared[:, :2],
    )
    assert not calls
    result = request()
    expected = ['mesh', 'rgba']
    if not colors:
        expected.append('second')
    assert sorted(calls) == sorted(expected)
    for array in (
        result.vertices,
        result.faces,
        result.values,
        result.vertex_colors,
        result.texcoords,
    ):
        assert array is None or isinstance(array, np.ndarray)

    rows = [0, 2, 3] if ndisplay == 2 else [0, 1, 2, 3]
    np.testing.assert_array_equal(result.vertices, vertices[rows, -ndisplay:])
    np.testing.assert_array_equal(
        result.faces, [[0, 1, 2]] if ndisplay == 2 else faces
    )
    np.testing.assert_array_equal(result.texcoords, rgba[rows, :2])
    if colors:
        assert result.values is None
        np.testing.assert_array_equal(result.vertex_colors, rgba[rows])
    else:
        np.testing.assert_array_equal(result.values, values[1, rows])


def test_lazy_surface_all_axes_displayed(tracked_arrays):
    """Without slicing, both values and colors are part of the view."""
    calls, lazy = tracked_arrays
    vertices = np.array([[0, 0], [1, 0], [0, 1]])
    faces = np.array([[0, 1, 2]])
    rgba = np.arange(12).reshape(3, 4) / 12
    shared = lazy('rgba', rgba)
    layer = Surface(
        (lazy('vertices', vertices), lazy('faces', faces), shared[:, 0]),
        vertex_colors=shared,
        contrast_limits=(0, 1),
        cache=False,
    )
    assert sorted(calls) == ['faces', 'rgba', 'vertices']
    np.testing.assert_array_equal(layer._view_vertex_values, rgba[:, 0])
    np.testing.assert_array_equal(layer._view_vertex_colors, rgba)


def test_lazy_surface_empty_slab(tracked_arrays):
    """Do not read attribute chunks for an empty selection."""
    calls, lazy = tracked_arrays
    vertices = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1]])
    layer = Surface(
        (vertices, np.array([[0, 1, 2]]), lazy('values', np.arange(3))),
        texcoords=lazy('uv', np.ones((3, 2))),
        contrast_limits=(0, 2),
        cache=False,
    )
    assert layer._view_vertex_values.shape == (0,)
    assert layer._view_texcoords.shape == (0, 2)
    assert not calls


def test_lazy_surface_batches(tracked_arrays, monkeypatch):
    """Face indices span vertex chunks, including a negative index."""
    calls, lazy = tracked_arrays
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    faces = np.array([[0, 2, -1], [1, 2, 3], [3, 2, 0]])
    monkeypatch.setattr(_slice, '_GEOMETRY_BATCH_BYTES', vertices[0].nbytes)
    layer = Surface(
        (
            da.concatenate(
                [lazy('v0', vertices[:2]), lazy('v1', vertices[2:])]
            ),
            da.concatenate([lazy('f0', faces[:1]), lazy('f1', faces[1:])]),
        ),
        cache=False,
    )
    assert sorted(calls) == ['f0', 'f1', 'v0', 'v1']
    np.testing.assert_array_equal(layer._view_faces, [[0, 1, 2], [2, 1, 0]])
    calls.clear()
    np.testing.assert_array_equal(layer.extent.data, [[0, 0, 0], [1, 1, 1]])
    assert sorted(calls) == ['v0', 'v1']
