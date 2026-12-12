import warnings
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass, field

import dask
import numpy as np
import numpy.typing as npt

from napari.layers.base._slice import _next_request_id
from napari.layers.surface._surface_constants import SurfaceProjectionMode
from napari.layers.utils._slice_input import _SliceInput, _ThickNDSlice
from napari.layers.utils.layer_utils import _chunk_boundaries, _chunks_metadata
from napari.utils._dask_utils import DaskIndexer

OptArray = npt.NDArray | None

# Target input size for spatial selection. Never split a source row chunk
# between batches, even when a single chunk exceeds this target.
_GEOMETRY_BATCH_BYTES = 16 * 1024**2


def _geometry_batches(array) -> Iterator[tuple[slice, np.ndarray]]:
    """Read consecutive rows once, keeping all columns of a vertex together."""
    if isinstance(array, np.ndarray):
        yield slice(None), array
        return
    n, width = array.shape
    rows = max(1, _GEOMETRY_BATCH_BYTES // (width * array.dtype.itemsize))
    if n <= rows:
        yield slice(None), _materialize(array)[0]
        return

    chunks = _chunks_metadata(array)
    bounds = _chunk_boundaries(chunks[0], n) if chunks is not None else None
    start = 0
    while start < n:
        stop = min(start + rows, n)
        if bounds is not None:
            i = np.searchsorted(bounds, stop, side='right') - 1
            stop = bounds[i] if bounds[i] > start else bounds[i + 1]
        yield slice(start, stop), _materialize(array[start:stop])[0]
        start = stop


def _join_batches(parts: list[np.ndarray]) -> np.ndarray:
    if len(parts) == 1:
        return parts[0]
    if any(np.ma.isMaskedArray(part) for part in parts):
        return np.ma.concatenate(parts)
    return np.concatenate(parts)


def _materialize(*arrays):
    """Compute selected fields together so Dask can share source reads."""
    if all(a is None or isinstance(a, np.ndarray) for a in arrays):
        return arrays
    return tuple(
        None if a is None else np.asanyarray(a)
        for a in dask.compute(*arrays, traverse=False)
    )


def _select_rows(array, rows: np.ndarray, frame: tuple[int, ...] = ()):
    """Select a vertex attribute without reading unused frames."""
    if not len(rows) and not isinstance(array, np.ndarray):
        # Dask can still read the first chunk for an empty index.
        return np.empty((0, *array.shape[len(frame) + 1 :]), dtype=array.dtype)
    if frame:
        array = array[frame]
    # Rows are sorted and unique. Skip an identity gather on lazy arrays.
    if (
        not isinstance(array, np.ndarray)
        and len(rows) == array.shape[0]
        and rows[-1] == len(rows) - 1
    ):
        return array
    return array[rows]


def _remap_faces(
    faces: np.ndarray, valid: np.ndarray, old_to_new: np.ndarray
) -> np.ndarray:
    """Keep whole triangles in source order, using the global vertex map."""
    if type(faces) is np.ndarray and faces.shape[1:] == (3,):
        a, b, c = faces.T
        keep = valid[a] & valid[b] & valid[c]
    else:
        keep = valid[faces].all(axis=1)
    return old_to_new[faces[keep]]


@dataclass(frozen=True)
class _SurfaceSliceResponse:
    """Contains all the output data of slicing a surface layer.

    Attributes
    ----------
    vertices : array like
        Sliced vertices coordinates.
    faces : array like
        Faces reindexed for the sliced vertices.
    slice_input : _SliceInput
        Describes the slicing plane or bounding box in the layer's dimensions.
    request_id : int
        The identifier of the request from which this was generated.
    """

    vertices: np.ndarray = field(repr=False)
    faces: np.ndarray = field(repr=False)
    values: np.ndarray | None = field(repr=False)
    vertex_colors: np.ndarray | None = field(repr=False)
    texcoords: np.ndarray | None = field(repr=False)
    slice_input: _SliceInput
    request_id: int


@dataclass(frozen=True)
class _SurfaceSliceRequest:
    """A callable that stores all the input data needed to slice a Surface layer.

    This should be treated a deeply immutable structure, even though some
    fields can be modified in place. It is like a function that has captured
    all its inputs already.

    In general, the calling an instance of this may take a long time, so you may
    want to run it off the main thread.

    Attributes
    ----------
    slice_input : _SliceInput
        Describes the slicing plane or bounding box in the layer's dimensions.
    data : Any
        The layer's data field, which is the main input to slicing.
    data_slice : _ThickNDSlice
        The slicing coordinates and margins in data space.
    dask_indexer : DaskIndexer
        The layer's Dask context for async reads. Synchronous reads already
        enter this context in the layer's slicing state.
    """

    slice_input: _SliceInput
    data: tuple = field(repr=False)
    vertex_colors: np.ndarray | None = field(repr=False)
    texcoords: np.ndarray | None = field(repr=False)
    data_slice: _ThickNDSlice = field(repr=False)
    projection_mode: SurfaceProjectionMode
    id: int = field(default_factory=_next_request_id)
    dask_indexer: DaskIndexer = field(default=nullcontext, repr=False)

    def __call__(self) -> _SurfaceSliceResponse:
        with self.dask_indexer():
            return self._slice()

    def _slice(self) -> _SurfaceSliceResponse:
        # Return early if no data
        if len(self.data) == 0:
            return self._empty_response()

        disp = self.slice_input.displayed

        vertices, faces, values = self.data
        extra_dims = values.ndim - 1
        if any(d < extra_dims for d in disp):
            warnings.warn(
                'All extra dimensions corresponding to vertex values must be non-displayed dimensions. '
                'Data cannot be shown.',
                UserWarning,
                stacklevel=3,
            )
            return self._empty_response()

        # Value axes lead the source array regardless of the viewer order.
        # Check before truncating so negative fractions don't select frame 0.
        point = self.data_slice.point
        for axis, size in enumerate(values.shape[:-1]):
            if not 0 <= point[axis] < size:
                return self._empty_response()
        frame_index = tuple(int(x) for x in point[:extra_dims])

        displayed = [d - extra_dims for d in disp]
        hidden = [d for d in self.slice_input.not_displayed if d >= extra_dims]
        vertex_colors = self.vertex_colors
        texcoords = self.texcoords

        if hidden:
            vertices, faces, rows = self._slice_geometry(
                displayed, hidden, extra_dims
            )
        else:
            vertices = vertices[:, displayed]
            rows = (
                np.arange(len(vertices), dtype=np.intp) if extra_dims else None
            )

        if rows is not None:
            if vertex_colors is not None:
                # Static (N, C) colors are shared by every frame.
                color_frame = frame_index if vertex_colors.ndim > 2 else ()
                vertex_colors = _select_rows(vertex_colors, rows, color_frame)
                values = None
            else:
                values = _select_rows(values, rows, frame_index)
            if texcoords is not None:
                texcoords = _select_rows(texcoords, rows)

        vertices, faces, values, vertex_colors, texcoords = _materialize(
            vertices, faces, values, vertex_colors, texcoords
        )
        if not hidden and rows is not None:
            # Normalize negative indices and preserve the sliced face dtype.
            faces = rows[faces]
        return _SurfaceSliceResponse(
            vertices=vertices,
            faces=faces,
            values=values,
            vertex_colors=vertex_colors,
            texcoords=texcoords,
            slice_input=self.slice_input,
            request_id=self.id,
        )

    def _slice_geometry(
        self, displayed: list[int], hidden: list[int], extra_dims: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Select vertices and whole faces within the spatial slab."""
        vertices, faces = self.data[:2]
        point, m_left, m_right = self.data_slice.as_array()
        if self.projection_mode == 'none':
            low = point.copy()
            high = point.copy()
        else:
            low = point - m_left
            high = point + m_right

        # A zero-width slab covers one data pixel, including both ends.
        too_thin_slice = np.isclose(high, low)
        low[too_thin_slice] -= 0.5
        high[too_thin_slice] += 0.5

        # Small meshes can share a single source read across both arrays.
        if (
            dask.is_dask_collection(vertices)
            and dask.is_dask_collection(faces)
            and vertices.nbytes + faces.nbytes <= _GEOMETRY_BATCH_BYTES
        ):
            vertices, faces = _materialize(vertices, faces)

        columns = [d - extra_dims for d in hidden]
        valid = np.empty(len(vertices), dtype=bool)
        selected = []
        for batch, block in _geometry_batches(vertices):
            coords = block[:, columns]
            inside = np.all(
                (coords >= low[hidden]) & (coords <= high[hidden]), axis=1
            )
            inside = np.ma.filled(inside, False)
            valid[batch] = inside
            selected.append(block[np.ix_(inside, displayed)])
            # Release the previous input before reading the next batch.
            del block, coords

        rows = np.flatnonzero(valid)
        # Only vertices of retained faces are looked up in this map.
        old_to_new = np.empty(len(valid), dtype=np.intp)
        old_to_new[rows] = np.arange(len(rows))
        triangles = [
            _remap_faces(block, valid, old_to_new)
            for _, block in _geometry_batches(faces)
        ]
        return _join_batches(selected), _join_batches(triangles), rows

    def _empty_response(self) -> _SurfaceSliceResponse:
        return _SurfaceSliceResponse(
            vertices=np.empty((0, self.slice_input.ndisplay), dtype=int),
            faces=np.empty((0, 3), dtype=int),
            values=None,
            vertex_colors=None,
            texcoords=None,
            slice_input=self.slice_input,
            request_id=self.id,
        )
