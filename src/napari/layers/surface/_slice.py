import warnings
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from napari.layers.base._slice import _next_request_id
from napari.layers.surface._surface_constants import SurfaceProjectionMode
from napari.layers.utils._slice_input import _SliceInput, _ThickNDSlice

OptArray = npt.NDArray | None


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
    others
        See the corresponding attributes in `Layer` and `Points`.
    """

    slice_input: _SliceInput
    data: tuple = field(repr=False)
    vertex_colors: np.ndarray | None = field(repr=False)
    texcoords: np.ndarray | None = field(repr=False)
    data_slice: _ThickNDSlice = field(repr=False)
    projection_mode: SurfaceProjectionMode
    id: int = field(default_factory=_next_request_id)

    def __call__(self) -> _SurfaceSliceResponse:
        # Return early if no data
        if len(self.data) == 0:
            return self._empty_response()

        disp = self.slice_input.displayed

        # the presence of vertex_values can add extra dimensions to the layer
        # which are not present in the data itself. We need to adjust for this
        # by offsetting the dim number by the amount of extra dims
        values_orig = self.data[2]
        extra_dims = values_orig.ndim - 1
        if any(d < extra_dims for d in disp):
            warnings.warn(
                'All extra dimensions corresponding to vertex values must be non-displayed dimensions. '
                'Data cannot be shown.',
                UserWarning,
                stacklevel=2,
            )
            return self._empty_response()

        if not self.slice_input.not_displayed:
            return _SurfaceSliceResponse(
                vertices=self.data[0][:, disp],
                faces=self.data[1],
                values=self.data[2],
                vertex_colors=self.vertex_colors,
                texcoords=self.texcoords,
                slice_input=self.slice_input,
                request_id=self.id,
            )

        # Value axes lead the source array regardless of the viewer order.
        # Check before truncating so negative fractions don't select frame 0.
        point = self.data_slice.point
        for axis, size in enumerate(values_orig.shape[:-1]):
            if not 0 <= point[axis] < size:
                return self._empty_response()
        frame_index = tuple(int(x) for x in point[:extra_dims])

        vertices, faces, valid_vertices = self._slice_geometry(extra_dims)
        values = texcoords = None
        vertex_colors = self.vertex_colors
        if vertex_colors is not None:
            # Static (N, C) colors are shared by every frame.
            if vertex_colors.ndim > 2:
                vertex_colors = vertex_colors[frame_index]
            vertex_colors = vertex_colors[valid_vertices]
        elif len(self.data) == 3:
            values = values_orig[frame_index][valid_vertices]

        if self.texcoords is not None:
            texcoords = self.texcoords[valid_vertices]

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
        self, extra_dims: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return displayed vertices, remapped faces and source vertex indices."""
        vertices, faces = self.data[:2]
        displayed = [d - extra_dims for d in self.slice_input.displayed]
        hidden = [d for d in self.slice_input.not_displayed if d >= extra_dims]

        # Reading the three corners separately can trigger repeated lazy
        # reads. Keep the original indexing for lazy and masked arrays.
        numpy_mesh = (
            all(
                a is None or type(a) is np.ndarray
                for a in (*self.data, self.vertex_colors, self.texcoords)
            )
            and faces.ndim == 2
            and faces.shape[1] == 3
            and faces.dtype.kind in 'iu'
        )
        if numpy_mesh and not hidden:
            # Only the value frame changes. Indexing the identity map keeps
            # negative indices, bounds checks and the usual sliced face dtype.
            rows = np.arange(len(vertices), dtype=np.intp)
            return vertices[:, displayed], rows[faces], rows

        point, m_left, m_right = self.data_slice.as_array()
        if self.projection_mode == 'none':
            low = point.copy()
            high = point.copy()
        else:
            low = point - m_left
            high = point + m_right

        # assume slice thickness of 1 in data pixels
        # (same as before thick slices were implemented)
        too_thin_slice = np.isclose(high, low)
        low[too_thin_slice] -= 0.5
        high[too_thin_slice] += 0.5

        coords = vertices[:, [d - extra_dims for d in hidden]]
        inside = np.all(
            (coords >= low[hidden]) & (coords <= high[hidden]), axis=1
        )
        if numpy_mesh:
            rows = np.flatnonzero(inside)
            selected = vertices[np.ix_(rows, displayed)]
            # Keep only whole triangles, in their original order.
            a, b, c = faces.T
            keep = inside[a] & inside[b] & inside[c]
        else:
            rows = np.argwhere(inside).reshape(-1)
            selected = vertices[:, displayed][rows]
            valid = np.zeros(coords.shape[0], dtype=bool)
            valid[rows] = True
            keep = valid[faces].all(axis=1)

        # Only vertices of retained faces are looked up in this map.
        old_to_new = np.empty(coords.shape[0], dtype=np.intp)
        old_to_new[rows] = np.arange(rows.shape[0])
        return selected, old_to_new[faces[keep]], rows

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
