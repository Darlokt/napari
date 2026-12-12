import numpy as np

from napari.layers.shapes.shape_types import (
    CoordinateArray,
    CoordinateDtype,
    IndexArray,
    IndexDtype,
    PackedTriangleArray,
    ShapeColorArray,
    ShapeColorDtype,
    TriangleDtype,
)


class Mesh:
    """Contains packed shape meshes and their visible triangles in draw order.

    Parameters
    ----------
    ndisplay : int
        Number of displayed dimensions.

    Attributes
    ----------
    ndisplay : int
        Number of displayed dimensions.
    vertices : np.ndarray
        Array of shape (Q, ndisplay). Each shape's face vertices are
        followed by its edge vertices with the edge width applied.
        Each shape keeps its own edge centers and offsets for width
        changes and selection outlines.
    vertices_index : np.ndarray
        Start of each shape's vertex allocation, followed by the total size.
    triangles : np.ndarray
        Px3 array of vertex indices that form the mesh triangles
    triangles_index : np.ndarray
        Start of each shape's triangle allocation, followed by the total size.
        After edits, a shape may use fewer rows than its allocation.
    triangles_colors : np.ndarray
        Px4 array of the rgba color of each triangle
    displayed_triangles : np.ndarray
        Vertex indices for visible triangles in draw order.
    displayed_triangles_colors : np.ndarray
        RGBA color of each displayed triangle.
    displayed_triangles_to_shape_index : np.ndarray
        Layer index of the shape that owns each displayed triangle.

    Notes
    -----
    _types : list
        Length two list of the different mesh types corresponding to faces and
        edges
    """

    _types = ('face', 'edge')
    vertices: CoordinateArray
    triangles: PackedTriangleArray
    triangles_colors: ShapeColorArray
    displayed_triangles: PackedTriangleArray
    displayed_triangles_colors: ShapeColorArray
    displayed_triangles_to_shape_index: IndexArray
    vertices_index: IndexArray
    triangles_index: IndexArray

    def __init__(self, ndisplay: int = 2) -> None:
        self._ndisplay = ndisplay
        self.clear()

    def clear(self) -> None:
        """Resets mesh data"""
        self.vertices = np.empty((0, self.ndisplay), dtype=CoordinateDtype)  # pyrefly: ignore [bad-assignment]
        self.vertices_index = np.zeros(1, dtype=IndexDtype)
        self.triangles = np.empty((0, 3), dtype=TriangleDtype)
        self.triangles_index = np.zeros(1, dtype=IndexDtype)
        self.triangles_colors = np.empty((0, 4), dtype=ShapeColorDtype)

        self.displayed_triangles = np.empty((0, 3), dtype=TriangleDtype)
        self.displayed_triangles_to_shape_index = np.empty(0, dtype=IndexDtype)
        self.displayed_triangles_colors = np.empty(
            (0, 4), dtype=ShapeColorDtype
        )

    @property
    def ndisplay(self) -> int:
        """int: Number of displayed dimensions."""
        return self._ndisplay

    @ndisplay.setter
    def ndisplay(self, ndisplay: int) -> None:
        if self.ndisplay == ndisplay:
            return

        self._ndisplay = ndisplay
        self.clear()
