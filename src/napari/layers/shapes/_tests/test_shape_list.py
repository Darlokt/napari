import numpy as np
import numpy.testing as npt
import pytest

from napari.layers.shapes import _shape_list
from napari.layers.shapes._shape_list import ShapeList
from napari.layers.shapes._shapes_models import Path, Polygon, Rectangle
from napari.layers.shapes.shape_types import IndexDtype


@pytest.fixture
def shape_li():
    """Fixture for ShapeList."""
    shape1 = Rectangle(np.array([[0, 0], [10, 10]]))
    shape2 = Rectangle(np.array([[10, 0], [0, 10]]))
    shape3 = Rectangle(np.array([[20, 20], [30, 30]]))
    shape4 = Rectangle(np.array([[-10, -10], [0, 0]]))
    res = ShapeList()
    res.add([shape1, shape2, shape3, shape4])
    return res


@pytest.fixture
def shape_li_3d():
    """Fixture for ShapeList."""
    shape1 = Rectangle(
        np.array([[0, 0, 0], [0, 10, 0], [0, 10, 10], [0, 0, 10]])
    )
    shape2 = Rectangle(
        np.array([[1, 10, 0], [1, 10, 10], [1, 0, 10], [1, 0, 0]])
    )
    shape3 = Rectangle(
        np.array([[0, 20, 20], [0, 20, 30], [0, 30, 30], [0, 30, 20]])
    )
    shape4 = Rectangle(
        np.array([[1, -10, -10], [1, -10, 0], [1, 0, 0], [1, 0, -10]])
    )
    res = ShapeList()
    res.add([shape1, shape2, shape3, shape4])
    return res


def test_empty_shape_list():
    """Test instantiating empty ShapeList."""
    shape_list = ShapeList()
    assert len(shape_list.shapes) == 0
    assert shape_list._mesh.displayed_triangles_to_shape_index.size == 0


def test_adding_to_shape_list():
    """Test adding shapes to ShapeList."""
    np.random.seed(0)
    data = 20 * np.random.random((4, 2))
    shape = Rectangle(data)
    shape_list = ShapeList()

    shape_list.add(shape)
    assert len(shape_list.shapes) == 1
    assert shape_list.shapes[0] == shape


def test_first_batch_reuses_packed_arrays(monkeypatch):
    """Keep the freshly packed arrays, but never borrow the caller's colors."""
    packed = {}
    allocate = _shape_list._preallocate_arrays

    def record_arrays(shapes, sizes, start):
        arrays = allocate(shapes, sizes, start)
        packed.update(arrays)
        return arrays

    monkeypatch.setattr(_shape_list, '_preallocate_arrays', record_arrays)
    shapes = ShapeList()
    square = Rectangle([[0, 0], [4, 4]], z_index=1)
    path = Path([[5, 5], [6, 8]])
    colors = np.eye(2, 4, dtype=np.float32)
    shapes.add([square, path], face_color=colors, edge_color=colors)

    mesh = shapes._mesh
    assert shapes._z_index is packed['z_index']
    assert shapes._vertices is packed['vertices']
    assert mesh.vertices is packed['mesh_vertices']
    assert mesh.triangles is packed['mesh_triangles']
    assert mesh.triangles_colors is packed['mesh_triangles_colors']
    colors[:] = 0
    npt.assert_array_equal(shapes.face_color, np.eye(2, 4))
    npt.assert_array_equal(shapes.edge_color, np.eye(2, 4))
    _assert_displayed_mesh(shapes, [1, 0])

    shapes.add([Rectangle([[10, 10], [12, 12]])])
    shapes.update_edge_width(1, 2)
    _assert_displayed_mesh(shapes, [1, 2, 0])


@pytest.mark.parametrize('operation', ['append', 'edit'])
def test_compact_indices_after_growth(shape_li, operation):
    """The local triangulator's integer type needn't widen the entire mesh."""
    data = np.array([[0, 0], [1, 0], [2, 1], [1, 2], [0, 1]])
    if operation == 'append':
        polygon = Polygon(data)
        polygon._face_triangles = polygon._face_triangles.astype(np.uint32)
        polygon._edge_triangles = polygon._edge_triangles.astype(np.int64)
        shape_li.add(polygon)
    else:
        shape_li.edit(1, data, new_type=Polygon)

    mesh = shape_li._mesh
    assert mesh.triangles.dtype == np.int32
    assert mesh.vertices_index.dtype == np.int32
    assert mesh.triangles_index.dtype == np.int32
    assert shape_li._vertices_index.dtype == np.int32
    _assert_displayed_mesh(shape_li, list(range(len(shape_li.shapes))))


@pytest.mark.parametrize('to_path', [True, False])
def test_independent_mesh_growth(to_path):
    """A path can need more triangles but fewer vertices than a polygon."""
    angles = 2 * np.pi * np.arange(8) / 8
    data = np.column_stack((np.cos(angles), np.sin(angles)))
    original = Polygon(data[:5]) if to_path else Path(data)
    shapes = ShapeList([original, Rectangle([[10, 10], [11, 11]])])
    if to_path:
        shapes.edit(0, data, new_type=Path)
    else:
        shapes.edit(0, data[:5], new_type=Polygon)
    _assert_displayed_mesh(shapes, [0, 1])


def test_batch_indices_at_int32_limit():
    """Pack a small batch at a large offset without allocating a huge mesh."""
    limit = int(np.iinfo(np.int32).max)
    rect = Rectangle([[0, 0], [1, 1]])
    rect._face_triangles = rect._face_triangles.astype(np.int32)
    rect._edge_triangles = rect._edge_triangles.astype(np.uint32)
    sizes = _shape_list._calculate_array_sizes([rect])
    start = _shape_list._BatchStart(
        vertices=limit - len(rect.data_displayed),
        mesh_vertices=limit - 1,
        triangles=limit,
    )
    arrays = _shape_list._preallocate_arrays([rect], sizes, start)
    colors = np.ones((1, 4), dtype=np.float32)
    _shape_list._fill_arrays(start, [rect], colors, colors, arrays)
    assert arrays['vertices_index'].dtype == np.int32
    assert arrays['vertices_index'][0] == limit
    assert arrays['mesh_vertices_index'][0] == limit - 1 + rect.vertices_count
    assert arrays['mesh_triangles_index'][0] == limit + rect.triangles_count
    local = ShapeList([rect])._mesh.triangles.astype(np.int64)
    npt.assert_array_equal(
        arrays['mesh_triangles'], local + start.mesh_vertices, strict=True
    )


@pytest.mark.parametrize('operation', ['append', 'batch', 'edit'])
def test_promote_mesh_indices(shape_li, monkeypatch, operation):
    """Promote only the indices whose ranges grew past the limit."""
    mesh = shape_li._mesh
    limit = len(shape_li._vertices if operation == 'edit' else mesh.vertices)
    monkeypatch.setattr(_shape_list, '_INT32_MAX', limit)
    rect = Rectangle([[1, 1], [3, 3]])
    if operation == 'edit':
        shape_li.edit(
            1, [[0, 0], [1, 0], [2, 1], [1, 2], [0, 1]], new_type=Polygon
        )
    elif operation == 'batch':
        shape_li.add([rect])
    else:
        shape_li.add(rect, edge_color=shape_li.edge_color[0])
    assert mesh.triangles.dtype == np.int64
    assert mesh.vertices_index.dtype == np.int64
    expected = np.int64 if operation == 'edit' else np.int32
    assert shape_li._vertices_index.dtype == expected
    assert shape_li._slice_metadata.vertex_counts.dtype == expected
    assert (
        shape_li._slice_metadata.triangle_counts.dtype
        == mesh.triangles_index.dtype
    )
    _assert_displayed_mesh(shape_li, list(range(len(shape_li.shapes))))
    shape_li.remove(0)
    _assert_displayed_mesh(shape_li, list(range(len(shape_li.shapes))))


def test_repacking_after_clear():
    """An empty destination can still affect dtype promotion."""
    square = Rectangle([[0, 0], [4, 4]])
    shapes = ShapeList([square])
    shapes.remove_all()
    dtype = shapes._vertices.dtype
    shapes.add([square])
    assert shapes._vertices.dtype == dtype
    _assert_displayed_mesh(shapes, [0])


def test_reset_bounding_box_rotation():
    """Test if rotating shape resets bounding box."""
    shape = Rectangle(np.array([[0, 0], [10, 10]]))
    shape_list = ShapeList()
    shape_list.add(shape)
    npt.assert_array_almost_equal(
        shape_list._bounding_boxes, np.array([[[-0.5, -0.5]], [[10.5, 10.5]]])
    )
    shape_list.rotate(0, 45, (5, 5))
    p = 5 * np.sqrt(2) + 0.5
    npt.assert_array_almost_equal(
        shape.bounding_box, np.array([[5 - p, 5 - p], [5 + p, 5 + p]])
    )
    npt.assert_array_almost_equal(
        shape_list._bounding_boxes, shape.bounding_box[:, np.newaxis, :]
    )


def test_reset_bounding_box_shift():
    """Test if shifting shape resets bounding box."""
    shape = Rectangle(np.array([[0, 0], [10, 10]]))
    shape_list = ShapeList()
    shape_list.add(shape)
    npt.assert_array_almost_equal(
        shape_list._bounding_boxes, shape.bounding_box[:, np.newaxis, :]
    )
    shape_list.shift(0, np.array([5, 5]))
    npt.assert_array_almost_equal(
        shape.bounding_box, np.array([[4.5, 4.5], [15.5, 15.5]])
    )
    npt.assert_array_almost_equal(
        shape_list._bounding_boxes, shape.bounding_box[:, np.newaxis, :]
    )


def test_reset_bounding_box_scale():
    """Test if scaling shape resets the bounding box."""
    shape = Rectangle(np.array([[0, 0], [10, 10]]))
    shape_list = ShapeList()
    shape_list.add(shape)
    npt.assert_array_almost_equal(
        shape_list._bounding_boxes, shape.bounding_box[:, np.newaxis, :]
    )
    shape_list.scale(0, 2, (5, 5))
    npt.assert_array_almost_equal(
        shape.bounding_box, np.array([[-5.5, -5.5], [15.5, 15.5]])
    )
    npt.assert_array_almost_equal(
        shape_list._bounding_boxes, shape.bounding_box[:, np.newaxis, :]
    )


def test_pick_bounds_after_edits():
    """Keep unpadded data bounds and padded pick bounds in sync."""
    square = np.array([[0, 0, 0], [0, 0, 4], [0, 4, 4], [0, 4, 0]])
    shapes = ShapeList([Polygon(square), Polygon(square + [1, 0, 10])])
    shapes.slice_key = (0,)
    assert shapes.inside((2, 3)) == 0
    bounds = shapes._bounds

    shapes.edit(0, square[[0, 2, 3]])
    assert shapes.inside((1, 3)) is None
    shapes.update_edge_width(0, 4)
    assert shapes.inside((2, -1.5)) == 0
    npt.assert_array_equal(bounds.data[0], [[0, 0, 0], [0, 4, 4]])
    npt.assert_array_equal(shapes._bounding_boxes, [[[-2, -2]], [[6, 6]]])

    # Grow a shape on another plane before navigating to it.
    pentagon = np.array(
        [[1, 2, 20], [1, 2, 24], [1, 4, 25], [1, 6, 24], [1, 6, 20]]
    )
    shapes.edit(1, pentagon)
    shapes.update_edge_width(1, 1.5)
    shapes.slice_key = (1,)
    assert shapes._bounds is bounds
    assert shapes.inside((4, 22)) == 1
    assert shapes.inside((2, 12)) is None
    assert shapes.shapes_in_box(np.array([[0, 19], [7, 26]])) == [1]

    shapes.update_dims_order((0, 2, 1))
    assert shapes.inside((22, 4)) == 1
    npt.assert_array_equal(
        shapes._bounding_boxes, shapes.shapes[1].bounding_box[:, None]
    )


def test_pick_bounds_with_different_displayed_axes():
    square = np.array([[0, 1, 10], [0, 1, 14], [0, 5, 14], [0, 5, 10]])
    shapes = ShapeList(
        [Rectangle(square), Rectangle(square, dims_order=(0, 2, 1))]
    )
    shapes.slice_key = (0,)
    assert shapes.inside((3, 12)) == 0
    assert shapes.inside((12, 3)) == 1


def test_shape_list_outline():
    """Test ShapeList outline method."""
    np.random.seed(0)
    data = 20 * np.random.random((4, 2))
    shape = Rectangle(data)
    shape_list = ShapeList()

    shape_list.add(shape)

    # Check passing an int
    outline_by_index = shape_list.outline(0)
    assert isinstance(outline_by_index, tuple)

    # Check passing a list
    outline_by_index_list = shape_list.outline([0])
    assert isinstance(outline_by_index_list, tuple)

    # Check return value for `int` and `list` are the same
    for value_by_idx, value_by_idx_list in zip(
        outline_by_index, outline_by_index_list, strict=False
    ):
        assert np.array_equal(value_by_idx, value_by_idx_list)

    # Check passing a `numpy.int_` (`numpy.int32/64` depending on platform)
    outline_by_index_np = shape_list.outline(np.int_(0))
    assert isinstance(outline_by_index_np, tuple)

    # Check return value for `int` and `numpy.int_` are the same
    for value_by_idx, value_by_idx_np in zip(
        outline_by_index, outline_by_index_np, strict=False
    ):
        assert np.array_equal(value_by_idx, value_by_idx_np)


def test_shape_list_outline_two_shapes():
    shape1 = Polygon([[0, 0], [0, 10], [10, 10], [10, 0]])
    shape2 = Polygon([[20, 20], [20, 30], [30, 30], [30, 20]])
    shape_list = ShapeList()
    shape_list.add([shape1, shape2])

    # check if the outline contains triangle with vertex of number 16

    triangles = shape_list.outline([0, 1])[2]
    assert np.any(triangles == 16)


def test_path_outlines_after_edits():
    """Selection outlines should still match the drawn edges after edits."""
    data = np.array([[0, 0], [0, 4], [4, 4], [4, 8]])
    shapes = ShapeList([Path(data[:2]), Path(data + 10)])
    shapes.add(Path(data + 20))
    shapes.edit(0, data)
    shapes.remove(1)
    shapes.shift(1, np.array([1, 2]))

    centers, offsets, triangles = shapes.outline([0, 1])
    mesh = shapes._mesh
    for width in (2, 0.5):
        shapes.update_edge_width(0, width)
        shapes.update_edge_width(1, width)
        npt.assert_allclose(
            mesh.vertices[mesh.displayed_triangles],
            (centers + width * offsets)[triangles],
            rtol=1e-6,
        )


def test_nD_shapes():
    """Test adding shapes to ShapeList."""
    np.random.seed(0)
    shape_list = ShapeList()
    data = 20 * np.random.random((6, 3))
    data[:, 0] = 0
    shape_a = Polygon(data)
    shape_list.add(shape_a)

    data = 20 * np.random.random((6, 3))
    data[:, 0] = 1
    shape_b = Path(data)
    shape_list.add(shape_b)

    assert len(shape_list.shapes) == 2
    assert shape_list.shapes[0] == shape_a
    assert shape_list.shapes[1] == shape_b

    assert shape_list._vertices.shape[1] == 2
    assert shape_list._mesh.vertices.shape[1] == 2

    shape_list.ndisplay = 3
    assert shape_list._vertices.shape[1] == 3
    assert shape_list._mesh.vertices.shape[1] == 3


@pytest.mark.parametrize('attribute', ['edge', 'face'])
def test_bad_color_array(attribute):
    """Test adding shapes to ShapeList."""
    np.random.seed(0)
    data = 20 * np.random.random((4, 2))
    shape = Rectangle(data)
    shape_list = ShapeList()

    shape_list.add(shape)

    # test setting color with a color array of the wrong shape
    bad_color_array = np.array([[0, 0, 0, 1], [1, 1, 1, 1]])
    with pytest.raises(ValueError, match='must have shape'):
        setattr(shape_list, f'{attribute}_color', bad_color_array)


def test_inside():
    shape1 = Polygon(np.array([[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]]))
    shape2 = Polygon(np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]))
    shape3 = Polygon(np.array([[2, 0, 0], [2, 1, 0], [2, 1, 1], [2, 0, 1]]))

    shape_list = ShapeList()
    shape_list.add([shape1, shape2, shape3])
    shape_list.slice_key = (1,)
    assert shape_list.inside((0.5, 0.5)) == 1


@pytest.mark.parametrize(
    ('slice_key', 'expected'),
    [
        ((0.9,), 1),  # within half a slice of shape2: drawn, so pickable
        ((0.5,), None),  # half way between shape1 and shape2: neither is drawn
        ((1.5,), None),
    ],
)
def test_inside_with_fractional_slice_key(slice_key, expected):
    """A planar shape is pickable exactly when `_update_displayed` draws it."""
    shape_list = ShapeList()
    shape_list.add(
        [
            Polygon(np.array([[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]])),
            Polygon(np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]])),
        ]
    )
    shape_list.slice_key = slice_key

    npt.assert_array_equal(
        shape_list._visible_shapes_indices,
        np.flatnonzero(shape_list._displayed),
    )
    assert shape_list.inside((0.5, 0.5)) == expected


def test_visible_shapes_spanning_slices_are_not_widened():
    """A spanning shape covers its own slices, not half of the next one."""
    shape_list = ShapeList()
    shape_list.add(
        Polygon(np.array([[0, 0, 0], [0, 1, 0], [1, 1, 1], [1, 0, 1]]))
    )

    shape_list.slice_key = (-0.4,)
    assert not shape_list._visible_shapes_indices.size

    shape_list.slice_key = (1,)
    npt.assert_array_equal(shape_list._visible_shapes_indices, [0])
    assert not shape_list._displayed.any()


def test_visible_shapes_4d():
    """Test picking with 4D data like those from OME-Zarr/OMERO."""
    shape1 = Polygon(
        np.array(
            [
                [0, 0, 10, 10],
                [0, 0, 10, 50],
                [0, 0, 50, 50],
                [0, 0, 50, 10],
            ]
        )
    )
    shape2 = Polygon(
        np.array(
            [
                [0, 1, 10, 10],
                [0, 1, 10, 50],
                [0, 1, 50, 50],
                [0, 1, 50, 10],
            ]
        )
    )
    shape3 = Polygon(
        np.array(
            [
                [0, 0, 10, 10],
                [0, 0, 10, 50],
                [0, 1, 50, 50],
                [0, 1, 50, 10],
            ]
        )
    )

    shape_list = ShapeList()
    # set slice_key first to avoid empty array broadcasting error
    shape_list.slice_key = np.array([0, 0])
    shape_list.add([shape1, shape2, shape3])

    # at (0,0) - should show shape1 and shape3
    shape_list.slice_key = np.array([0, 0])
    npt.assert_array_equal(shape_list._visible_shapes_indices, [0, 2])

    # at (0,1) - should show shape2 and shape3
    shape_list.slice_key = np.array([0, 1])
    npt.assert_array_equal(shape_list._visible_shapes_indices, [1, 2])
    _assert_displayed_mesh(shape_list, [1])

    # Swap the hidden axes, then expose one of them in 3D.
    with shape_list.batched_updates():
        shape_list.update_dims_order((1, 0, 2, 3))
        shape_list.slice_key = (1, 0)
    _assert_displayed_mesh(shape_list, [1])
    with shape_list.batched_updates():
        shape_list.ndisplay = 3
        shape_list.slice_key = (0,)
    _assert_displayed_mesh(shape_list, [0])


def test_remove_shape(shape_li):
    """Test removing shapes from ShapeList."""
    initial_length = len(shape_li.shapes)
    assert initial_length == 4
    assert shape_li._vertices_index.shape[0] == 5

    # Remove a shape by index
    shape_li.remove(1)
    assert len(shape_li.shapes) == initial_length - 1
    assert shape_li._vertices_index.shape[0] == 4


def test_edit_shape_simple(shape_li):
    """Test editing shapes in ShapeList."""
    initial_shape = shape_li.shapes[0]
    assert isinstance(initial_shape, Rectangle)

    # Edit the first shape
    shape_li.edit(1, np.array([[5, 5], [15, 15]]))

    # Check if the shape has been updated
    assert len(shape_li.shapes) == 4
    npt.assert_array_equal(
        shape_li.shapes[1].data,
        np.array([[5.0, 5.0], [15.0, 5.0], [15.0, 15.0], [5.0, 15.0]]),
    )


def test_edit_shape_triangle(shape_li):
    """Test editing a shape to a triangle in ShapeList."""
    initial_shape = shape_li.shapes[0]
    assert isinstance(initial_shape, Rectangle)

    # Edit the first shape to a triangle
    shape_li.edit(1, np.array([[5, 5], [15, 5], [10, 15]]), new_type=Polygon)

    # Check if the shape has been updated
    assert len(shape_li.shapes) == 4
    npt.assert_array_equal(
        shape_li.shapes[1].data,
        np.array([[5.0, 5.0], [15.0, 5.0], [10.0, 15.0]]),
    )

    assert shape_li._mesh.triangles.shape[0] == 40


def test_edit_shape_pentagon(shape_li):
    """Test editing a shape to a polygon in ShapeList."""
    initial_shape = shape_li.shapes[0]
    assert isinstance(initial_shape, Rectangle)

    # Edit the first shape to a polygon
    shape_li.edit(
        1,
        np.array([[0, 0], [10, 0], [10, 10], [8, 15], [0, 10]]),
        new_type=Polygon,
    )

    # Check if the shape has been updated
    assert len(shape_li.shapes) == 4
    npt.assert_array_equal(
        shape_li.shapes[1].data,
        np.array([[0, 0], [10, 0], [10, 10], [8, 15], [0, 10]]),
    )
    assert shape_li._mesh.triangles.shape[0] == 43


@pytest.mark.parametrize(
    'new_color',
    [
        np.array([1, 0, 0, 1]),
        np.array([[1, 0, 0, 1]]),
        np.array([[1, 0, 0, 1]] * 4),
    ],
)
def test_update_face_color(shape_li, new_color):
    """Test updating face color of shapes in ShapeList."""
    # Initial face color
    initial_edge_color = shape_li.edge_color
    assert initial_edge_color.shape == (4, 4)

    # Update face color
    expected_color = np.array([[1, 0, 0, 1]] * 4)  # Red color
    shape_li.update_face_colors(range(4), new_color)

    # Check if the face color has been updated
    npt.assert_array_equal(shape_li.face_color, expected_color)
    assert (
        np.count_nonzero(
            np.all(
                shape_li._mesh.displayed_triangles_colors == expected_color[0],
                axis=1,
            )
        )
        == 8
    )

    # Check if the edge color remains unchanged
    assert np.all(shape_li.edge_color == initial_edge_color)


@pytest.mark.parametrize(
    'new_color',
    [
        np.array([1, 0, 0, 1]),
        np.array([[1, 0, 0, 1]]),
        np.array([[1, 0, 0, 1]] * 4),
    ],
)
def test_update_edge_color(shape_li, new_color):
    """Test updating edge color of shapes in ShapeList."""
    # Initial edge color
    initial_face_color = shape_li.face_color
    assert initial_face_color.shape == (4, 4)

    # Update edge color
    expected_color = np.array([[1, 0, 0, 1]] * 4)
    shape_li.update_edge_colors(range(4), new_color)
    # Check if the edge color has been updated
    npt.assert_array_equal(shape_li.edge_color, expected_color)
    assert (
        np.count_nonzero(
            np.all(
                shape_li._mesh.displayed_triangles_colors == expected_color[0],
                axis=1,
            )
        )
        == 32
    )

    # Check if the face color remains unchanged
    assert np.all(shape_li.face_color == initial_face_color)


def test_multi_layer_data(shape_li_3d):
    shape_li_3d.slice_key = (1,)
    assert shape_li_3d._mesh.displayed_triangles_colors.shape[0] == 20


def _assert_displayed_mesh(shape_list, draw_order):
    """Compare the displayed mesh with each shape's own triangulation."""
    mesh = shape_list._mesh
    visible = sorted(draw_order)
    mask = np.zeros(len(shape_list.shapes), dtype=bool)
    mask[visible] = True
    npt.assert_array_equal(shape_list._displayed, mask, strict=True)
    shapes = [shape_list.shapes[i] for i in draw_order]
    corners = np.concatenate([s._all_triangles() for s in shapes])
    # Packed vertices may have been stored as float32 before a reallocation.
    npt.assert_allclose(
        mesh.vertices[mesh.displayed_triangles], corners, rtol=1e-6
    )
    npt.assert_array_equal(
        mesh.displayed_triangles_to_shape_index,
        np.repeat(
            np.array(draw_order, dtype=IndexDtype),
            [s.triangles_count for s in shapes],
        ),
        strict=True,
    )
    colors = []
    for i in draw_order:
        shape = shape_list.shapes[i]
        colors.extend([shape_list.face_color[i]] * shape.face_triangles_count)
        colors.extend([shape_list.edge_color[i]] * shape.edge_triangles_count)
    npt.assert_array_equal(mesh.displayed_triangles_colors, colors)
    assert mesh.displayed_triangles.dtype == mesh.triangles.dtype
    assert mesh.displayed_triangles_colors.dtype == mesh.triangles_colors.dtype

    # Editing handles always follow layer order.
    vertices = [shape_list.shapes[i].data_displayed for i in visible]
    npt.assert_array_equal(
        shape_list.displayed_vertices, np.concatenate(vertices)
    )
    assert shape_list.displayed_vertices.dtype == shape_list._vertices.dtype
    npt.assert_array_equal(
        shape_list.displayed_vertices_to_shape_num,
        np.repeat(
            np.array(visible, dtype=IndexDtype), [len(v) for v in vertices]
        ),
        strict=True,
    )


@pytest.mark.parametrize(('plane', 'order'), [(0, [2, 0]), (1, [1, 3])])
def test_displayed_mesh_in_slice(shape_li_3d, plane, order):
    """Draw in z order on plane 0 and break ties in layer order on plane 1."""
    shape_li_3d.face_color = np.eye(4)
    shape_li_3d.edge_color = 1 - np.eye(4)
    shape_li_3d.update_z_indices(range(4), [2, 0, -1, 0])
    shape_li_3d.slice_key = (plane,)
    _assert_displayed_mesh(shape_li_3d, order)


@pytest.mark.parametrize('attribute', ['face_color', 'edge_color'])
def test_replace_colors_from_reversed_view(shape_li_3d, attribute):
    """Read the entire input before overwriting colors in the same array."""
    shapes = shape_li_3d
    shapes.slice_key = (0,)
    colors = np.eye(4, dtype=np.float32)
    setattr(shapes, attribute, colors)
    stored = getattr(shapes, attribute)
    setattr(shapes, attribute, stored[::-1])
    npt.assert_array_equal(stored, colors[::-1])
    _assert_displayed_mesh(shapes, [0, 2])
    shapes.slice_key = (1,)
    _assert_displayed_mesh(shapes, [1, 3])


def test_replace_colors_after_edits(shape_li):
    """Color live face and edge rows, skipping padding and empty faces."""
    shapes = shape_li
    shapes.edit(1, np.array([[0, 0], [1, 0], [0, 1]]), new_type=Polygon)
    shapes.edit(2, np.array([[2, 0], [2, 1]]), new_type=Path)
    shapes.update_z_indices(range(4), [3, 0, 2, 1])
    mesh = shapes._mesh
    start = mesh.triangles_index[1] + shapes.shapes[1].triangles_count
    padding = slice(start, mesh.triangles_index[2])
    assert mesh.triangles_colors[padding].size > 0
    mesh.triangles_colors[padding] = -1

    faces = np.eye(4, dtype=np.float32)
    edges = 1 - faces
    with shapes.batched_updates():
        shapes.face_color = faces
        shapes.edge_color = edges
    npt.assert_array_equal(shapes.face_color, faces)
    npt.assert_array_equal(shapes.edge_color, edges)
    npt.assert_array_equal(mesh.triangles_colors[padding], -1)
    _assert_displayed_mesh(shapes, [1, 3, 2, 0])


def test_empty_slice_clears_displayed_geometry(shape_li_3d):
    shape_li_3d.slice_key = (0,)
    shape_li_3d.slice_key = (0.5,)
    mesh = shape_li_3d._mesh
    assert mesh.displayed_triangles.shape == (0, 3)
    assert mesh.displayed_triangles_colors.shape == (0, 4)
    assert mesh.displayed_triangles_to_shape_index.size == 0
    assert shape_li_3d.displayed_vertices.shape == (0, 2)
    assert shape_li_3d.displayed_vertices_to_shape_num.size == 0


def test_displayed_mesh_after_shrink(shape_li):
    """Unused triangle and vertex slots between visible shapes are skipped."""
    shape_li.edit(1, np.array([[5, 5], [15, 5], [10, 15]]), new_type=Polygon)
    _assert_displayed_mesh(shape_li, [0, 1, 2, 3])

    shape_li.update_z_indices(range(4), [3, 0, 2, 1])
    _assert_displayed_mesh(shape_li, [1, 3, 2, 0])


def test_slice_metadata_after_edit(shape_li_3d):
    shapes = shape_li_3d
    shapes.slice_key = (-0.4,)
    shapes.update_z_index(1, 1)
    metadata = shapes._slice_metadata
    _assert_displayed_mesh(shapes, [0, 2])

    # Move a hidden rectangle into view, leaving padding before shape 2.
    triangle = np.array([[0.2, 2, 2], [0.2, 2, 4], [0.2, 4, 2]])
    shapes.edit(1, triangle, new_type=Polygon)
    _assert_displayed_mesh(shapes, [0, 2, 1])
    assert shapes.inside((2.5, 2.5)) == 1

    # Grow past the original allocation and move back to the other plane.
    pentagon = np.array(
        [[1, 2, 2], [1, 2, 4], [1, 3, 5], [1, 4, 4], [1, 4, 2]]
    )
    shapes.edit(1, pentagon)
    _assert_displayed_mesh(shapes, [0, 2])
    assert shapes.inside((2.5, 2.5)) == 0
    shapes.slice_key = (1,)
    _assert_displayed_mesh(shapes, [3, 1])
    assert shapes._slice_metadata is metadata


def test_slice_metadata_after_structural_changes(shape_li_3d):
    shapes = shape_li_3d
    shapes.slice_key = (1,)
    first, second = shapes.shapes[:2]
    shapes.add(Rectangle(second.data + [0, 20, 20]))
    _assert_displayed_mesh(shapes, [1, 3, 4])
    shapes.remove_multiple([4, 0])
    _assert_displayed_mesh(shapes, [0, 2])
    npt.assert_array_equal(shapes._visible_shapes_indices, [0, 2])
    shapes.remove_all()
    assert not shapes._displayed.size
    assert not shapes._visible_shapes_indices.size
    shapes.add([second, first])
    _assert_displayed_mesh(shapes, [0])
    shapes.slice_key = (0,)
    _assert_displayed_mesh(shapes, [1])


def test_edit_changes_hidden_dimensions():
    square = np.array([[0, 0], [0, 2], [2, 2], [2, 0]])
    shapes = ShapeList([Rectangle(square)])
    with shapes.batched_updates():
        shapes.edit(0, np.column_stack((np.ones(4), square)))
        shapes.slice_key = (0,)
    assert not shapes._displayed.any()
    shapes.slice_key = (1,)
    _assert_displayed_mesh(shapes, [0])


def test_inside_3d_with_reversed_z_order():
    square = np.array([[0, 0, 0], [0, 2, 0], [0, 2, 2], [0, 0, 2]])
    shape_list = ShapeList(
        [
            Polygon(square, ndisplay=3, z_index=1),
            Polygon(square + [0, 4, 0], ndisplay=3, z_index=0),
        ],
        ndisplay=3,
    )
    for i, y in enumerate([1, 5]):
        owner, point = shape_list._inside_3d(
            np.array([-3.0, y, 0.75]), np.array([1.0, 0, 0])
        )
        assert owner == i
        npt.assert_allclose(point, [0, y, 0.75], atol=1e-6)


LAYER_COUNT = 16


@pytest.fixture
def multi_z_rectangles() -> list[Rectangle]:
    width = 6
    edge = width - 2
    return [  # create 256 boxes in a grid
        Rectangle(
            np.array(
                [
                    [z, y * width, x * width],
                    [z, y * width + edge, x * width],
                    [z, y * width + edge, x * width + edge],
                    [z, y * width, x * width + edge],
                ]
            )
        )
        for x in range(4)
        for y in range(4)
        for z in range(LAYER_COUNT)
    ]


@pytest.fixture
def simple_rectangle():
    return Rectangle([(0, 0), (6, 0), (6, 6), (0, 6)])


@pytest.fixture
def triangles_slice(simple_rectangle):
    triang = np.concatenate(
        [
            simple_rectangle._face_triangles,
            simple_rectangle._edge_triangles
            + simple_rectangle.face_vertices_count,
        ]
    )

    return np.concatenate(
        [
            triang + i * simple_rectangle.vertices_count
            for i in range(0, 16 * LAYER_COUNT, LAYER_COUNT)
        ]
    )


@pytest.mark.parametrize('slice_', list(range(LAYER_COUNT)))
def test_proper_shape_position(
    multi_z_rectangles, slice_, triangles_slice, simple_rectangle
):
    sl = ShapeList(multi_z_rectangles)
    sl.ndisplay = 2
    sl.slice_key = (slice_,)
    assert sl._mesh.displayed_triangles_colors.shape[0] == 160
    npt.assert_array_equal(
        sl._mesh.displayed_triangles,
        triangles_slice + slice_ * simple_rectangle.vertices_count,
    )


def _four_rectangles():
    return ShapeList(
        [
            Rectangle(np.array([[0, 0], [10, 10]])),
            Rectangle(np.array([[10, 0], [0, 10]])),
            Rectangle(np.array([[20, 20], [30, 30]])),
            Rectangle(np.array([[-10, -10], [0, 0]])),
        ]
    )


def _z_state(shape_list):
    return (
        shape_list._z_index.copy(),
        shape_list._z_order.copy(),
        shape_list._mesh.displayed_triangles_to_shape_index.copy(),
        shape_list._mesh.displayed_triangles.copy(),
        shape_list._mesh.displayed_triangles_colors.copy(),
    )


def test_update_z_indices_matches_per_shape_loop():
    """Bulk update must be indistinguishable from updating one shape at a time."""
    one_by_one = _four_rectangles()
    bulk = _four_rectangles()
    new_z = [3, 1, 2, 0]

    for i, z in enumerate(new_z):
        one_by_one.update_z_index(i, z)
    bulk.update_z_indices(range(4), new_z)

    for expected, actual in zip(
        _z_state(one_by_one), _z_state(bulk), strict=True
    ):
        npt.assert_array_equal(expected, actual)


@pytest.mark.parametrize('z_index', [2, np.int32(2), np.int64(2)])
def test_update_z_indices_broadcasts_scalar(z_index):
    """A scalar z index applies to every listed shape.

    `move_to_front`/`move_to_back` pass a numpy integer, not a builtin int, so
    the broadcast check must accept both.
    """
    shape_list = _four_rectangles()
    shape_list.update_z_indices([0, 2], z_index)

    npt.assert_array_equal(shape_list._z_index, [2, 0, 2, 0])
    assert [s.z_index for s in shape_list.shapes] == [2, 0, 2, 0]


def test_update_z_indices_length_mismatch():
    """A short z index sequence is an error, not a silent partial update."""
    shape_list = _four_rectangles()
    with pytest.raises(ValueError, match='shorter'):
        shape_list.update_z_indices(range(4), [1, 2])


@pytest.mark.parametrize('seed', range(8))
def test_z_order_consistent_after_transform(seed):
    """Changes to edge triangulation preserve the displayed shape order."""
    rng = np.random.default_rng(seed)
    shape_list = ShapeList()
    shape_list.add(
        [Polygon(rng.uniform(0, 20, (7, 2)) + 50 * i) for i in range(3)]
    )
    shape_list.update_z_indices(range(3), [2, 0, 1])

    for _ in range(5):
        matrix = rng.uniform(-3, 3, (2, 2))
        if abs(np.linalg.det(matrix)) < 0.1:
            continue
        shape_list.transform(0, matrix)
        shape_list.scale(1, 1.5, center=(0, 0))

        _assert_displayed_mesh(shape_list, [1, 2, 0])
