from unittest.mock import patch

import numpy as np
import pytest
from vispy.geometry import create_cube

from napari._tests.utils import skip_local_popups
from napari._vispy.layers.surface import VispySurfaceLayer
from napari._vispy.utils.qt_font import FontInfo
from napari.components.dims import Dims
from napari.layers import Surface


@pytest.fixture
def cube_layer():
    vertices, faces, _ = create_cube()
    return Surface((vertices['position'] * 100, faces))


@pytest.mark.parametrize('opacity', [0, 0.3, 0.7, 1])
def test_VispySurfaceLayer(cube_layer, opacity):
    cube_layer.opacity = opacity
    visual = VispySurfaceLayer(cube_layer, font_info=FontInfo())
    assert visual.node.opacity == opacity


def test_shading(cube_layer):
    cube_layer._slice_dims(Dims(ndim=3, ndisplay=3))
    cube_layer.shading = 'flat'
    visual = VispySurfaceLayer(cube_layer, font_info=FontInfo())
    assert visual.node.shading_filter.attached
    assert visual.node.shading_filter.shading == 'flat'
    cube_layer.shading = 'smooth'
    assert visual.node.shading_filter.shading == 'smooth'


@pytest.mark.parametrize('ndisplay', [2, 3])
def test_surface_scalar_frames_reuse_mesh(ndisplay):
    vertices = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    faces = np.array([[0, 1, 2]])
    values = np.arange(6).reshape(2, 3)
    layer = Surface((vertices, faces, values), shading='smooth')
    dims = Dims(ndim=4, ndisplay=ndisplay)
    layer._slice_dims(dims)
    visual = VispySurfaceLayer(layer, font_info=FontInfo())
    mesh = visual.node.mesh_data
    positions = mesh.get_vertices(indexed='faces')
    normals = mesh.get_vertex_normals(indexed='faces')
    old_values = mesh.get_vertex_values(indexed='faces')

    dims.set_current_step(0, 1)
    with patch.object(
        visual.node, 'mesh_data_changed', wraps=visual.node.mesh_data_changed
    ) as changed:
        layer._slice_dims(dims)
    changed.assert_called_once_with()

    assert visual.node.mesh_data is mesh
    assert mesh.get_vertices(indexed='faces') is positions
    assert mesh.get_vertex_normals(indexed='faces') is normals
    np.testing.assert_array_equal(old_values, values[0, faces[:, ::-1]])
    np.testing.assert_array_equal(
        mesh.get_vertex_values(indexed='faces'), values[1, faces[:, ::-1]]
    )


def test_surface_in_place_edits_rebuild_mesh(cube_layer):
    cube_layer._slice_dims(Dims(ndim=3, ndisplay=3))
    visual = VispySurfaceLayer(cube_layer, font_info=FontInfo())
    mesh = visual.node.mesh_data
    mesh.get_vertices(indexed='faces')
    mesh.get_vertex_normals(indexed='faces')

    cube_layer.faces[:] = cube_layer.faces[::-1]
    cube_layer.refresh()
    assert visual.node.mesh_data is not mesh
    mesh = visual.node.mesh_data
    np.testing.assert_array_equal(mesh.get_faces(), cube_layer.faces[:, ::-1])

    cube_layer.vertices[0, 0] += 1
    cube_layer.refresh()
    assert visual.node.mesh_data is not mesh
    np.testing.assert_array_equal(
        visual.node.mesh_data.get_vertices(), cube_layer.vertices[:, ::-1]
    )


def test_surface_replacement_and_empty_mesh(cube_layer):
    cube_layer._slice_dims(Dims(ndim=3, ndisplay=3))
    visual = VispySurfaceLayer(cube_layer, font_info=FontInfo())
    mesh = visual.node.mesh_data
    faces = cube_layer.faces.copy()
    cube_layer.faces = faces
    assert visual.node.mesh_data is not mesh
    mesh = visual.node.mesh_data
    cube_layer.vertices = cube_layer.vertices.copy()
    assert visual.node.mesh_data is not mesh

    cube_layer.faces = faces[:0]
    assert visual.node.mesh_data.is_empty()
    cube_layer.faces = faces
    np.testing.assert_array_equal(
        visual.node.mesh_data.get_faces(), faces[:, ::-1]
    )


def test_surface_projection_rebuilds_mesh():
    # Swapping X and Y leaves the numerical coordinates unchanged.
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 1]])
    layer = Surface((vertices, np.array([[0, 1, 2]])))
    layer._slice_dims(Dims(ndim=3, ndisplay=3))
    visual = VispySurfaceLayer(layer, font_info=FontInfo())
    mesh = visual.node.mesh_data
    layer._slice_dims(Dims(ndim=3, ndisplay=3, order=(0, 2, 1)))
    assert visual.node.mesh_data is not mesh


@pytest.mark.parametrize(
    ('attribute', 'value'),
    [
        ('shading', 'smooth'),
        ('gamma', 0.5),
        ('contrast_limits', (0, 2)),
        ('colormap', 'viridis'),
    ],
)
def test_surface_material_change_rebuilds_mesh(cube_layer, attribute, value):
    cube_layer._slice_dims(Dims(ndim=3, ndisplay=3))
    visual = VispySurfaceLayer(cube_layer, font_info=FontInfo())
    mesh = visual.node.mesh_data
    setattr(cube_layer, attribute, value)
    cube_layer.refresh()
    assert visual.node.mesh_data is not mesh


@pytest.mark.parametrize('source', ['colors', 'uv', 'texture'])
def test_surface_reuse_requires_scalar_colors(cube_layer, source):
    cube_layer._slice_dims(Dims(ndim=3, ndisplay=3))
    visual = VispySurfaceLayer(cube_layer, font_info=FontInfo())
    if source == 'colors':
        cube_layer.vertex_colors = np.ones((len(cube_layer.vertices), 4))
    else:
        cube_layer.texcoords = create_cube()[0]['texcoord']
        if source == 'texture':
            cube_layer.texture = np.ones((8, 8, 3), dtype=np.float32)

    mesh = visual.node.mesh_data
    cube_layer.vertex_values = np.arange(len(cube_layer.vertices))
    assert visual.node.mesh_data is not mesh


@pytest.mark.parametrize(
    'texture_shape',
    [
        (32, 32),
        (32, 32, 1),
        (32, 32, 3),
        (32, 32, 4),
    ],
    ids=('2D', '1Ch', 'RGB', 'RGBA'),
)
def test_add_texture(cube_layer, texture_shape):
    np.random.seed(0)
    visual = VispySurfaceLayer(cube_layer, font_info=FontInfo())
    assert visual._texture_filter is None

    texture = np.random.random(texture_shape).astype(np.float32)
    cube_layer.texture = texture
    # no texture filter initially
    assert visual._texture_filter is None

    # the texture filter is created when texture + texcoords are added
    texcoords = create_cube()[0]['texcoord']
    cube_layer.texcoords = texcoords
    assert visual._texture_filter.attached
    assert visual._texture_filter.enabled

    # texture is flipped for openGL when setting up TextureFilter
    np.testing.assert_allclose(
        visual._texture_filter.texture,
        np.flipud(texture),
    )

    # setting texture or texcoords to None disables the filter
    cube_layer.texture = None
    assert not visual._texture_filter.enabled


def test_change_texture(cube_layer):
    np.random.seed(0)
    visual = VispySurfaceLayer(cube_layer, font_info=FontInfo())
    texcoords = create_cube()[0]['texcoord']
    cube_layer.texcoords = texcoords

    texture0 = np.random.random((32, 32, 3)).astype(np.float32)
    cube_layer.texture = texture0
    np.testing.assert_allclose(
        visual._texture_filter.texture,
        np.flipud(texture0),
    )

    texture1 = np.random.random((32, 32, 3)).astype(np.float32)
    cube_layer.texture = texture1
    np.testing.assert_allclose(
        visual._texture_filter.texture,
        np.flipud(texture1),
    )


def test_vertex_colors(cube_layer):
    np.random.seed(0)
    cube_layer._slice_dims(Dims(ndim=3, ndisplay=3))
    visual = VispySurfaceLayer(cube_layer, font_info=FontInfo())
    n = len(cube_layer.vertices)

    colors0 = np.random.random((n, 4)).astype(np.float32)
    cube_layer.vertex_colors = colors0
    np.testing.assert_allclose(
        visual.node.mesh_data.get_vertex_colors(),
        colors0,
    )

    colors1 = np.random.random((n, 4)).astype(np.float32)
    cube_layer.vertex_colors = colors1
    np.testing.assert_allclose(
        visual.node.mesh_data.get_vertex_colors(),
        colors1,
    )

    cube_layer.vertex_colors = None
    assert visual.node.mesh_data.get_vertex_colors() is None


@skip_local_popups
def test_check_surface_without_visible_faces(qtbot, qt_viewer):
    points = np.array(
        [
            [0, 0.0, 0.0, 0.0],
            [0, 1.0, 0, 0],
            [0, 1, 1, 0],
            [2, 0.0, 0.0, 0.0],
            [2, 1.0, 0, 0],
            [2, 1, 1, 0],
        ]
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    layer = Surface((points, faces))
    qt_viewer.show()
    viewer = qt_viewer.viewer
    viewer.add_layer(layer)
    # The following with throw an exception.
    viewer.reset()
    qt_viewer.hide()
