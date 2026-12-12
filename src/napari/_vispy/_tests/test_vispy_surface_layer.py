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
@pytest.mark.parametrize('colors', [False, True], ids=['scalar', 'rgba'])
def test_surface_frames_reuse_mesh(ndisplay, colors):
    vertices = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    faces = np.array([[0, 1, 2]])
    values = np.arange(6).reshape(2, 3)
    rgba = np.arange(24, dtype=np.float32).reshape(2, 3, 4) / 24
    layer = Surface(
        (vertices, faces, values),
        vertex_colors=rgba if colors else None,
        shading='smooth',
    )
    dims = Dims(ndim=4, ndisplay=ndisplay)
    layer._slice_dims(dims)
    visual = VispySurfaceLayer(layer, font_info=FontInfo())
    mesh = visual.node.mesh_data
    positions = mesh.get_vertices(indexed='faces')
    normals = mesh.get_vertex_normals(indexed='faces')
    frames = rgba if colors else values
    get_attr = mesh.get_vertex_colors if colors else mesh.get_vertex_values
    old_frame = get_attr(indexed='faces')

    dims.set_current_step(0, 1)
    with patch.object(
        visual.node, 'mesh_data_changed', wraps=visual.node.mesh_data_changed
    ) as changed:
        layer._slice_dims(dims)
    changed.assert_called_once_with()

    assert visual.node.mesh_data is mesh
    assert mesh.get_vertices(indexed='faces') is positions
    assert mesh.get_vertex_normals(indexed='faces') is normals
    np.testing.assert_array_equal(old_frame, frames[0, faces[:, ::-1]])
    np.testing.assert_array_equal(
        get_attr(indexed='faces'), frames[1, faces[:, ::-1]]
    )


def test_surface_switch_between_scalars_and_rgba():
    vertices = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1]])
    faces = np.array([[0, 1, 2]])
    values = np.arange(6).reshape(2, 3)
    rgba = np.arange(24).reshape(2, 3, 4) / 24
    layer = Surface((vertices, faces, values))
    layer._slice_dims(Dims(ndim=4, ndisplay=3))
    visual = VispySurfaceLayer(layer, font_info=FontInfo())
    scalar_mesh = visual.node.mesh_data

    layer.vertex_colors = rgba
    color_mesh = visual.node.mesh_data
    assert color_mesh is not scalar_mesh
    assert color_mesh.get_vertex_values() is None
    np.testing.assert_array_equal(color_mesh.get_vertex_colors(), rgba[0])

    layer.vertex_colors = None
    mesh = visual.node.mesh_data
    assert mesh is not color_mesh
    assert mesh.get_vertex_colors() is None
    np.testing.assert_array_equal(mesh.get_vertex_values(), values[0])


def test_surface_rgba_refresh_and_empty_frame():
    vertices = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1]])
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    rgba = np.ones((2, 4, 4), dtype=np.float32)
    layer = Surface((vertices, faces, np.ones((2, 4))), vertex_colors=rgba)
    dims = Dims(ndim=4, ndisplay=3)
    layer._slice_dims(dims)
    visual = VispySurfaceLayer(layer, font_info=FontInfo())
    mesh = visual.node.mesh_data
    mesh.get_vertex_colors(indexed='faces')

    rgba[0, 1, 3] = 0.25
    layer.refresh()
    assert visual.node.mesh_data is mesh
    np.testing.assert_array_equal(
        mesh.get_vertex_colors(indexed='faces'), rgba[0, faces[:, ::-1]]
    )

    faces[:] = faces[::-1]
    layer.refresh()
    assert visual.node.mesh_data is not mesh
    mesh = visual.node.mesh_data
    np.testing.assert_array_equal(mesh.get_faces(), faces[:, ::-1])

    dims.set_current_step(0, 2)
    layer._slice_dims(dims)
    assert visual.node.mesh_data.is_empty()
    dims.set_current_step(0, 1)
    layer._slice_dims(dims)
    assert visual.node.mesh_data is not mesh
    np.testing.assert_array_equal(
        visual.node.mesh_data.get_vertex_colors(), rgba[1]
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
def test_surface_mixed_attributes_rebuild_mesh(cube_layer, source):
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
