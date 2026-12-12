from unittest.mock import patch

import numpy as np
import pytest

from napari._vispy.layers.shapes import VispyShapesLayer
from napari._vispy.utils.qt_font import FontInfo
from napari.components import Dims
from napari.layers import Shapes

SQUARE = np.array([[0, 0], [0, 10], [10, 10], [10, 0]])


def test_direct_width_and_stacking_update_visual():
    layer = Shapes(
        [SQUARE, SQUARE + 4],
        shape_type='rectangle',
        face_color=['blue', 'green'],
        edge_color='red',
        z_index=[0, 1],
    )
    visual = VispyShapesLayer(layer, font_info=FontInfo())
    mesh = visual.node.shape_faces
    layer.mode = 'select'
    layer.selected_data = {0}
    old_vertices = mesh.mesh_data.get_vertices().copy()
    with patch.object(mesh, 'set_data', wraps=mesh.set_data) as redraw:
        layer.edge_width = [2, 4]
    redraw.assert_called_once()
    vertices = mesh.mesh_data.get_vertices()
    assert not np.array_equal(vertices, old_vertices)
    np.testing.assert_array_equal(
        vertices, layer._data_view._mesh.vertices[:, ::-1]
    )
    assert visual.node.shape_highlights.visible

    layer.selected_data = set()
    assert layer.get_value((7, 7)) == (1, None)
    layer._set_highlight()
    assert visual.node.shape_highlights.visible
    old_thumbnail = layer.thumbnail.copy()
    with patch.object(mesh, 'set_data', wraps=mesh.set_data) as redraw:
        layer.z_index = [2, 1]
    redraw.assert_called_once()
    assert not visual.node.shape_highlights.visible
    assert layer.get_value((7, 7)) == (0, None)
    np.testing.assert_array_equal(
        mesh.mesh_data.get_faces(), layer._data_view._mesh.displayed_triangles
    )
    np.testing.assert_array_equal(
        mesh.mesh_data.get_face_colors(),
        layer._data_view._mesh.displayed_triangles_colors,
    )
    assert not np.array_equal(layer.thumbnail, old_thumbnail)


@pytest.mark.parametrize('attribute', ['face_color', 'edge_color'])
@pytest.mark.parametrize('color', ['red', 'group', 'score'])
def test_color_assignment_updates_visual_once(attribute, color):
    """Assigning one color should leave the other mapping alone."""
    layer = Shapes(
        [SQUARE, SQUARE + 4],
        shape_type='rectangle',
        properties={
            'initial': ['a', 'a'],
            'group': ['a', 'b'],
            'score': [0.25, 0.75],
        },
        face_color='initial',
        face_color_cycle=['blue', 'green'],
        edge_color='initial',
        edge_color_cycle=['blue', 'green'],
    )
    visual = VispyShapesLayer(layer, font_info=FontInfo())
    mesh = visual.node.shape_faces
    other = 'edge_color' if attribute == 'face_color' else 'face_color'
    other_colors = getattr(layer, other).copy()
    old_colors = mesh.mesh_data.get_face_colors().copy()
    events = []
    layer.events.face_color.connect(events.append)
    layer.events.edge_color.connect(events.append)
    layer.events.thumbnail.connect(events.append)
    with patch.object(mesh, 'set_data', wraps=mesh.set_data) as redraw:
        setattr(layer, attribute, color)
    assert [event.type for event in events] == [attribute, 'thumbnail']
    redraw.assert_called_once()
    np.testing.assert_array_equal(getattr(layer, other), other_colors)
    assert not np.array_equal(mesh.mesh_data.get_face_colors(), old_colors)
    np.testing.assert_array_equal(
        mesh.mesh_data.get_face_colors(),
        layer._data_view._mesh.displayed_triangles_colors,
    )


def test_empty_shape_faces_are_hidden_until_data_is_added():
    layer = Shapes()
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())

    assert not vispy_layer.node.shape_faces.visible

    layer.add(SQUARE)
    assert vispy_layer.node.shape_faces.visible

    layer.data = []
    assert not vispy_layer.node.shape_faces.visible


def test_shape_faces_are_hidden_only_while_the_slice_is_empty():
    shape = np.pad(SQUARE, ((0, 0), (1, 0)))
    layer = Shapes(shape)
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())

    assert vispy_layer.node.shape_faces.visible

    layer._slice_dims(Dims(ndim=3, point=(1, 0, 0)))
    assert not vispy_layer.node.shape_faces.visible

    layer._slice_dims(Dims(ndim=3, point=(0, 0, 0)))
    assert vispy_layer.node.shape_faces.visible


def test_shape_highlights_are_hidden_until_a_shape_is_selected():
    layer = Shapes(SQUARE)
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    highlight_nodes = (
        vispy_layer.node.shape_highlights,
        vispy_layer.node.highlight_lines,
        vispy_layer.node.highlight_vertices,
    )

    assert [node.visible for node in highlight_nodes] == [False, False, False]

    layer.mode = 'select'
    layer.selected_data = {0}
    assert [node.visible for node in highlight_nodes] == [True, True, True]

    layer.selected_data = set()
    assert [node.visible for node in highlight_nodes] == [False, False, False]


def test_shape_text_is_hidden_when_no_text_is_visible():
    layer = Shapes(text={'string': {'constant': 'label'}})
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    text_node = vispy_layer._get_text_node()

    assert not text_node.visible

    layer.add(SQUARE)
    assert text_node.visible

    layer.text.visible = False
    assert not text_node.visible


def test_remove_selected_with_derived_text():
    """See https://github.com/napari/napari/issues/3504"""
    np.random.seed(0)
    shapes = np.random.rand(3, 4, 2)
    properties = {'class': np.array(['A', 'B', 'C'])}
    layer = Shapes(shapes, properties=properties, text='class')
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    text_node = vispy_layer._get_text_node()
    np.testing.assert_array_equal(text_node.text, ['A', 'B', 'C'])

    layer.selected_data = {1}
    layer.remove_selected()

    np.testing.assert_array_equal(text_node.text, ['A', 'C'])


def test_change_text_updates_node_string():
    np.random.seed(0)
    shapes = np.random.rand(3, 4, 2)
    properties = {
        'class': np.array(['A', 'B', 'C']),
        'name': np.array(['D', 'E', 'F']),
    }
    layer = Shapes(shapes, properties=properties, text='class')
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    text_node = vispy_layer._get_text_node()
    np.testing.assert_array_equal(text_node.text, properties['class'])

    layer.text = 'name'

    np.testing.assert_array_equal(text_node.text, properties['name'])


def test_change_text_color_updates_node_color():
    np.random.seed(0)
    shapes = np.random.rand(3, 4, 2)
    properties = {'class': np.array(['A', 'B', 'C'])}
    text = {'string': 'class', 'color': [1, 0, 0]}
    layer = Shapes(shapes, properties=properties, text=text)
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    text_node = vispy_layer._get_text_node()
    np.testing.assert_array_equal(text_node.color.rgb, [[1, 0, 0]])

    layer.text.color = [0, 0, 1]

    np.testing.assert_array_equal(text_node.color.rgb, [[0, 0, 1]])


def test_change_properties_updates_node_strings():
    np.random.seed(0)
    shapes = np.random.rand(3, 4, 2)
    properties = {'class': np.array(['A', 'B', 'C'])}
    layer = Shapes(shapes, properties=properties, text='class')
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    text_node = vispy_layer._get_text_node()
    np.testing.assert_array_equal(text_node.text, ['A', 'B', 'C'])

    layer.properties = {'class': np.array(['D', 'E', 'F'])}

    np.testing.assert_array_equal(text_node.text, ['D', 'E', 'F'])


def test_update_property_value_then_refresh_text_updates_node_strings():
    np.random.seed(0)
    shapes = np.random.rand(3, 4, 2)
    properties = {'class': np.array(['A', 'B', 'C'])}
    layer = Shapes(shapes, properties=properties, text='class')
    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())
    text_node = vispy_layer._get_text_node()
    np.testing.assert_array_equal(text_node.text, ['A', 'B', 'C'])

    layer.properties['class'][1] = 'D'
    layer.refresh_text()

    np.testing.assert_array_equal(text_node.text, ['A', 'D', 'C'])


def test_text_with_non_empty_constant_string():
    np.random.seed(0)
    shapes = np.random.rand(3, 4, 2)
    layer = Shapes(shapes, text={'string': {'constant': 'a'}})

    vispy_layer = VispyShapesLayer(layer, font_info=FontInfo())

    text_node = vispy_layer._get_text_node()
    # Vispy cannot broadcast a constant string and assert_array_equal
    # automatically broadcasts, so explicitly check length.
    assert len(text_node.text) == 3
    np.testing.assert_array_equal(text_node.text, ['a', 'a', 'a'])

    # Ensure we do position calculation for constants.
    # See https://github.com/napari/napari/issues/5378
    expected_position = np.mean(shapes, axis=1)
    # We want row, column coordinates so drop 3rd dimension and flip.
    actual_position = text_node.pos[:, 1::-1]
    np.testing.assert_allclose(actual_position, expected_position)
