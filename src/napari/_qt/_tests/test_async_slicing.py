# The tests in this module for the new style of async slicing in napari:
# https://napari.org/dev/naps/4-async-slicing.html
import sys
import threading
from functools import partial
from unittest.mock import Mock

import numpy as np
import pytest
from qtpy.QtCore import QCoreApplication, QEvent, QObject, QTimer, Signal
from qtpy.QtGui import QImage, QPixmap
from vispy.visuals import VolumeVisual

from napari import Viewer
from napari._tests.utils import LockableData
from napari._vispy.layers.base import VispyBaseLayer
from napari._vispy.layers.image import VispyImageLayer
from napari._vispy.layers.points import VispyPointsLayer
from napari._vispy.layers.vectors import (
    VispyVectorsLayer,
    generate_vector_meshes_2D,
)
from napari.layers import Image, Layer, Points, Vectors
from napari.layers.shapes._shapes_key_bindings import finish_drawing_shape
from napari.settings import get_settings
from napari.utils._test_utils import read_only_mouse_event
from napari.utils.events import Event, EventEmitter
from napari.utils.interactions import (
    mouse_move_callbacks,
    mouse_press_callbacks,
    mouse_release_callbacks,
)
from napari.utils.notifications import notification_manager


class GatedData(LockableData):
    """Signal when an array read reaches the lock."""

    def __init__(self, data: np.ndarray) -> None:
        super().__init__(data)
        self.read_started = threading.Event()

    def __getitem__(self, key):
        self.read_started.set()
        return super().__getitem__(key)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture
def _enable_async(_fresh_settings, make_napari_viewer):
    """
    This fixture depends on _fresh_settings and make_napari_viewer
    to enforce proper order of fixture execution.
    """
    from napari import settings

    settings.get_settings().experimental.async_ = True


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_image_on_current_step_change(
    make_napari_viewer, qtbot, rng
):
    viewer = make_napari_viewer()
    data = rng.random((3, 4, 5))
    image = Image(data)
    vispy_image = setup_viewer_for_async_slicing(viewer, image)
    assert viewer.dims.current_step != (2, 0, 0)

    viewer.dims.current_step = (2, 0, 0)

    wait_until_vispy_image_data_equal(qtbot, vispy_image, data[2, :, :])


@pytest.mark.usefixtures('_enable_async')
def test_async_out_of_bounds_layer_loaded(make_napari_viewer, qtbot):
    """Check that images that are out of bounds when slicing appear loaded.

    See https://github.com/napari/napari/issues/7070.
    """
    viewer = make_napari_viewer()
    l0 = viewer.add_image(np.random.random((5, 5, 5)))
    l1 = viewer.add_image(np.random.random((5, 5, 5)), translate=(5, 0, 0))
    assert viewer.dims.nsteps == (10, 5, 5)

    def layer_loaded(ly):
        return ly.loaded

    for i in range(viewer.dims.nsteps[0]):
        viewer.dims.current_step = (i, 0, 0)
        qtbot.waitUntil(partial(layer_loaded, l0), timeout=500)
        qtbot.waitUntil(partial(layer_loaded, l1), timeout=500)


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_image_on_order_change(make_napari_viewer, qtbot, rng):
    viewer = make_napari_viewer()
    data = rng.random((3, 5, 7))
    image = Image(data)
    vispy_image = setup_viewer_for_async_slicing(viewer, image)
    assert viewer.dims.order != (1, 0, 2)

    viewer.dims.order = (1, 0, 2)

    wait_until_vispy_image_data_equal(qtbot, vispy_image, data[:, 2, :])


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_image_on_ndisplay_change(make_napari_viewer, qtbot, rng):
    viewer = make_napari_viewer()
    data = rng.random((3, 4, 5))
    image = Image(data)
    vispy_image = setup_viewer_for_async_slicing(viewer, image)
    assert viewer.dims.ndisplay != 3

    viewer.dims.ndisplay = 3

    wait_until_vispy_image_data_equal(qtbot, vispy_image, data)


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_multiscale_image_on_pan(make_napari_viewer, qtbot, rng):
    viewer = make_napari_viewer()
    data = [rng.random((4, 8, 10)), rng.random((2, 4, 5))]
    image = Image(data)
    vispy_image = setup_viewer_for_async_slicing(viewer, image)

    # Force the image to be at the lower resolution, with #7870 this behavior
    # changed so that initial zoom was high, resulting in data_level=0.
    # Likely due to better sequencing of async slicing.
    viewer.scene.camera.zoom = 0.1
    viewer.window._qt_viewer.canvas.on_draw(None)

    # Check that we're initially slicing the middle of the first dimension
    # over the whole of lowest resolution image.
    assert viewer.dims.not_displayed == (0,)
    assert viewer.dims.current_step[0] == 1
    assert image._data_level == 1
    np.testing.assert_equal(image.corner_pixels, [[0, 0, 0], [0, 3, 4]])

    # Simulate panning to the left by changing the corner pixels in the last
    # dimension, which corresponds to x/columns, then triggering a reload.
    image.corner_pixels = np.array([[0, 0, 0], [0, 3, 2]])
    image.events.reload(Event('reload', layer=image))

    wait_until_vispy_image_data_equal(qtbot, vispy_image, data[1][0, 0:4, 0:3])


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_multiscale_image_on_zoom(qtbot, make_napari_viewer, rng):
    viewer = make_napari_viewer()
    data = [rng.random((4, 8, 10)), rng.random((2, 4, 5))]
    image = Image(data)
    vispy_image = setup_viewer_for_async_slicing(viewer, image)

    # Force the image to be at the lower resolution, with #7870 this behavior
    # changed so that initial zoom was high, resulting in data_level=0.
    # Likely due to better sequencing of async slicing.
    viewer.scene.camera.zoom = 0.1
    viewer.window._qt_viewer.canvas.on_draw(None)

    # Check that we're initially slicing the middle of the first dimension
    # over the whole of lowest resolution image.
    assert viewer.dims.not_displayed == (0,)
    assert viewer.dims.current_step[0] == 1
    assert image._data_level == 1
    np.testing.assert_equal(image.corner_pixels, [[0, 0, 0], [0, 3, 4]])

    # Simulate zooming into the middle of the higher resolution image.
    image._data_level = 0
    image.corner_pixels = np.array([[0, 2, 3], [0, 5, 6]])
    image.events.reload(Event('reload', layer=image))

    wait_until_vispy_image_data_equal(qtbot, vispy_image, data[0][1, 2:6, 3:7])


@pytest.mark.usefixtures('_enable_async')
def test_async_first_multiscale_slice_is_coarse_and_centered(
    make_napari_viewer, qtbot, monkeypatch
):
    viewer = make_napari_viewer(show=True)
    # Only an initialized canvas repaints synchronously on resize.
    canvas = viewer.window._qt_viewer.canvas._scene_canvas.native
    qtbot.waitUntil(canvas.isValid)

    submitted = []
    submit = viewer._layer_slicer.submit

    def record(*, layers, dims, force=False, view_update=False):
        submitted.append(
            (dims.current_step, [layer.data_level for layer in layers])
        )
        return submit(
            layers=layers, dims=dims, force=force, view_update=view_update
        )

    monkeypatch.setattr(viewer._layer_slicer, 'submit', record)

    data = [np.zeros((8, 256 // 2**i, 256 // 2**i)) for i in range(3)]
    layer = viewer.add_image(data, multiscale=True)
    qtbot.waitUntil(lambda: layer.loaded)

    assert submitted[0] == (viewer.dims.current_step, [2])


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_points_on_current_step_change(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    data = np.array(
        [
            [0, 2, 3],
            [1, 3, 4],
            [2, 4, 5],
            [3, 5, 6],
            [4, 6, 7],
        ]
    )
    points = Points(data)
    vispy_points = setup_viewer_for_async_slicing(viewer, points)
    assert viewer.dims.current_step != (3, 0, 0)

    viewer.dims.current_step = (3, 0, 0)

    wait_until_vispy_points_data_equal(qtbot, vispy_points, np.array([[5, 6]]))


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_points_on_point_change(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    # Define data so that slicing at 1.6 in the first dimension should match the
    # second point, but won't if that index is prematurely rounded as for other
    # layers.
    data = np.array(
        [
            [0, 2, 3],
            [1.4, 3, 4],
            [2.4, 4, 5],
            [3.4, 5, 6],
            [4, 6, 7],
        ]
    )
    points = Points(data)
    vispy_points = setup_viewer_for_async_slicing(viewer, points)
    assert viewer.dims.point != (1.6, 0, 0)

    viewer.dims.point = (1.6, 0, 0)

    wait_until_vispy_points_data_equal(qtbot, vispy_points, np.array([[3, 4]]))


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_image_loaded(make_napari_viewer, qtbot, rng):
    viewer = make_napari_viewer()
    data = rng.random((3, 4, 5))
    lockable_data = LockableData(data)
    layer = Image(lockable_data, multiscale=False)
    vispy_layer = setup_viewer_for_async_slicing(viewer, layer)

    assert layer.loaded
    assert viewer.dims.current_step != (2, 0, 0)

    with lockable_data.lock:
        viewer.dims.current_step = (2, 0, 0)
        assert not layer.loaded

    qtbot.waitUntil(lambda: layer.loaded)

    np.testing.assert_allclose(vispy_layer.node._data, data[2, :, :])


@pytest.mark.usefixtures('_enable_async')
def test_wait_until_idle_applies_slice_without_running_timer(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    data = np.arange(4 * 5 * 6).reshape(4, 5, 6)
    image = Image(data)
    vispy_layer = setup_viewer_for_async_slicing(viewer, image)

    viewer.dims.current_step = (2, 0, 0)
    QTimer.singleShot(0, lambda: viewer.dims.set_current_step(0, 3))
    viewer.wait_until_idle(timeout=5)

    assert viewer.dims.current_step[0] == 2
    assert image.loaded
    np.testing.assert_array_equal(vispy_layer.node._data, data[2])

    qtbot.waitUntil(lambda: viewer.dims.current_step[0] == 3)
    qtbot.waitUntil(lambda: image.loaded)
    np.testing.assert_array_equal(vispy_layer.node._data, data[3])


@pytest.mark.usefixtures('_enable_async')
def test_wait_until_idle_preserves_newer_sync_surface(make_napari_viewer):
    viewer = make_napari_viewer()
    vertices = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
    faces = np.array([[0, 1, 2]])
    values = np.arange(9, dtype=float).reshape(3, 3)
    with viewer._layer_slicer.force_sync():
        surface = viewer.add_surface((vertices, faces, values))
        viewer.dims.set_current_step(0, 0)
    node = viewer.window._qt_viewer.layer_to_visual[surface].node

    viewer.dims.set_current_step(0, 1)
    viewer._layer_slicer.wait_until_idle(timeout=5)
    assert not surface.loaded
    np.testing.assert_array_equal(
        node.mesh_data.get_vertex_values(), values[0]
    )

    with viewer._layer_slicer.force_sync():
        viewer.dims.set_current_step(0, 2)
    viewer.wait_until_idle(timeout=5)
    assert surface.loaded
    np.testing.assert_array_equal(surface._view_vertex_values, values[2])
    np.testing.assert_array_equal(
        node.mesh_data.get_vertex_values(), values[2]
    )


@pytest.mark.usefixtures('_enable_async')
def test_wait_until_idle_rejects_wait_during_submission(make_napari_viewer):
    viewer = make_napari_viewer()
    image = Image(np.zeros((3, 4, 5)))
    setup_viewer_for_async_slicing(viewer, image)
    errors = []

    def wait_on_submission():
        if not image.loaded:
            try:
                viewer.wait_until_idle(timeout=0)
            except RuntimeError as error:
                errors.append(str(error))

    image.events.loaded.connect(wait_on_submission)
    viewer.dims.set_current_step(0, 2)
    viewer.wait_until_idle(timeout=5)
    assert errors == ['Cannot wait for slices during submission']
    assert image.loaded


@pytest.mark.usefixtures('_enable_async')
def test_wait_until_idle_applies_tile_reload_after_group(make_napari_viewer):
    viewer = make_napari_viewer()
    data = np.arange(4 * 8 * 12).reshape(4, 8, 12)
    image = Image([data, data[::2, ::2, ::2]], multiscale=True, rgb=False)
    visual = setup_viewer_for_async_slicing(viewer, image)
    sibling = Image(data + 1)
    sibling_visual = setup_viewer_for_async_slicing(viewer, sibling)
    viewer.dims.set_current_step(0, 2)
    viewer._layer_slicer.wait_until_idle(timeout=5)

    # A same-plane tile reload can arrive before Qt presents the group.
    image._data_level = 0
    image.corner_pixels = np.array([[0, 2, 3], [0, 5, 6]])
    image.events.reload(Event('reload', layer=image))
    viewer.wait_until_idle(timeout=5)

    assert image.loaded
    assert sibling.loaded
    np.testing.assert_array_equal(visual.node._data, data[2, 2:6, 3:7])
    np.testing.assert_allclose(sibling_visual.node._data, sibling.data[2])


@pytest.mark.usefixtures('_enable_async')
def test_wait_until_idle_rejects_wait_from_loaded_callback(make_napari_viewer):
    viewer = make_napari_viewer()
    data = np.arange(4 * 5 * 6).reshape(4, 5, 6)
    first = Image(data)
    second = Image(data + 200)
    first_visual = setup_viewer_for_async_slicing(viewer, first)
    second_visual = setup_viewer_for_async_slicing(viewer, second)
    errors = []

    def request_next_plane():
        if first.loaded and viewer.dims.current_step[0] == 2:
            viewer.dims.set_current_step(0, 3)
            try:
                viewer.wait_until_idle(timeout=5)
            except RuntimeError as error:
                errors.append(str(error))

    first.events.loaded.connect(request_next_plane)
    viewer.dims.set_current_step(0, 2)
    viewer.wait_until_idle(timeout=5)
    viewer.wait_until_idle(timeout=5)

    assert errors == ['Cannot wait for slices while applying slice updates']
    assert first.loaded
    assert second.loaded
    np.testing.assert_array_equal(first_visual.node._data, data[3])
    np.testing.assert_array_equal(second_visual.node._data, data[3] + 200)


@pytest.mark.usefixtures('_enable_async')
@pytest.mark.parametrize('canvas_only', [True, False])
def test_screenshot_applies_slices_before_draw_and_capture(
    make_napari_viewer, monkeypatch, canvas_only
):
    viewer = make_napari_viewer()
    data = np.arange(4 * 8 * 12).reshape(4, 8, 12)
    image = Image([data, data[::2, ::2, ::2]], multiscale=True, rgb=False)
    vispy_layer = setup_viewer_for_async_slicing(viewer, image)
    image.locked_data_level = 0
    viewer.wait_until_idle(timeout=5)
    qt_viewer = viewer.window._qt_viewer
    original_draw = qt_viewer.canvas.on_draw

    def draw_and_change_slice(event):
        assert image.loaded
        assert image._slice_input.displayed == list(viewer.dims.displayed)
        original_draw(event)
        viewer.dims.set_current_step(0, 2)

    def assert_slice_applied():
        assert image.loaded
        np.testing.assert_array_equal(vispy_layer.node._data, data[2].T)

    def grab_framebuffer():
        assert_slice_applied()
        return QImage(1, 1, QImage.Format.Format_RGBA8888)

    def grab_window():
        assert_slice_applied()
        return QPixmap(1, 1)

    with monkeypatch.context() as patch:
        patch.setattr(qt_viewer.canvas, 'on_draw', draw_and_change_slice)
        viewer.dims.order = (0, 2, 1)
        if canvas_only:
            patch.setattr(
                qt_viewer.canvas.native, 'grabFramebuffer', grab_framebuffer
            )
            viewer.export_figure()
        else:
            patch.setattr(viewer.window._qt_window, 'grab', grab_window)
            viewer.screenshot(canvas_only=False, flash=False)


def test_screenshot_waits_share_one_timeout(make_napari_viewer, monkeypatch):
    qt_viewer = make_napari_viewer().window._qt_viewer
    clock = iter((1.0, 4.0))
    wait_timeouts = []

    def wait_for_slices(timeout):
        wait_timeouts.append(timeout)
        if len(wait_timeouts) == 2:
            raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr('napari._qt.qt_viewer.monotonic', lambda: next(clock))
        patch.setattr(qt_viewer, '_wait_until_slices_applied', wait_for_slices)
        with pytest.raises(TimeoutError, match='Slicing was too slow'):
            qt_viewer._prepare_screenshot()

    assert wait_timeouts == [5, 2]


def test_screenshot_resize_does_not_request_intermediate_slice(
    make_napari_viewer, monkeypatch
):
    viewer = make_napari_viewer()
    image = viewer.add_image(np.zeros((8, 8)))
    canvas = viewer.window._qt_viewer.canvas
    original_size = canvas.size
    size_property = type(canvas).size
    layer_draws = 0

    def resize_and_draw(canvas, size):
        size_property.__set__(canvas, size)
        if canvas.size != original_size:
            canvas.on_draw()

    def record_draw(**kwargs):
        nonlocal layer_draws
        layer_draws += 1

    with monkeypatch.context() as patch:
        patch.setattr(
            type(canvas), 'size', size_property.setter(resize_and_draw)
        )
        patch.setattr(image, '_update_draw', record_draw)
        patch.setattr(
            canvas.native,
            'grabFramebuffer',
            lambda: QImage(1, 1, QImage.Format.Format_RGBA8888),
        )
        viewer.screenshot(size=(48, 64))

    assert layer_draws == 1


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_vectors_on_current_step_change(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    data = np.array(
        [
            [[0, 2, 3], [1, 2, 2]],
            [[2, 4, 5], [0, -3, 3]],
            [[4, 6, 7], [3, 0, -2]],
        ]
    )
    vectors = Vectors(data)
    vispy_vectors = setup_viewer_for_async_slicing(viewer, vectors)
    assert viewer.dims.current_step != (2, 0, 0)

    viewer.dims.current_step = (2, 0, 0)

    wait_until_vispy_vectors_data_equal(
        qtbot, vispy_vectors, np.array([[[2, 4, 5], [0, -3, 3]]])
    )


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_two_layers_shutdown(make_napari_viewer):
    """See https://github.com/napari/napari/issues/6685"""
    viewer = make_napari_viewer()
    # To reproduce the issue, we need two points layers where the second has
    # some non-zero coordinates.
    viewer.add_points()
    points = viewer.add_points()
    points.add([[1, 2]])

    viewer.close()


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_response_applied_on_main_thread(
    make_napari_viewer, qtbot, rng, monkeypatch
):
    viewer = make_napari_viewer()
    image = Image(rng.random((3, 4, 5)))
    setup_viewer_for_async_slicing(viewer, image)

    ready_threads = []
    viewer._layer_slicer.events.ready.connect(
        lambda _: ready_threads.append(threading.current_thread())
    )
    update_threads = []
    update_slice_response = image._slicing_state._update_slice_response

    def record_update_thread(response):
        update_threads.append(threading.current_thread())
        update_slice_response(response)

    monkeypatch.setattr(
        image._slicing_state, '_update_slice_response', record_update_thread
    )

    viewer.dims.current_step = (2, 0, 0)

    qtbot.waitUntil(lambda: bool(update_threads))
    assert threading.main_thread() not in ready_threads
    assert set(update_threads) == {threading.main_thread()}


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_started_step_applied_before_newer_step(
    make_napari_viewer, qtbot, rng, monkeypatch
):
    viewer = make_napari_viewer()
    data = GatedData(rng.random((3, 4, 5)))
    image = Image(data)
    setup_viewer_for_async_slicing(viewer, image)
    with viewer._layer_slicer.force_sync():
        viewer.dims.set_current_step(0, 0)
    data.read_started.clear()

    applied_z = []
    update_slice_response = image._slicing_state._update_slice_response

    def record_applied_z(response):
        applied_z.append(response.slice_input.world_slice.point[0])
        update_slice_response(response)

    monkeypatch.setattr(
        image._slicing_state, '_update_slice_response', record_applied_z
    )

    with data.lock:
        viewer.dims.current_step = (1, 0, 0)
        assert data.read_started.wait(5)
        viewer.dims.current_step = (2, 0, 0)

    qtbot.waitUntil(lambda: image.loaded)
    assert applied_z == [1, 2]


def _record_slice_groups(viewer, monkeypatch):
    qt_viewer = type(viewer.window._qt_viewer)
    apply = qt_viewer._apply_slice_group
    groups = []

    def record(self, responses, group):
        groups.append((group, {ref() for ref in responses}))
        apply(self, responses, group)

    monkeypatch.setattr(qt_viewer, '_apply_slice_group', record)
    return groups


@pytest.mark.usefixtures('_enable_async')
def test_tile_reload_keeps_viewer_identity_until_delivery(
    make_napari_viewer, qtbot, monkeypatch
):
    viewer = make_napari_viewer()
    data = np.arange(4 * 8 * 12).reshape(4, 8, 12)
    image = Image([data, data[::2, ::2, ::2]], multiscale=True, rgb=False)
    visual = setup_viewer_for_async_slicing(viewer, image)
    overlay = Image(data[0])
    setup_viewer_for_async_slicing(viewer, overlay)
    groups = _record_slice_groups(viewer, monkeypatch)

    viewer.dims.set_current_step(0, 2)
    viewer._layer_slicer.wait_until_idle(timeout=5)
    image._data_level = 0
    image.corner_pixels = np.array([[0, 2, 3], [0, 5, 6]])
    image.events.reload(Event('reload', layer=image))
    viewer._layer_slicer.wait_until_idle(timeout=5)
    assert not groups
    qtbot.waitUntil(lambda: image.loaded and overlay.loaded)

    (full, layers), (reload, tiles) = groups
    assert layers == {image, overlay}
    assert tiles == {image}
    assert full.view_update
    assert not reload.view_update
    assert full.same_view(reload)
    assert full.view.world_slice.point[0] == 2
    assert full.view.ndim == 3
    assert overlay.ndim == 2
    np.testing.assert_array_equal(visual.node._data, data[2, 2:6, 3:7])


@pytest.mark.usefixtures('_enable_async')
@pytest.mark.parametrize('action', ['edit', 'hide', 'remove', 'shutdown'])
def test_queued_group_rechecks_layers_at_delivery(
    make_napari_viewer, monkeypatch, action
):
    viewer = make_napari_viewer()
    image = Image(np.zeros((3, 4, 5)), contrast_limits=(0, 1))
    setup_viewer_for_async_slicing(viewer, image)
    groups = _record_slice_groups(viewer, monkeypatch)
    applied = []
    install = image._slicing_state._update_slice_response

    def record(response):
        applied.append(response)
        install(response)

    monkeypatch.setattr(image._slicing_state, '_update_slice_response', record)
    viewer.dims.set_current_step(0, 2)
    viewer._layer_slicer.wait_until_idle(timeout=5)
    assert not groups
    if action == 'edit':
        image.data = np.ones_like(image.data)
    elif action == 'hide':
        image.visible = False
    elif action == 'remove':
        viewer.layers.remove(image)
    else:
        viewer._layer_slicer.shutdown()

    viewer._layer_slicer.wait_until_idle(timeout=5)
    QCoreApplication.processEvents()
    assert groups[0][0].view_update
    assert groups[0][0].view.world_slice.point[0] == 2
    assert image.loaded
    if action == 'edit':
        assert len(applied) == 1
        np.testing.assert_array_equal(image._slice.image.raw, image.data[2])
    else:
        assert not applied


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_groups_hold_scene_draw_during_nested_events(
    make_napari_viewer, qtbot, monkeypatch
):
    viewer = make_napari_viewer(show=True)
    canvas = viewer.window._qt_viewer.canvas
    qtbot.waitUntil(canvas.native.isValid)

    volume = np.broadcast_to(np.arange(3)[:, None, None], (3, 4, 5)).copy()
    fast = Image(volume, contrast_limits=(0, 2))
    slow_data = GatedData(volume)
    slow = Image(slow_data, contrast_limits=(0, 2))
    visuals = [
        setup_viewer_for_async_slicing(viewer, layer) for layer in (fast, slow)
    ]
    viewer.dims.set_current_step(0, 0)
    qtbot.waitUntil(lambda: fast.loaded and slow.loaded)
    slow_data.read_started.clear()

    def displayed_planes():
        return tuple(int(visual.node._data[0, 0]) for visual in visuals)

    drawn = []
    scene_canvas = canvas._scene_canvas
    draw_scene = scene_canvas._draw_scene

    def record_scene_draw(*args, **kwargs):
        drawn.append(displayed_planes())
        draw_scene(*args, **kwargs)

    monkeypatch.setattr(scene_canvas, '_draw_scene', record_scene_draw)
    canvas.native.grabFramebuffer()
    assert drawn[-1] == (0, 0)

    groups = _record_slice_groups(viewer, monkeypatch)
    completed = []
    slow.events.set_data.connect(lambda: completed.append(displayed_planes()))
    during_callback = []

    def deliver_next_group_while_applying_first():
        fast.events.set_data.disconnect(
            deliver_next_group_while_applying_first
        )
        during_callback.append(displayed_planes())
        viewer.dims.set_current_step(0, 2)
        viewer._layer_slicer.wait_until_idle(timeout=5)
        QCoreApplication.processEvents()
        canvas.native.grabFramebuffer()
        during_callback.append(displayed_planes())

    fast.events.set_data.connect(deliver_next_group_while_applying_first)
    with slow_data.lock:
        viewer.dims.set_current_step(0, 1)
        assert slow_data.read_started.wait(5)
        QCoreApplication.processEvents()
        assert displayed_planes() == (0, 0)
        assert not completed

    qtbot.waitUntil(lambda: (2, 2) in drawn)

    assert during_callback == [(1, 0), (1, 0)]
    assert completed == [(1, 1), (2, 2)]
    first, second = (info for info, _ in groups)
    assert first.generation < second.generation
    assert first.view.world_slice.point[0] == 1
    assert second.view.world_slice.point[0] == 2
    assert all(first == second for first, second in drawn)


@pytest.mark.usefixtures('_enable_async')
@pytest.mark.parametrize('wait', [False, True])
def test_async_slice_failure_updates_loaded_on_main_thread(
    make_napari_viewer, qtbot, rng, monkeypatch, wait
):
    viewer = make_napari_viewer()
    image = Image(rng.random((3, 4, 5)))
    setup_viewer_for_async_slicing(viewer, image)
    sibling = Image(rng.random((3, 4, 5)))
    sibling_visual = setup_viewer_for_async_slicing(viewer, sibling)

    groups = _record_slice_groups(viewer, monkeypatch)
    failed = []
    qt_viewer = type(viewer.window._qt_viewer)
    on_failure = qt_viewer._on_slice_failed

    def record_failure(self, layer, request_id, group):
        failed.append((layer(), group))
        on_failure(self, layer, request_id, group)

    monkeypatch.setattr(qt_viewer, '_on_slice_failed', record_failure)
    errors = []
    loaded_threads = []
    make_request = image._slicing_state._make_slice_request

    def record_error(exctype, error, traceback):
        errors.append(error)

    def update_loaded():
        if image.loaded:
            loaded_threads.append(threading.current_thread())

    def failing_request(dims):
        def read():
            raise RuntimeError('failed to read slice')

        read.id = make_request(dims).id
        return read

    monkeypatch.setattr(notification_manager, 'receive_error', record_error)
    monkeypatch.setattr(
        image._slicing_state, '_make_slice_request', failing_request
    )
    image.events.loaded.connect(update_loaded)

    viewer.dims.set_current_step(0, 2)
    assert not image.loaded
    if wait:
        viewer.wait_until_idle(timeout=5)
        assert image.loaded
        assert sibling.loaded
        np.testing.assert_allclose(sibling_visual.node._data, sibling.data[2])
    else:
        qtbot.waitUntil(lambda: image.loaded and bool(errors))
        wait_until_vispy_image_data_equal(
            qtbot, sibling_visual, sibling.data[2]
        )

    assert len(errors) == 1
    assert str(errors[0]) == 'failed to read slice'
    [(group, successful)] = groups
    assert successful == {sibling}
    assert group.view_update
    assert failed == [(image, group)]
    assert loaded_threads == [threading.main_thread()]


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_listener_error_does_not_strand_sibling(
    make_napari_viewer, qtbot, monkeypatch
):
    viewer = make_napari_viewer()
    volume = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    with viewer._layer_slicer.force_sync():
        first = viewer.add_image(volume, contrast_limits=(0, 60))
        sibling = viewer.add_image(volume, contrast_limits=(0, 60))
        viewer.dims.set_current_step(0, 0)
    sibling_visual = viewer.window._qt_viewer.layer_to_visual[sibling]
    errors = []

    def broken_listener():
        raise ValueError('set_data listener failed')

    first.events.set_data.connect(broken_listener)
    monkeypatch.setattr(
        notification_manager,
        'receive_error',
        lambda *args: errors.append(str(args[1])),
    )
    with monkeypatch.context() as patch:
        # VisPy's event handler saves callback exceptions for interactive use.
        # Restore those globals so the traceback does not retain this viewer.
        for attr in ('last_type', 'last_value', 'last_traceback'):
            patch.setattr(sys, attr, None, raising=False)
        try:
            viewer.dims.set_current_step(0, 2)
            wait_until_vispy_image_data_equal(qtbot, sibling_visual, volume[2])
        finally:
            first.events.set_data.disconnect(broken_listener)

    assert first.loaded
    assert sibling.loaded
    assert errors == ['set_data listener failed']


@pytest.mark.usefixtures('_enable_async')
@pytest.mark.parametrize(
    'view_change',
    [
        'force_sync',
        'remove_readd',
        'reorder',
        'toggle_async',
        'auxiliary_refresh',
    ],
)
def test_async_slice_pending_during_view_change(
    make_napari_viewer, qtbot, view_change
):
    viewer = make_napari_viewer()
    volume = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    data = GatedData(volume)
    image = Image(data, contrast_limits=(0, 60))
    visual = setup_viewer_for_async_slicing(viewer, image)
    slicer = viewer._layer_slicer
    with slicer.force_sync():
        viewer.dims.set_current_step(0, 0)
    data.read_started.clear()

    presented = []
    image.events.set_data.connect(
        lambda: presented.append(image._slice.image.raw.copy())
    )
    with data.lock:
        viewer.dims.set_current_step(0, 2)
        assert data.read_started.wait(5)

        if view_change == 'reorder':
            viewer.dims.order = (1, 0, 2)
            expected = volume[:, viewer.dims.current_step[1], :]
        elif view_change == 'remove_readd':
            viewer.layers.remove(image)
            with slicer.force_sync():
                viewer.add_layer(image)
            visual = viewer.window._qt_viewer.layer_to_visual[image]
            expected = volume[viewer.dims.current_step[0]]
        elif view_change == 'toggle_async':
            data.read_started.clear()
            get_settings().experimental.async_ = False
            assert not data.read_started.is_set()
            assert not image.loaded
            expected = volume[2]
        elif view_change == 'auxiliary_refresh':
            image.refresh(data_displayed=False)
            assert not image.loaded
            expected = volume[2]
        else:
            with slicer.force_sync():
                viewer.dims.set_current_step(0, 0)
            expected = volume[0]
        completes_asynchronously = view_change in {
            'reorder',
            'toggle_async',
            'auxiliary_refresh',
        }
        if not completes_asynchronously:
            presented.clear()

    slicer.wait_until_idle(timeout=5)
    QCoreApplication.processEvents()
    if completes_asynchronously:
        assert len(presented) == 1
        np.testing.assert_array_equal(presented[0], expected)
    else:
        assert not presented
    assert image.loaded
    wait_until_vispy_image_data_equal(qtbot, visual, expected)


@pytest.mark.usefixtures('_enable_async')
def test_disabling_async_preserves_queued_data_replacement(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    image = Image(np.zeros((3, 4, 5)), contrast_limits=(0, 1))
    visual = setup_viewer_for_async_slicing(viewer, image)

    image.data = np.ones_like(image.data)
    viewer._layer_slicer.wait_until_idle(timeout=5)
    assert not image.loaded

    get_settings().experimental.async_ = False

    wait_until_vispy_image_data_equal(qtbot, visual, image.data[0])
    assert image.loaded


@pytest.mark.usefixtures('_enable_async')
def test_disabling_async_from_loaded_callback_finishes_presentation(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    volume = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    with viewer._layer_slicer.force_sync():
        first = viewer.add_image(volume, contrast_limits=(0, 60))
        second = viewer.add_image(volume, contrast_limits=(0, 60))
        viewer.dims.set_current_step(0, 0)
    visuals = viewer.window._qt_viewer.layer_to_visual

    def disable_async():
        if first.loaded:
            get_settings().experimental.async_ = False

    first.events.loaded.connect(disable_async)
    viewer.dims.set_current_step(0, 2)

    wait_until_vispy_image_data_equal(qtbot, visuals[first], volume[2])
    wait_until_vispy_image_data_equal(qtbot, visuals[second], volume[2])
    assert not get_settings().experimental.async_


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_revalidates_after_loaded_callback(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    volume = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    image = Image(volume, contrast_limits=(0, 60))
    visual = setup_viewer_for_async_slicing(viewer, image)
    slicer = viewer._layer_slicer
    with slicer.force_sync():
        viewer.dims.set_current_step(0, 0)

    presented = []
    image.events.set_data.connect(
        lambda: presented.append(image._slice.image.raw.copy())
    )

    def replace_in_loaded_callback():
        if image.loaded:
            image.events.loaded.disconnect(replace_in_loaded_callback)
            with slicer.force_sync():
                viewer.dims.set_current_step(0, 0)

    image.events.loaded.connect(replace_in_loaded_callback)
    viewer.dims.set_current_step(0, 2)
    qtbot.waitUntil(lambda: image.loaded)
    assert len(presented) == 1
    np.testing.assert_array_equal(presented[0], volume[0])
    wait_until_vispy_image_data_equal(qtbot, visual, volume[0])


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_from_before_points_removal_not_applied(
    make_napari_viewer, qtbot
):
    """See https://github.com/napari/napari/issues/9046"""
    viewer = make_napari_viewer()
    points = viewer.add_points([[10, 10], [20, 20], [30, 30]])

    exceptions = edit_while_slice_is_pending(
        viewer, qtbot, points, lambda: points.remove([2])
    )

    assert not exceptions
    np.testing.assert_array_equal(points._view_indices, [0, 1])


@pytest.mark.usefixtures('_enable_async')
def test_loaded_observer_removes_point_from_peer(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    image = viewer.add_image(np.zeros((5, 8, 8)), contrast_limits=(0, 1))
    points = viewer.add_points([[1, 2, 2], [3, 4, 4], [3, 5, 5]], size=1)
    qtbot.waitUntil(lambda: image.loaded and points.loaded)

    def remove_point():
        if not image.loaded:
            image.events.loaded.disconnect(remove_point)
            points.remove([2])

    image.events.loaded.connect(remove_point)
    viewer.dims.set_current_step(0, 3)
    qtbot.waitUntil(lambda: image.loaded and points.loaded)
    np.testing.assert_array_equal(points._view_indices, [1])
    np.testing.assert_array_equal(points._view_data, [[4, 4]])


@pytest.mark.usefixtures('_enable_async')
def test_async_points_view_updated_on_removal_before_slicing(
    make_napari_viewer, qtbot
):
    """Removing points updates the view before the new slice is done.

    Until then, hovering over the canvas reads the view.
    See https://github.com/napari/napari/issues/9046
    """
    viewer = make_napari_viewer()
    data = LockableData(np.zeros((5, 40, 40)))
    image = viewer.add_image(
        data, contrast_limits=(0, 1), scale=(1000,) * 3, units=('nm',) * 3
    )
    points = viewer.add_points(
        [[2, 10, 10], [2, 20, 20], [2, 30, 30]], units=('um',) * 3
    )
    viewer.dims.set_point(0, 2000)
    qtbot.waitUntil(lambda: image.loaded and points.loaded)

    # Observers may hit-test as soon as the edit starts a refresh.
    observed = []

    def read_points(event):
        observed.append(points.get_value((2, 20, 20), world=True))

    points.events.loaded.connect(read_points)
    points.events.set_data.connect(read_points)
    with data.lock:
        image.refresh()
        points.selected_data = {2}
        points.remove_selected()

        assert points.loaded
        assert observed == [1]
        np.testing.assert_array_equal(points._view_indices, [0, 1])
        assert points.get_value((2, 20, 20), world=True) == 1

    qtbot.waitUntil(lambda: image.loaded and points.loaded)
    np.testing.assert_array_equal(points._view_indices, [0, 1])


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_from_before_fewer_vectors_not_applied(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    data = np.zeros((5, 2, 2))
    data[:, 0] = np.arange(5)[:, np.newaxis] * 5
    data[:, 1] = 1
    vectors = viewer.add_vectors(data)

    def edit():
        vectors.data = data[:2]
        # The view is updated before the new slice is done.
        np.testing.assert_array_equal(vectors._view_indices, [0, 1])
        assert len(vectors._view_face_color) == 2

    exceptions = edit_while_slice_is_pending(viewer, qtbot, vectors, edit)

    assert not exceptions
    np.testing.assert_array_equal(vectors._view_indices, [0, 1])


@pytest.mark.usefixtures('_enable_async')
def test_async_slice_from_before_image_ndim_change_not_applied(
    make_napari_viewer, qtbot, rng
):
    viewer = make_napari_viewer()
    image = viewer.add_image(rng.random((5, 40, 40)))
    new_data = rng.random((30, 30))

    exceptions = edit_while_slice_is_pending(
        viewer, qtbot, image, lambda: setattr(image, 'data', new_data)
    )

    assert not exceptions
    np.testing.assert_array_equal(image._slice.image.raw, new_data)


@pytest.mark.usefixtures('_enable_async')
def test_async_point_text_listener_during_removal(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    points = viewer.add_points(
        [[10, 10], [20, 20], [30, 30]],
        features={'label': ['a', 'b', 'c']},
        text='{label}',
    )
    observed = []

    def read_points(event):
        QCoreApplication.processEvents()
        observed.append(points.get_value((20, 20)))

    points.text.events.values.connect(read_points)
    exceptions = edit_while_slice_is_pending(
        viewer, qtbot, points, lambda: points.remove([2])
    )
    assert not exceptions
    assert observed == [1]


@pytest.mark.usefixtures('_enable_async')
def test_async_points_paste_discards_completed_slice(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    points = viewer.add_points([[10, 10], [20, 20]])
    qtbot.waitUntil(lambda: points.loaded)
    points.selected_data = {0}
    points._copy_data()

    displayed = []
    points.events.set_data.connect(
        lambda: displayed.append(points._view_indices.tolist())
    )
    exceptions = edit_while_slice_is_pending(
        viewer, qtbot, points, points._paste_data
    )

    assert not exceptions
    assert displayed
    assert all(indices == [0, 1, 2] for indices in displayed)


@pytest.mark.usefixtures('_enable_async')
def test_async_edit_while_navigating(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    data = LockableData(np.zeros((5, 40, 40)))
    image = viewer.add_image(data, contrast_limits=(0, 1))
    points = viewer.add_points([[2, 10, 10], [2, 20, 20], [3, 30, 30]])
    qtbot.waitUntil(lambda: image.loaded and points.loaded)
    with data.lock:
        viewer.dims.set_current_step(0, 3)
        points.remove([0])
        np.testing.assert_array_equal(points._view_indices, [0])
        assert not points.loaded
    qtbot.waitUntil(lambda: image.loaded and points.loaded)
    np.testing.assert_array_equal(points._view_indices, [1])


@pytest.mark.usefixtures('_enable_async')
def test_async_edit_hidden_image_with_pending_slice(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    image = viewer.add_image(np.zeros((4, 5)), contrast_limits=(0, 1))
    new_data = np.ones((4, 5))
    updates = []

    def replace_hidden_data():
        image.visible = False
        image.data = new_data
        image.events.set_data.connect(
            lambda: updates.append(image._slice.image.raw)
        )

    exceptions = edit_while_slice_is_pending(
        viewer, qtbot, image, replace_hidden_data
    )
    assert not exceptions
    assert not updates
    image.visible = True
    qtbot.waitUntil(lambda: image.loaded)
    np.testing.assert_array_equal(image._slice.image.raw, new_data)


def test_callback_emitting_signal_of_deleted_qobject_is_disconnected(qapp):
    class Source(QObject):
        signal = Signal()

        def emit_signal(self):
            self.signal.emit()

    source = Source()
    emitter = EventEmitter(type_name='test')
    emitter.connect(source.emit_signal)

    source.deleteLater()
    QCoreApplication.sendPostedEvents(source, QEvent.Type.DeferredDelete)
    emitter()

    assert not emitter.callbacks


def setup_viewer_for_async_slicing(
    viewer: Viewer,
    layer: Layer,
) -> VispyBaseLayer:
    # Initially force synchronous slicing so any slicing caused
    # by adding the layer finishes before any other slicing starts.
    with viewer._layer_slicer.force_sync():
        # Add the layer and get the corresponding vispy layer.
        layer = viewer.add_layer(layer)
        vispy_layer = viewer.window._qt_viewer.layer_to_visual[layer]

    return vispy_layer


def edit_while_slice_is_pending(viewer, qtbot, layer, edit) -> list:
    """Slice the layer, and edit it after the slice is done but before it is
    applied. Returns the exceptions raised until the layer is loaded again.

    The slicing thread finishes the slice right away, but the main thread
    only applies it when it next processes events, which is after `edit`.
    """
    qtbot.waitUntil(lambda: layer.loaded)
    layer.refresh()
    viewer._layer_slicer.wait_until_idle(timeout=5)
    assert not layer.loaded

    with qtbot.capture_exceptions() as exceptions:
        edit()
        qtbot.waitUntil(lambda: layer.loaded)
    return exceptions


def wait_until_vispy_image_data_equal(
    qtbot, vispy_layer: VispyImageLayer, expected_data: np.ndarray
) -> None:
    def assert_vispy_image_data_equal() -> None:
        node = vispy_layer.node
        data = (
            node._last_data if isinstance(node, VolumeVisual) else node._data
        )
        # Vispy node data may have been post-processed (e.g. through a colormap),
        # so check that values are close rather than exactly equal.
        np.testing.assert_allclose(data, expected_data)

    qtbot.waitUntil(assert_vispy_image_data_equal)


def wait_until_vispy_points_data_equal(
    qtbot, vispy_layer: VispyPointsLayer, expected_data: np.ndarray
) -> None:
    def assert_vispy_points_data_equal() -> None:
        positions = vispy_layer.node._subvisuals[0]._data['a_position']
        # Flip the coordinates because vispy uses xy instead of rc ordering.
        # Also only take the number of dimensions expected since vispy points
        # are always 3D even when displaying 2D slices.
        data = positions[:, -expected_data.shape[1] :: -1]
        np.testing.assert_array_equal(data, expected_data)

    qtbot.waitUntil(assert_vispy_points_data_equal)


def wait_until_vispy_vectors_data_equal(
    qtbot, vispy_layer: VispyVectorsLayer, expected_data: np.ndarray
) -> None:
    def assert_vispy_vectors_data_equal() -> None:
        displayed = expected_data[..., -2:]
        exp_vertices, exp_faces = generate_vector_meshes_2D(
            displayed, 1, 1, 'triangle'
        )
        meshdata = vispy_layer.node._meshdata
        vertices = meshdata.get_vertices()
        faces = meshdata.get_faces()
        # invert for vispy
        np.testing.assert_array_equal(vertices, exp_vertices[..., ::-1])
        np.testing.assert_array_equal(faces, exp_faces)

    qtbot.waitUntil(assert_vispy_vectors_data_equal)


@pytest.fixture
def shapes_scene(_enable_async, make_napari_viewer):
    viewer = make_napari_viewer()
    data = GatedData(
        np.broadcast_to(np.arange(3)[:, None, None], (3, 40, 40)).copy()
    )
    rectangle = np.array([[0, 2, 2], [0, 2, 8], [0, 8, 8], [0, 8, 2]])
    with viewer._layer_slicer.force_sync():
        image = viewer.add_image(data, contrast_limits=(0, 2), rgb=False)
        layer = viewer.add_shapes(
            [rectangle + [z, 0, 0] for z in range(3)],
            shape_type='rectangle',
            features={'label': ['first', 'second', 'third']},
            text='label',
        )
        viewer.dims.set_current_step(0, 0)
    data.read_started.clear()
    return viewer, image, layer


def _deliver_during_edit(viewer):
    viewer._layer_slicer.wait_until_idle(timeout=5)
    QCoreApplication.processEvents()


def test_shapes_drag_during_image_read(shapes_scene):
    viewer, image, layer = shapes_scene
    qt_viewer = viewer.window._qt_viewer
    layer.mode = 'add_rectangle'
    with image.data.lock:
        viewer.dims.set_current_step(0, 1)
        assert image.data.read_started.wait(5)
        assert not layer.loaded
        mouse_press_callbacks(
            layer,
            read_only_mouse_event(type='mouse_press', position=(1, 12, 12)),
        )
        with pytest.raises(RuntimeError, match='Finish the Shapes edit'):
            viewer.wait_until_idle(timeout=0)
        viewer.screenshot(flash=False)
    _deliver_during_edit(viewer)
    viewer.dims.set_current_step(0, 2)
    _deliver_during_edit(viewer)
    layer.events.reload(layer=layer)
    _deliver_during_edit(viewer)
    mouse_move_callbacks(
        layer,
        read_only_mouse_event(
            type='mouse_move', position=(2, 22, 24), is_dragging=True
        ),
    )
    assert image._slice.image.raw[0, 0] == 0
    assert layer._data_view.slice_key[0] == 0
    np.testing.assert_array_equal(layer.data[-1][:, 0], 0)
    np.testing.assert_allclose(layer.data[-1][2], [0, 22, 24])
    visual = qt_viewer.layer_to_visual[layer].node.shape_faces
    np.testing.assert_allclose(
        visual.mesh_data.get_vertices(),
        layer._data_view._mesh.vertices[:, ::-1],
    )
    assert not qt_viewer.canvas.events.draw.blocked()
    assert len(qt_viewer._deferred_slices[0]) == 2
    with pytest.raises(RuntimeError, match='Finish the Shapes edit'):
        viewer.wait_until_idle()
    mouse_release_callbacks(
        layer,
        read_only_mouse_event(type='mouse_release', position=(2, 22, 24)),
    )
    assert image._slice.image.raw[0, 0] == layer._data_view.slice_key[0] == 2
    np.testing.assert_array_equal(layer._view_text, ['third'])
    assert layer.loaded
    assert image.loaded
    assert qt_viewer._deferred_slices is None


@pytest.mark.parametrize(
    'finish', ['escape', 'hide', 'remove', 'switch', 'layout', 'lost']
)
def test_shapes_interrupted_edit(shapes_scene, finish):
    viewer, image, layer = shapes_scene
    layer.mode = 'add_rectangle'
    mouse_press_callbacks(
        layer, read_only_mouse_event(type='mouse_press', position=(0, 12, 12))
    )
    viewer.dims.set_current_step(0, 1)
    _deliver_during_edit(viewer)
    assert image._slice.image.raw[0, 0] == 0
    if finish == 'escape':
        finish_drawing_shape(layer)
    elif finish == 'hide':
        layer.visible = False
    elif finish == 'remove':
        viewer.layers.remove(layer)
    elif finish == 'switch':
        viewer.layers.selection.active = image
    elif finish == 'layout':
        viewer.dims.order = (0, 2, 1)
        assert layer._slice_input.order == (0, 2, 1)
    else:
        next(iter(layer._mouse_drag_gen.values())).close()
    viewer.wait_until_idle(timeout=5)
    assert image._slice.image.raw[0, 0] == 1
    assert layer.loaded
    assert image.loaded
    assert not layer._is_editing
    assert viewer.window._qt_viewer._deferred_slices is None


def test_shapes_accept_live_data_and_transform(shapes_scene, monkeypatch):
    viewer, image, layer = shapes_scene
    with image.data.lock:
        viewer.dims.set_current_step(0, 2)
        assert image.data.read_started.wait(5)
        layer.remove([0])
        layer.face_color = ['red', 'green']
        layer.translate = (1, 0, 0)
        layer.selected_data = {0}
        assert not layer.loaded
        assert layer._data_view.slice_key[0] == 0

    gathers = []
    gather = layer._data_view._update_displayed_triangles

    def record(order):
        gathers.append(threading.current_thread())
        gather(order)

    monkeypatch.setattr(
        layer._data_view, '_update_displayed_triangles', record
    )
    viewer.wait_until_idle(timeout=5)
    assert gathers == [threading.current_thread()]
    assert image._slice.image.raw[0, 0] == 2
    assert layer._data_view.slice_key[0] == 1
    np.testing.assert_array_equal(layer._view_indices, [0])
    np.testing.assert_array_equal(layer._view_text, ['second'])
    np.testing.assert_allclose(layer.face_color[0], [1, 0, 0, 1])
    assert layer._selected_box is not None


def test_shapes_polygon_across_clicks(shapes_scene):
    viewer, image, layer = shapes_scene
    layer.scale = (2, 2, 2)
    layer.translate = (0, 2, 2)
    viewer.wait_until_idle(timeout=5)
    layer.mode = 'add_polygon'
    for z, y, x in [(0, 12, 12), (2, 12, 22), (2, 22, 22)]:
        viewer.dims.set_current_step(0, z)
        _deliver_during_edit(viewer)
        for callback, kind in [
            (mouse_move_callbacks, 'mouse_move'),
            (mouse_press_callbacks, 'mouse_press'),
            (mouse_release_callbacks, 'mouse_release'),
        ]:
            callback(
                layer,
                read_only_mouse_event(
                    type=kind, position=(z, y, x), pos=np.array([x, y])
                ),
            )
        assert image._slice.image.raw[0, 0] == 0
    finish_drawing_shape(layer)
    np.testing.assert_allclose(
        layer.data[-1], [[0, 5, 5], [0, 5, 10], [0, 10, 10]]
    )
    assert layer._data_view.slice_key[0] == 1
    assert image._slice.image.raw[0, 0] == 2


def test_shapes_selection_with_failed_image(shapes_scene, monkeypatch):
    viewer, image, layer = shapes_scene
    layer.mode = 'select'
    layer.scale_factor = 0.01
    mouse_press_callbacks(
        layer, read_only_mouse_event(type='mouse_press', position=(0, 5, 5))
    )
    errors = []

    def fail_read(self, key):
        raise RuntimeError('image unavailable')

    monkeypatch.setattr(GatedData, '__getitem__', fail_read)
    monkeypatch.setattr(
        notification_manager,
        'receive_error',
        lambda typ, err, tb: errors.append(str(err)),
    )
    viewer.dims.set_current_step(0, 1)
    _deliver_during_edit(viewer)
    assert errors == ['image unavailable']
    assert image.loaded
    assert not layer.loaded
    assert layer._data_view.slice_key[0] == 0
    mouse_move_callbacks(
        layer,
        read_only_mouse_event(
            type='mouse_move', position=(1, 9, 9), is_dragging=True
        ),
    )
    mouse_release_callbacks(
        layer, read_only_mouse_event(type='mouse_release', position=(1, 9, 9))
    )
    np.testing.assert_allclose(layer.data[0][0], [0, 6, 6])
    assert layer.loaded
    assert layer._data_view.slice_key[0] == 1
    assert image._slice.image.raw[0, 0] == 0


@pytest.mark.parametrize('delivered', [True, False])
def test_shapes_shutdown_during_drag(shapes_scene, delivered):
    viewer, image, layer = shapes_scene
    layer.mode = 'add_line'
    mouse_press_callbacks(
        layer, read_only_mouse_event(type='mouse_press', position=(0, 12, 12))
    )
    viewer.dims.set_current_step(0, 1)
    if delivered:
        _deliver_during_edit(viewer)
    viewer.close()
    assert image.loaded
    assert layer.loaded
    assert not layer._is_editing


def test_shapes_mixed_dimensions_and_stale_layout(shapes_scene):
    viewer, image, layer = shapes_scene
    overlay = viewer.add_shapes(
        [np.array([[2, 2], [4, 4]])], shape_type='line'
    )
    viewer.wait_until_idle(timeout=5)
    viewer.dims.set_current_step(0, 1)
    viewer._layer_slicer.wait_until_idle(timeout=5)
    assert not layer.loaded
    viewer.dims.ndisplay = 3
    assert layer._data_view._mesh.vertices.shape[1] == 3
    assert layer.loaded
    viewer.wait_until_idle(timeout=5)
    assert layer._slice_input.ndisplay == 3
    assert overlay._slice_input.ndisplay == 3
    np.testing.assert_array_equal(layer._view_indices, [0, 1, 2])
    np.testing.assert_array_equal(overlay._view_indices, [0])
    viewer.dims.ndisplay = 2
    viewer.dims.set_current_step(0, 2)
    viewer.wait_until_idle(timeout=5)
    assert image._slice.image.raw[0, 0] == layer._data_view.slice_key[0] == 2
    np.testing.assert_array_equal(overlay._view_indices, [0])


@pytest.mark.parametrize('action', ['hide', 'remove'])
def test_shapes_discard_held_sibling(shapes_scene, action):
    viewer, image, layer = shapes_scene
    layer.mode = 'select'
    mouse_press_callbacks(
        layer, read_only_mouse_event(type='mouse_press', position=(0, 5, 5))
    )
    viewer.dims.set_current_step(0, 1)
    _deliver_during_edit(viewer)
    assert not image.loaded
    if action == 'hide':
        image.visible = False
    else:
        viewer.layers.remove(image)
    assert image.loaded
    assert image._slice.image.raw[0, 0] == 0
    mouse_release_callbacks(
        layer, read_only_mouse_event(type='mouse_release', position=(1, 5, 5))
    )
    viewer.wait_until_idle(timeout=5)
    assert layer.loaded
    assert layer._data_view.slice_key[0] == 1


def test_shapes_wait_allows_current_image_reload(shapes_scene):
    viewer, image, layer = shapes_scene
    layer.mode = 'select'
    mouse_press_callbacks(
        layer, read_only_mouse_event(type='mouse_press', position=(0, 5, 5))
    )
    image.refresh()
    viewer.wait_until_idle(timeout=5)
    assert image.loaded
    assert layer._is_editing
    mouse_release_callbacks(
        layer, read_only_mouse_event(type='mouse_release', position=(0, 5, 5))
    )


def _navigate(viewer, step):
    viewer.dims.set_current_step(0, step)
    viewer.wait_until_idle(timeout=5)


@pytest.fixture
def static_shapes(shapes_scene):
    viewer, image, _ = shapes_scene
    with viewer._layer_slicer.force_sync():
        layer = viewer.add_shapes(
            [np.array([[2, 2], [12, 12]])],
            shape_type='rectangle',
            face_color='red',
        )
    for step in (1, 2, 0):
        _navigate(viewer, step)
    image.data.read_started.clear()
    visual = viewer.window._qt_viewer.layer_to_visual[layer]
    return viewer, image, layer, visual


def test_static_shapes_notifications(static_shapes, monkeypatch):
    viewer, image, layer, visual = static_shapes
    uploads = Mock(wraps=visual.node.shape_faces.set_data)
    rasterize = Mock(wraps=layer._data_view.to_colors)
    monkeypatch.setattr(visual.node.shape_faces, 'set_data', uploads)
    monkeypatch.setattr(layer._data_view, 'to_colors', rasterize)
    notifications = []

    def record(event):
        notifications.append((event.type, layer.loaded))

    for name in ('loaded', 'set_data', 'thumbnail', 'highlight'):
        getattr(layer.events, name).connect(record)
    original = layer.thumbnail.copy()
    layer.thumbnail[:] = 0
    _navigate(viewer, 1)
    assert image._slice.image.raw[0, 0] == 1
    assert notifications == [
        ('loaded', False),
        ('loaded', True),
        ('set_data', True),
        ('thumbnail', True),
        ('highlight', True),
    ]
    np.testing.assert_array_equal(layer.thumbnail, original)
    uploads.assert_not_called()
    rasterize.assert_not_called()

    # In-place edits need no event to invalidate the relevant snapshot.
    layer.face_color[0] = [0, 1, 0, 1]
    _navigate(viewer, 2)
    rasterize.assert_called_once()
    assert not np.array_equal(layer.thumbnail, original)
    uploads.assert_not_called()
    layer.refresh()
    uploads.assert_called_once()
    assert rasterize.call_count == 2


def test_static_shapes_callbacks(static_shapes, monkeypatch):
    viewer, _, layer, visual = static_shapes
    uploads = Mock(wraps=visual.node.shape_faces.set_data)
    monkeypatch.setattr(visual.node.shape_faces, 'set_data', uploads)
    mesh = layer._data_view._mesh

    def move_on_load():
        if layer.loaded:
            mesh.vertices[:, 0] += 1

    layer.events.loaded.connect(move_on_load)

    def recolor_on_data():
        layer.face_color[0] = [0, 0, 1, 1]

    layer.events.set_data.connect(recolor_on_data)
    _navigate(viewer, 1)
    uploads.assert_called_once()
    np.testing.assert_array_equal(
        uploads.call_args.kwargs['vertices'], mesh.vertices[:, ::-1]
    )
    assert layer.thumbnail[..., 2].max() == 255
    assert layer.thumbnail[..., 0].max() == 0


def test_static_shapes_reload_in_waiting_view(static_shapes, monkeypatch):
    viewer, image, layer, visual = static_shapes
    uploads = Mock(wraps=visual.node.shape_faces.set_data)
    monkeypatch.setattr(visual.node.shape_faces, 'set_data', uploads)
    with image.data.lock:
        # Keep the first group active so that the reload merges into the
        # waiting full view even with two workers.
        viewer.dims.set_current_step(0, 1)
        assert image.data.read_started.wait(5)
        viewer.dims.set_current_step(0, 2)
        layer.events.reload(layer=layer)
        assert not layer.loaded
    viewer.wait_until_idle(timeout=5)
    assert layer.loaded
    assert image._slice.image.raw[0, 0] == 2
    assert uploads.called


def test_static_shapes_wait_during_selection(static_shapes):
    viewer, image, layer, _ = static_shapes
    layer.mode = 'select'
    with image.data.lock:
        viewer.dims.set_current_step(0, 1)
        assert image.data.read_started.wait(5)
        assert not layer.loaded
        mouse_press_callbacks(
            layer,
            read_only_mouse_event(type='mouse_press', position=(1, 3, 3)),
        )
        with pytest.raises(RuntimeError, match='Finish the Shapes edit'):
            viewer.wait_until_idle(timeout=0)
        viewer.screenshot(flash=False)
    _deliver_during_edit(viewer)
    assert image._slice.image.raw[0, 0] == 0
    mouse_release_callbacks(
        layer, read_only_mouse_event(type='mouse_release', position=(1, 3, 3))
    )
    viewer.wait_until_idle(timeout=5)
    assert layer.loaded
    assert image._slice.image.raw[0, 0] == 1


def test_static_shapes_recover_after_failure(static_shapes, monkeypatch):
    viewer, _, layer, visual = static_shapes
    state = layer._slicing_state
    request = state._make_slice_request

    def fail(dims):
        def read():
            raise RuntimeError('failed overlay')

        read.id = request(dims).id
        return read

    errors = Mock()
    monkeypatch.setattr(notification_manager, 'receive_error', errors)
    monkeypatch.setattr(state, '_make_slice_request', fail)
    _navigate(viewer, 1)
    errors.assert_called_once()
    assert layer.loaded
    monkeypatch.setattr(state, '_make_slice_request', request)
    uploads = Mock(wraps=visual.node.shape_faces.set_data)
    monkeypatch.setattr(visual.node.shape_faces, 'set_data', uploads)
    _navigate(viewer, 2)
    uploads.assert_called_once()


@pytest.mark.usefixtures('_enable_async')
def test_static_surface_in_place(make_napari_viewer, monkeypatch):
    viewer = make_napari_viewer(ndisplay=3)
    vertices = np.array(
        [[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=np.float32
    )
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    values = np.arange(4, dtype=np.float32)
    with viewer._layer_slicer.force_sync():
        viewer.add_image(
            np.zeros((2, 4, 4, 4)), rgb=False, contrast_limits=(0, 1)
        )
        layer = viewer.add_surface(
            (vertices, faces, values), contrast_limits=(0, 4)
        )
    for step in (1, 0, 1):
        _navigate(viewer, step)
    visual = viewer.window._qt_viewer.layer_to_visual[layer]
    updates = Mock(wraps=visual.node.mesh_data_changed)
    monkeypatch.setattr(visual.node, 'mesh_data_changed', updates)
    _navigate(viewer, 0)
    updates.assert_not_called()
    for step, array in [(1, values), (0, faces), (1, vertices)]:
        array[[0, 1]] = array[[1, 0]]
        _navigate(viewer, step)
        assert updates.called
        updates.reset_mock()
        mesh = visual.node.mesh_data
        np.testing.assert_array_equal(mesh.get_vertices(), vertices[:, ::-1])
        np.testing.assert_array_equal(mesh.get_faces(), faces[:, ::-1])
        np.testing.assert_array_equal(mesh.get_vertex_values(), values)
    layer.refresh()
    viewer.wait_until_idle(timeout=5)
    assert updates.called


def test_static_shapes_visibility_style_and_layout(static_shapes, monkeypatch):
    viewer, image, layer, visual = static_shapes
    uploads = Mock(wraps=visual.node.shape_faces.set_data)
    monkeypatch.setattr(visual.node.shape_faces, 'set_data', uploads)
    with image.data.lock:
        viewer.dims.set_current_step(0, 1)
        assert image.data.read_started.wait(5)
        layer.visible = False
    viewer.wait_until_idle(timeout=5)
    uploads.assert_not_called()
    layer.visible = True
    viewer.wait_until_idle(timeout=5)
    assert uploads.called
    layer.face_color = 'blue'
    layer.translate = (2, 4)
    layer.scale = (3, 5)
    layer.selected_data = {0}
    _navigate(viewer, 2)
    assert visual.node.shape_highlights.visible
    assert layer.thumbnail[..., 2].max() == 255
    matrix = visual.node.transform.matrix.copy()
    _navigate(viewer, 0)
    np.testing.assert_array_equal(visual.node.transform.matrix, matrix)
    assert visual.node.shape_highlights.visible
    uploads.reset_mock()
    viewer.dims.order = (0, 2, 1)
    viewer.wait_until_idle(timeout=5)
    assert uploads.called
    assert layer._slice_input.order == (1, 0)


def test_static_shapes_units_and_forced_update(static_shapes, monkeypatch):
    viewer, _, layer, visual = static_shapes
    uploads = Mock(wraps=visual.node.shape_faces.set_data)
    monkeypatch.setattr(visual.node.shape_faces, 'set_data', uploads)
    viewer._layer_slicer.submit(
        layers=[layer], dims=viewer.dims, force=True, view_update=True
    )
    viewer.wait_until_idle(timeout=5)
    uploads.assert_called_once()
    layer.units = ('nm', 'nm')
    _navigate(viewer, 1)
    matrix = visual.node.transform.matrix.copy()
    _navigate(viewer, 2)
    np.testing.assert_array_equal(visual.node.transform.matrix, matrix)
    assert layer._slice_input.world_units == viewer.dims.units


def test_static_shapes_skip_unchanged_inputs(static_shapes, monkeypatch):
    from napari._vispy.layers.base import _MeshSnapshot

    viewer, _, layer, visual = static_shapes

    def unexpected(*args, **kwargs):
        pytest.fail('Recomputed an unchanged static Shapes input')

    monkeypatch.setattr(_MeshSnapshot, 'matches', unexpected)
    monkeypatch.setattr(visual, '_on_matrix_change', unexpected)
    monkeypatch.setattr(visual, '_update_text', unexpected)
    monkeypatch.setattr(visual, '_on_highlight_change_impl', unexpected)
    monkeypatch.setattr(layer, '_prepare_thumbnail', unexpected)
    monkeypatch.setattr(visual.node.shape_faces, 'set_data', unexpected)
    _navigate(viewer, 1)
    _navigate(viewer, 2)


def test_static_shapes_retained_views(static_shapes, monkeypatch):
    viewer, _, layer, visual = static_shapes
    mesh = layer._data_view._mesh
    column = mesh.vertices[:, 0]
    colors = mesh.displayed_triangles_colors
    # Establish a snapshot after exposing the writable arrays.
    _navigate(viewer, 1)
    uploads = Mock(wraps=visual.node.shape_faces.set_data)
    monkeypatch.setattr(visual.node.shape_faces, 'set_data', uploads)
    _navigate(viewer, 2)
    uploads.assert_not_called()

    column += 1
    _navigate(viewer, 0)
    uploads.assert_called_once()
    np.testing.assert_array_equal(
        uploads.call_args.kwargs['vertices'][:, 1], column
    )
    colors[0] = [0, 0, 1, 1]
    _navigate(viewer, 1)
    assert uploads.call_count == 2
    np.testing.assert_array_equal(
        uploads.call_args.kwargs['face_colors'], colors
    )


def test_static_shapes_mesh_edits(static_shapes, monkeypatch):
    viewer, _, layer, visual = static_shapes
    uploads = Mock(wraps=visual.node.shape_faces.set_data)
    monkeypatch.setattr(visual.node.shape_faces, 'set_data', uploads)
    view = layer._data_view
    before = visual.node.shape_faces.mesh_data.get_vertices().copy()
    view.shift(0, np.array([1, 2]))
    _navigate(viewer, 1)
    uploads.assert_called_once()
    np.testing.assert_allclose(
        uploads.call_args.kwargs['vertices'], before + [2, 1]
    )

    green = np.array([0, 1, 0, 1], dtype=np.float32)
    view.update_face_color(0, green, update=False)
    _navigate(viewer, 2)
    assert uploads.call_count == 2
    np.testing.assert_array_equal(
        uploads.call_args.kwargs['face_colors'][0], green
    )
    _navigate(viewer, 0)
    assert uploads.call_count == 2


def test_static_shapes_visible_text_and_selection(static_shapes, monkeypatch):
    viewer, _, layer, visual = static_shapes
    layer.features = {'name': ['label']}
    layer.text = 'name'
    layer.mode = 'select'
    layer.selected_data = {0}
    update = Mock(wraps=visual._update_text)
    monkeypatch.setattr(visual, '_update_text', update)
    _navigate(viewer, 1)
    update.assert_called()
    assert visual.node.text.visible
    assert visual.node.shape_highlights.visible


def test_static_shapes_transform_during_delivery(static_shapes, monkeypatch):
    viewer, _, layer, visual = static_shapes
    uploads = Mock(wraps=visual.node.shape_faces.set_data)
    monkeypatch.setattr(visual.node.shape_faces, 'set_data', uploads)

    def translate_on_load():
        if layer.loaded:
            layer._transforms['data2physical'].translate = (3, 5)

    layer.events.loaded.connect(translate_on_load)
    _navigate(viewer, 1)
    np.testing.assert_array_equal(visual.node.transform.matrix[-1, :2], [5, 3])
    uploads.assert_not_called()
