import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass, field
from threading import Event, RLock, current_thread, main_thread
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from napari._tests.utils import DEFAULT_TIMEOUT_SECS, LockableData
from napari.components import Dims, _layer_slicer
from napari.components._layer_slicer import _LayerSlicer, _pool_threads
from napari.layers import Image, Labels, Points
from napari.utils.notifications import notification_manager

if TYPE_CHECKING:
    import weakref

# The following fakes are used to control execution of slicing across
# multiple threads, while also allowing us to mimic real classes
# (like layers) in the code base. This allows us to assert state and
# conditions that may only be temporarily true at different stages of
# an asynchronous task.


@dataclass(frozen=True)
class FakeSliceResponse:
    id: int


@dataclass(frozen=True)
class FakeSliceRequest:
    id: int
    lock: RLock

    def __call__(self) -> FakeSliceResponse:
        assert current_thread() != main_thread()
        with self.lock:
            return FakeSliceResponse(id=self.id)


class FakeAsyncLayer:
    def __init__(self) -> None:
        self._last_slice_id: int = 0
        self._slice_request_count: int = 0
        self.slice_count: int = 0
        self.loaded: bool = True
        self.visible: bool = True
        self.lock: RLock = RLock()

    def _make_slice_request(self, dims: Dims) -> FakeSliceRequest:
        assert current_thread() == main_thread()
        self._slice_request_count += 1
        return FakeSliceRequest(id=self._slice_request_count, lock=self.lock)

    def _update_slice_response(self, response: FakeSliceResponse):
        self.slice_count = response.id

    def _slice_dims(self, *args, **kwargs) -> None:
        self.slice_count += 1

    def _set_unloaded_slice_id(self, slice_id: int) -> None:
        self._last_slice_id = slice_id
        self.loaded = False

    def _update_loaded_slice_id(self, slice_id: int) -> None:
        if self._last_slice_id == slice_id:
            self.loaded = True

    @property
    def _slicing_state(self):
        return self


class FakeSyncLayer:
    def __init__(self) -> None:
        self.slice_count: int = 0
        self.visible: bool = True

    def _slice_dims(self, *args, **kwargs) -> None:
        self.slice_count += 1

    @property
    def _slicing_state(self):
        return self


@pytest.fixture
def layer_slicer():
    layer_slicer = _LayerSlicer()
    layer_slicer._force_sync = False
    yield layer_slicer
    layer_slicer.shutdown()


def test_submit_with_one_async_layer_no_block(layer_slicer):
    layer = FakeAsyncLayer()

    [future] = layer_slicer.submit(layers=[layer], dims=Dims())

    assert _wait_for_response(future)[layer].id == 1
    assert _wait_for_response(future)[layer].id == 1


def test_submit_with_multiple_async_layer_no_block(layer_slicer):
    layer1 = FakeAsyncLayer()
    layer2 = FakeAsyncLayer()

    future1, future2 = layer_slicer.submit(
        layers=[layer1, layer2], dims=Dims()
    )

    assert list(_wait_for_response(future1)) == [layer1]
    assert list(_wait_for_response(future2)) == [layer2]
    assert _wait_for_response(future1)[layer1].id == 1
    assert _wait_for_response(future2)[layer2].id == 1


def test_submit_emits_ready_event_when_done(layer_slicer):
    layer = FakeAsyncLayer()
    event_result = None

    def on_done(event):
        nonlocal event_result
        event_result = event.value

    layer_slicer.events.ready.connect(on_done)

    [future] = layer_slicer.submit(layers=[layer], dims=Dims())
    actual_result = _wait_for_result(future)

    assert actual_result == event_result


def test_submit_with_one_sync_layer(layer_slicer):
    layer = FakeSyncLayer()
    assert layer.slice_count == 0

    futures = layer_slicer.submit(layers=[layer], dims=Dims())

    assert layer.slice_count == 1
    assert futures == []


def test_submit_with_multiple_sync_layer(layer_slicer):
    layer1 = FakeSyncLayer()
    layer2 = FakeSyncLayer()
    assert layer1.slice_count == 0
    assert layer2.slice_count == 0

    futures = layer_slicer.submit(layers=[layer1, layer2], dims=Dims())

    assert layer1.slice_count == 1
    assert layer2.slice_count == 1
    assert futures == []


def test_submit_with_mixed_layers(layer_slicer):
    layer1 = FakeAsyncLayer()
    layer2 = FakeSyncLayer()
    assert layer1.slice_count == 0
    assert layer2.slice_count == 0

    [future] = layer_slicer.submit(layers=[layer1, layer2], dims=Dims())

    assert layer2.slice_count == 1
    assert _wait_for_response(future)[layer1].id == 1
    assert layer2 not in _wait_for_response(future)


def test_submit_lock_blocking(layer_slicer):
    dims = Dims()
    layer = FakeAsyncLayer()

    assert layer.slice_count == 0
    with layer.lock:
        [blocked] = layer_slicer.submit(layers=[layer], dims=dims)
        assert not blocked.done()

    assert _wait_for_response(blocked)[layer].id == 1


def test_submit_multiple_calls_cancels_pending(layer_slicer):
    dims = Dims()
    layer = FakeAsyncLayer()

    with layer.lock:
        [blocked] = layer_slicer.submit(layers=[layer], dims=dims)
        _wait_until_running(blocked)
        [pending] = layer_slicer.submit(layers=[layer], dims=dims)
        assert not pending.running()
        layer_slicer.submit(layers=[layer], dims=dims)
        assert not blocked.done()

    assert pending.cancelled()


def test_submit_cancels_pending_tasks_of_each_layer(layer_slicer):
    dims = Dims()
    layer1 = FakeAsyncLayer()
    layer2 = FakeAsyncLayer()

    with layer1.lock, layer2.lock:
        reading, _ = layer_slicer.submit(layers=[layer1, layer2], dims=dims)
        _wait_until_running(reading)
        # Each layer is being read, so its next request waits.
        [pending1] = layer_slicer.submit(layers=[layer1], dims=dims)
        [pending2] = layer_slicer.submit(layers=[layer2], dims=dims)
        layer_slicer.submit(layers=[layer1, layer2], dims=dims)

    assert pending1.cancelled()
    assert pending2.cancelled()


def test_submit_one_layer_cancels_only_its_pending_task(layer_slicer):
    dims = Dims()
    layer1 = FakeAsyncLayer()
    layer2 = FakeAsyncLayer()

    with layer1.lock:
        [reading] = layer_slicer.submit(layers=[layer1], dims=dims)
        _wait_until_running(reading)
        # The group waits for layer1. A newer request of layer1 replaces
        # its request in the group and keeps layer2's.
        pending1, pending2 = layer_slicer.submit(
            layers=[layer1, layer2], dims=dims
        )
        layer_slicer.submit(layers=[layer1], dims=dims)

    assert pending1.cancelled()
    assert _wait_for_response(pending2)[layer2].id == 1


def test_submit_mixed_allows_sync_to_run(layer_slicer):
    """ensure that a blocked async slice doesn't block sync slicing"""
    dims = Dims()
    layer1 = FakeAsyncLayer()
    layer2 = FakeSyncLayer()
    with layer1.lock:
        [blocked] = layer_slicer.submit(layers=[layer1], dims=dims)
        layer_slicer.submit(layers=[layer2], dims=dims)
        assert layer2.slice_count == 1
        assert not blocked.done()

    assert _wait_for_response(blocked)[layer1].id == 1


def test_submit_mixed_allows_sync_to_run_one_slicer_call(layer_slicer):
    """ensure that a blocked async slice doesn't block sync slicing"""
    dims = Dims()
    layer1 = FakeAsyncLayer()
    layer2 = FakeSyncLayer()
    with layer1.lock:
        [blocked] = layer_slicer.submit(layers=[layer1, layer2], dims=dims)

        assert layer2.slice_count == 1
        assert not blocked.done()

    assert _wait_for_response(blocked)[layer1].id == 1


def test_submit_with_multiple_async_layer_with_all_locked(
    layer_slicer,
):
    """ensure that if only all layers are locked, none continue"""
    dims = Dims()
    layer1 = FakeAsyncLayer()
    layer2 = FakeAsyncLayer()

    with layer1.lock, layer2.lock:
        blocked1, blocked2 = layer_slicer.submit(
            layers=[layer1, layer2], dims=dims
        )
        assert not blocked1.done()
        assert not blocked2.done()

    assert _wait_for_response(blocked1)[layer1].id == 1
    assert _wait_for_response(blocked2)[layer2].id == 1


def test_submit_task_to_layers_lock(layer_slicer):
    """ensure that if only one layer has a lock, the non-locked layer
    can continue"""
    dims = Dims()
    layer = FakeAsyncLayer()

    with layer.lock:
        [task] = layer_slicer.submit(layers=[layer], dims=dims)
        assert task in layer_slicer._unfinished

    assert _wait_for_response(task)[layer].id == 1
    assert task not in layer_slicer._unfinished


def test_submit_exception_main_thread(layer_slicer):
    """Exception is raised on the main thread from an error on the main
    thread immediately when the task is created."""

    class FakeAsyncLayerError(FakeAsyncLayer):
        def _make_slice_request(self, dims) -> FakeSliceRequest:
            raise RuntimeError('_make_slice_request')

    layer = FakeAsyncLayerError()
    with pytest.raises(RuntimeError, match='_make_slice_request'):
        layer_slicer.submit(layers=[layer], dims=Dims())


def test_submit_exception_subthread_on_result(layer_slicer, monkeypatch):
    """Exception is raised on the main thread from an error on a subthread
    only after result is called, not upon submission of the task."""
    errors = []

    def _record_error(exctype, value, traceback, thread=None):
        errors.append((exctype, value))

    monkeypatch.setattr(notification_manager, 'receive_error', _record_error)

    @dataclass(frozen=True)
    class FakeSliceRequestError(FakeSliceRequest):
        def __call__(self) -> FakeSliceResponse:
            assert current_thread() != main_thread()
            raise RuntimeError('FakeSliceRequestError')

    class FakeAsyncLayerError(FakeAsyncLayer):
        def _make_slice_request(self, dims: Dims) -> FakeSliceRequestError:
            self._slice_request_count += 1
            return FakeSliceRequestError(
                id=self._slice_request_count, lock=self.lock
            )

    layer = FakeAsyncLayerError()
    [future] = layer_slicer.submit(layers=[layer], dims=Dims())

    done, _ = wait([future], timeout=DEFAULT_TIMEOUT_SECS)
    assert done, 'Test future did not complete within timeout.'
    with pytest.raises(RuntimeError, match='FakeSliceRequestError'):
        _wait_for_response(future)
    assert layer.loaded
    assert len(errors) == 1
    assert errors[0][0] is RuntimeError
    assert str(errors[0][1]) == 'FakeSliceRequestError'


def test_wait_until_idle(layer_slicer, single_threaded_executor):
    dims = Dims()
    layer = FakeAsyncLayer()

    with layer.lock:
        [slice_future] = layer_slicer.submit(layers=[layer], dims=dims)
        _wait_until_running(slice_future)
        # The slice task has started, but has not finished yet
        # because we are holding the layer's slicing lock.
        assert len(layer_slicer._unfinished) > 0
        # We can't call wait_until_idle on this thread because we're
        # holding the layer's slice lock, so submit it to be executed
        # on another thread and also wait for it to start.
        wait_future = single_threaded_executor.submit(
            layer_slicer.wait_until_idle,
            timeout=DEFAULT_TIMEOUT_SECS,
        )
        _wait_until_running(wait_future)

    _wait_for_result(wait_future)
    assert len(layer_slicer._unfinished) == 0


def test_force_sync_on_sync_layer(layer_slicer):
    layer = FakeSyncLayer()

    with layer_slicer.force_sync():
        assert layer_slicer._force_sync
        futures = layer_slicer.submit(layers=[layer], dims=Dims())

    assert layer.slice_count == 1
    assert futures == []
    assert not layer_slicer._force_sync


def test_force_sync_on_async_layer(layer_slicer):
    layer = FakeAsyncLayer()

    with layer_slicer.force_sync():
        assert layer_slicer._force_sync
        futures = layer_slicer.submit(layers=[layer], dims=Dims())

    assert layer.slice_count == 1
    assert futures == []


def test_submit_with_one_3d_image(layer_slicer):
    np.random.seed(0)
    data = np.random.rand(8, 7, 6)
    lockable_data = LockableData(data)
    layer = Image(data=lockable_data, multiscale=False)
    dims = Dims(
        ndim=3,
        ndisplay=2,
        range=((0, 8, 1), (0, 7, 1), (0, 6, 1)),
        point=(2, 0, 0),
    )

    with lockable_data.lock:
        [future] = layer_slicer.submit(layers=[layer], dims=dims)
        assert not future.done()
    layer_result = _wait_for_response(future)[layer]
    np.testing.assert_equal(layer_result.image.view, data[2, :, :])


def test_submit_with_3d_labels(layer_slicer):
    np.random.seed(0)
    data = np.random.randint(20, size=(8, 7, 6))
    lockable_data = LockableData(data)
    layer = Labels(lockable_data, multiscale=False)
    dims = Dims(
        ndim=3,
        ndisplay=2,
        range=((0, 8, 1), (0, 7, 1), (0, 6, 1)),
        point=(2, 0, 0),
    )

    with lockable_data.lock:
        [future] = layer_slicer.submit(layers=[layer], dims=dims)
        assert not future.done()

    layer_result = _wait_for_response(future)[layer]
    np.testing.assert_equal(layer_result.image.view, data[2, :, :])


def test_submit_with_one_3d_points(layer_slicer):
    """ensure that async slicing of points does not block"""
    np.random.seed(0)
    num_points = 100
    data = np.rint(2.0 * np.random.rand(num_points, 3))
    layer = Points(data=data)

    # Note: We are directly accessing and locking the _data of layer. This
    #       forces a block to ensure that the async slicing call returns
    #       before slicing is complete.
    lockable_internal_data = LockableData(layer._data)
    layer._data = lockable_internal_data
    dims = Dims(
        ndim=3,
        ndisplay=2,
        range=((0, 3, 1), (0, 3, 1), (0, 3, 1)),
        point=(1, 0, 0),
    )

    with lockable_internal_data.lock:
        [future] = layer_slicer.submit(layers=[layer], dims=dims)
        assert not future.done()


def test_submit_after_shutdown_raises():
    layer_slicer = _LayerSlicer()
    layer_slicer._force_sync = False
    layer_slicer.shutdown()
    with pytest.raises(RuntimeError):
        layer_slicer.submit(layers=[FakeAsyncLayer()], dims=Dims())


def _record_ready(layer_slicer: _LayerSlicer) -> list[dict]:
    frames = []
    layer_slicer.events.ready.connect(
        lambda event: frames.append(
            {weak(): response.id for weak, response in event.value.items()}
        )
    )
    return frames


def test_frame_emitted_once_every_layer_is_read(layer_slicer):
    layer1 = FakeAsyncLayer()
    layer2 = FakeAsyncLayer()
    frames = _record_ready(layer_slicer)

    with layer2.lock:
        future1, future2 = layer_slicer.submit(
            layers=[layer1, layer2], dims=Dims()
        )
        # One worker reads layer1 first, then waits for layer2.
        _wait_until_running(future2)
        assert not future1.done()
        assert frames == []

    _wait_for_result(future1)
    assert frames == [{layer1: 1, layer2: 1}]


def test_requests_while_reading_form_the_next_frame(layer_slicer):
    layer1 = FakeAsyncLayer()
    layer2 = FakeAsyncLayer()
    frames = _record_ready(layer_slicer)

    with layer1.lock:
        first1, first2 = layer_slicer.submit(
            layers=[layer1, layer2], dims=Dims()
        )
        _wait_until_running(first1)
        second1, second2 = layer_slicer.submit(
            layers=[layer1, layer2], dims=Dims()
        )
        [third1] = layer_slicer.submit(layers=[layer1], dims=Dims())
        # The frame being read keeps its requests. A newer request replaces
        # its layer's request in the next frame.
        assert second1.cancelled()
        assert not first2.cancelled()
        assert not second2.cancelled()

    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert frames == [{layer1: 1, layer2: 1}, {layer1: 3, layer2: 2}]
    assert _wait_for_response(third1)[layer1].id == 3


def test_failed_read_does_not_hold_its_frame(layer_slicer, monkeypatch):
    errors = []
    monkeypatch.setattr(
        notification_manager,
        'receive_error',
        lambda exctype, value, tb, thread=None: errors.append(value),
    )

    @dataclass(frozen=True)
    class FailingRequest(FakeSliceRequest):
        def __call__(self) -> FakeSliceResponse:
            raise RuntimeError('read failed')

    class FailingLayer(FakeAsyncLayer):
        def _make_slice_request(self, dims: Dims) -> FailingRequest:
            self._slice_request_count += 1
            return FailingRequest(id=self._slice_request_count, lock=self.lock)

    failing = FailingLayer()
    layer = FakeAsyncLayer()
    frames = _record_ready(layer_slicer)

    failed, ok = layer_slicer.submit(layers=[failing, layer], dims=Dims())
    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)

    assert frames == [{layer: 1}]
    with pytest.raises(RuntimeError, match='read failed'):
        failed.result()
    assert _wait_for_response(ok)[layer].id == 1
    assert failing.loaded
    assert [str(error) for error in errors] == ['read failed']

    [again] = layer_slicer.submit(layers=[layer], dims=Dims())
    assert _wait_for_response(again)[layer].id == 2


def test_frame_block_reads_separate_submits_together(layer_slicer):
    layer1 = FakeAsyncLayer()
    layer2 = FakeAsyncLayer()
    frames = _record_ready(layer_slicer)

    with layer_slicer.frame():
        [future1] = layer_slicer.submit(layers=[layer1], dims=Dims())
        layer_slicer.submit(layers=[layer2], dims=Dims())
        time.sleep(0.05)
        assert not future1.running()
        assert not future1.done()

    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert frames == [{layer1: 1, layer2: 1}]


def test_wait_until_idle_in_frame_block_starts_held_requests(layer_slicer):
    layer = FakeAsyncLayer()

    with layer_slicer.frame():
        [future] = layer_slicer.submit(layers=[layer], dims=Dims())
        layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
        assert _wait_for_response(future)[layer].id == 1


def test_shutdown_cancels_waiting_frame(single_threaded_executor):
    layer_slicer = _LayerSlicer()
    layer_slicer._force_sync = False
    layer = FakeAsyncLayer()

    with layer.lock:
        [reading] = layer_slicer.submit(layers=[layer], dims=Dims())
        _wait_until_running(reading)
        [waiting] = layer_slicer.submit(layers=[layer], dims=Dims())
        shutdown = single_threaded_executor.submit(layer_slicer.shutdown)
        _wait_until_running(shutdown)
        while not layer_slicer._shutdown:
            time.sleep(0.01)

    _wait_for_result(shutdown)
    assert waiting.cancelled()
    assert _wait_for_response(reading)[layer].id == 1
    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)


def test_groups_of_different_layers_do_not_wait_for_each_other(
    layer_slicer,
):
    slow = FakeAsyncLayer()
    fast = FakeAsyncLayer()
    frames = _record_ready(layer_slicer)

    with slow.lock:
        [slow_read] = layer_slicer.submit(layers=[slow], dims=Dims())
        _wait_until_running(slow_read)
        [fast_read] = layer_slicer.submit(layers=[fast], dims=Dims())
        assert _wait_for_response(fast_read)[fast].id == 1
        assert frames == [{fast: 1}]

    assert _wait_for_response(slow_read)[slow].id == 1
    assert frames == [{fast: 1}, {slow: 1}]


def test_group_waits_for_the_groups_of_its_layers(layer_slicer):
    layer1 = FakeAsyncLayer()
    layer2 = FakeAsyncLayer()
    frames = _record_ready(layer_slicer)

    with layer1.lock:
        [first] = layer_slicer.submit(layers=[layer1], dims=Dims())
        _wait_until_running(first)
        # layer2 is free but waits with layer1, so both show the same step.
        _, second2 = layer_slicer.submit(layers=[layer1, layer2], dims=Dims())
        time.sleep(0.05)
        assert not second2.running()

    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert frames == [{layer1: 1}, {layer1: 2, layer2: 1}]


def test_group_takes_newer_requests_until_a_read_slot_is_free(
    layer_slicer, monkeypatch
):
    """With every read slot busy, a group of a free layer still waits, so a
    newer request replaces its request instead of being read after it."""
    slow = FakeAsyncLayer()
    other = FakeAsyncLayer()
    frames = _record_ready(layer_slicer)
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(layer_slicer, '_executor', executor)
        monkeypatch.setattr(layer_slicer, '_max_reads', 1)
        with slow.lock:
            [reading] = layer_slicer.submit(layers=[slow], dims=Dims())
            _wait_until_running(reading)
            [stale] = layer_slicer.submit(layers=[other], dims=Dims())
            layer_slicer.submit(layers=[other], dims=Dims())
            assert stale.cancelled()
        layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert frames == [{slow: 1}, {other: 2}]


@dataclass(frozen=True)
class ChunkedSliceRequest(FakeSliceRequest):
    """A request that reads ``chunks`` Dask chunks and records its start."""

    chunks: int = 0
    started: Event = field(default_factory=Event)

    def chunk_count(self) -> int:
        return self.chunks

    def __call__(self) -> FakeSliceResponse:
        self.started.set()
        return super().__call__()


def _chunked_layer(chunks: int) -> FakeAsyncLayer:
    layer = FakeAsyncLayer()
    layer.started = Event()

    def make_slice_request(dims):
        layer._slice_request_count += 1
        return ChunkedSliceRequest(
            layer._slice_request_count, layer.lock, chunks, layer.started
        )

    layer._make_slice_request = make_slice_request
    return layer


@pytest.fixture
def small_pool(layer_slicer, monkeypatch):
    """A shared Dask pool of 8 threads, 4 per read, and 4 read slots."""
    monkeypatch.setattr(_layer_slicer, '_threads_per_slice', lambda: 4)
    monkeypatch.setattr(layer_slicer, '_pool_size', 8)
    with ThreadPoolExecutor(max_workers=4) as executor:
        monkeypatch.setattr(layer_slicer, '_executor', executor)
        monkeypatch.setattr(layer_slicer, '_max_reads', 4)
        yield layer_slicer


def test_dask_reads_start_while_the_pool_has_idle_threads(small_pool):
    """Each read of many chunks keeps 4 of the 8 threads busy, so two run
    together and the third waits instead of queueing in the pool. A read of
    other data doesn't use the pool and passes."""
    heavy = [_chunked_layer(100) for _ in range(3)]
    other = _chunked_layer(0)
    layers = [*heavy, other]
    with ExitStack() as stack:
        for layer in layers:
            stack.enter_context(layer.lock)
        futures = small_pool.submit(layers=layers, dims=Dims())
        for layer in [heavy[0], heavy[1], other]:
            assert layer.started.wait(DEFAULT_TIMEOUT_SECS)
        assert not heavy[2].started.wait(0.1)
    for layer, future in zip(layers, futures, strict=True):
        assert _wait_for_response(future)[layer].id == 1


def test_dask_reads_of_few_chunks_fill_the_pool(small_pool):
    """Reads of 3 chunks keep 3 threads busy: the third starts with 2 of 8
    threads idle, the fourth waits."""
    layers = [_chunked_layer(3) for _ in range(4)]
    with ExitStack() as stack:
        for layer in layers:
            stack.enter_context(layer.lock)
        small_pool.submit(layers=layers, dims=Dims())
        for layer in layers[:3]:
            assert layer.started.wait(DEFAULT_TIMEOUT_SECS)
        assert not layers[3].started.wait(0.1)
    small_pool.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)


@pytest.mark.parametrize(
    ('request_', 'expected'),
    [
        (object(), 0),
        (SimpleNamespace(chunk_count=lambda: 0), 0),
        (SimpleNamespace(chunk_count=lambda: 3), 3),
        (SimpleNamespace(chunk_count=lambda: 10_000), 4),
        (SimpleNamespace(chunk_count=lambda: 1 / 0), 1),
    ],
    ids=['no count', 'zero', 'few', 'many', 'error'],
)
def test_pool_threads_of_request(request_, expected, monkeypatch):
    """A read keeps a pool thread busy per chunk, up to the tasks Dask keeps
    in flight for one computation. One whose count fails waits for the pool
    like a read of one chunk."""
    monkeypatch.setattr(_layer_slicer, '_threads_per_slice', lambda: 4)
    assert _pool_threads(request_) == expected


def test_group_reads_its_slowest_layer_first(layer_slicer, monkeypatch):
    layers = [FakeAsyncLayer() for _ in range(3)]
    order = []

    class RecordingLock:
        def __init__(self, index: int) -> None:
            self.index = index

        def __enter__(self) -> None:
            order.append(self.index)

        def __exit__(self, *args) -> None:
            return None

    for index, layer in enumerate(layers):
        layer.lock = RecordingLock(index)
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(layer_slicer, '_executor', executor)
        monkeypatch.setattr(layer_slicer, '_max_reads', 1)
        layer_slicer._read_times.update(
            {layers[0]: 0.01, layers[1]: 0.3, layers[2]: 0.1}
        )
        layer_slicer.submit(layers=layers, dims=Dims())
        layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert order == [1, 2, 0]


class ObservedLayer(FakeAsyncLayer):
    """A fake layer that calls an observer when it starts loading."""

    def __init__(self) -> None:
        super().__init__()
        self.on_unloaded = None

    def _set_unloaded_slice_id(self, slice_id: int) -> None:
        was_loaded = self.loaded
        super()._set_unloaded_slice_id(slice_id)
        if was_loaded and self.on_unloaded is not None:
            callback, self.on_unloaded = self.on_unloaded, None
            callback()


def test_loaded_observer_submit_keeps_newer_requests(layer_slicer):
    """An observer of a later layer submits again for both layers. The
    newer requests are kept for every layer, not only for the observed one."""
    layer1 = ObservedLayer()
    layer2 = ObservedLayer()
    frames = _record_ready(layer_slicer)
    layer2.on_unloaded = lambda: layer_slicer.submit(
        layers=[layer1, layer2], dims=Dims()
    )

    with layer1.lock:
        layer_slicer.submit(layers=[layer1, layer2], dims=Dims())

    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert frames == [{layer1: 2, layer2: 2}]


def test_loaded_observer_submit_into_waiting_group(layer_slicer):
    layer1 = ObservedLayer()
    layer2 = ObservedLayer()
    frames = _record_ready(layer_slicer)

    with layer1.lock:
        [reading] = layer_slicer.submit(layers=[layer1], dims=Dims())
        _wait_until_running(reading)
        layer1.loaded = True  # arm layer1's observer path once more
        layer2.on_unloaded = lambda: layer_slicer.submit(
            layers=[layer1, layer2], dims=Dims()
        )
        layer_slicer.submit(layers=[layer1, layer2], dims=Dims())

    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert frames == [{layer1: 1}, {layer1: 3, layer2: 2}]


def test_loaded_observer_submit_in_frame_block(layer_slicer):
    layer1 = ObservedLayer()
    layer2 = ObservedLayer()
    frames = _record_ready(layer_slicer)
    layer2.on_unloaded = lambda: layer_slicer.submit(
        layers=[layer1, layer2], dims=Dims()
    )

    with layer_slicer.frame():
        layer_slicer.submit(layers=[layer1, layer2], dims=Dims())

    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)
    assert frames == [{layer1: 2, layer2: 2}]


def test_cancelled_held_request_callback_can_submit(layer_slicer):
    """A done callback that submits when its held request is replaced finds
    the replacement already held, so nothing is left unqueued."""
    layer = FakeAsyncLayer()
    with layer_slicer.frame():
        [first] = layer_slicer.submit(layers=[layer], dims=Dims())
        first.add_done_callback(
            lambda future: (
                future.cancelled()
                and layer_slicer.submit(layers=[layer], dims=Dims())
            )
        )
        layer_slicer.submit(layers=[layer], dims=Dims())

    layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)


def test_adaptive_limit_applies_to_reads_of_the_same_dispatch(
    layer_slicer, monkeypatch
):
    class LoweringLimit:
        """A read limit that drops to 1 once a read starts."""

        limit = 4

        def start(self, layers: int) -> object:
            self.limit = 1
            return object()

        def finish(self, read: object) -> None:
            pass

    @dataclass(frozen=True)
    class StorageRequest(FakeSliceRequest):
        def reads_storage(self) -> bool:
            return True

    layers = [FakeAsyncLayer() for _ in range(4)]
    for layer in layers:
        layer._make_slice_request = lambda dims, layer=layer: StorageRequest(
            1, layer.lock
        )
    with ThreadPoolExecutor(max_workers=4) as executor:
        monkeypatch.setattr(layer_slicer, '_executor', executor)
        monkeypatch.setattr(layer_slicer, '_max_reads', 4)
        monkeypatch.setattr(layer_slicer, '_read_limit', LoweringLimit())
        with ExitStack() as stack:
            for layer in layers:
                stack.enter_context(layer.lock)
            layer_slicer.submit(layers=layers, dims=Dims())
            assert layer_slicer._reads == 1
        layer_slicer.wait_until_idle(timeout=DEFAULT_TIMEOUT_SECS)


def _wait_until_running(future: Future):
    """Waits until the given future is running using a default finite timeout."""
    sleep_secs = 0.01
    total_sleep_secs = 0
    while not future.running():
        time.sleep(sleep_secs)
        total_sleep_secs += sleep_secs
        if total_sleep_secs > DEFAULT_TIMEOUT_SECS:
            raise TimeoutError(
                f'Future did not start running after a timeout of {DEFAULT_TIMEOUT_SECS} seconds.'
            )


# if remove quotes once we are Python 3.9+
def _wait_for_result(future: 'Future[Any]') -> Any:
    """Waits until the given future is finished returns its result."""
    return future.result(timeout=DEFAULT_TIMEOUT_SECS)


# remove quotes in types once we are python 3.9+ only.
def _wait_for_response(
    task: 'Future[dict[weakref.ReferenceType[Any], Any]]',
) -> dict:
    """Waits until the given slice task is finished and returns its result."""
    weak_result = _wait_for_result(task)
    result = {}
    for weak_layer, response in weak_result.items():
        if layer := weak_layer():
            result[layer] = response
    return result
