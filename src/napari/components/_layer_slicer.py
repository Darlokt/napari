"""Handles the logic of asynchronously slicing of multiple layers.

See the NAP for more details: https://napari.org/dev/naps/4-async-slicing.html
"""

from __future__ import annotations

import logging
import time
import weakref
from collections import deque
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from threading import Condition, current_thread, main_thread
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    runtime_checkable,
)

from napari.layers import Layer
from napari.settings import get_settings
from napari.utils._dask_utils import _slice_pool_size, _threads_per_slice
from napari.utils.events.event import EmitterGroup, Event

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    from napari.components import Dims
    from napari.components._read_limit import _Read, _ReadLimit

logger = logging.getLogger('napari.components._layer_slicer')


# Layers that can be asynchronously sliced must be able to make
# a slice request that can be called and will produce a slice
# response. The request and response types are coupled but will
# vary per layer type, which means that the values of the dictionary
# result of a slice cannot be fixed to a single type.


class _SliceRequest(Protocol):
    id: int

    def __call__(self) -> Any: ...


@runtime_checkable
class _AsyncSliceable(Protocol):
    """The methods needed for async slicing to be supported on a layer.

    These methods are private to avoid inflating the public API of
    layers while async slicing is being developed.
    """

    def _make_slice_request(self, dims: Dims) -> _SliceRequest:
        """Makes a callable slice request that returns a response.

        This method should run quickly, as it is expected to run on the main thread.
        Slower parts of slicing should be moved into the callable request, which can
        be run off the main thread.
        The request should capture any state it needs from a layer to generate
        the response and should not modify any of that state. In combination with
        other design choices, this allows us to avoid using locks while slicing.
        """

    def _update_slice_response(self, response: Any) -> None:
        """Passes through a completed slice response.

        This method should run on the main thread and is mostly needed to update
        slice state on layers.
        """

    def _set_unloaded_slice_id(self, slice_id: int) -> None:
        """Sets the ID associated with the latest slice request.

        This is needed to support ``Layer.loaded`` in async slicing.
        This could be done at the end of ``_make_slice_request``, but was separated
        to avoid mutations in that method and to clarify responsibilities.
        """


@dataclass(eq=False)
class _SliceTask:
    layer: weakref.ReferenceType[Layer]
    request: _SliceRequest
    # Threads of Dask's shared slicing pool that the read can keep busy.
    threads: int = 0
    future: Future[dict] = field(default_factory=Future)
    response: Any = None
    error: BaseException | None = None


@dataclass(eq=False)
class _Group:
    """Slice requests that are shown together in one ready event."""

    tasks: dict[weakref.ReferenceType[Layer], _SliceTask]
    unread: int = 0


def _pool_threads(request: _SliceRequest) -> int:
    """Threads of Dask's shared slicing pool that a request's read keeps busy.

    A read keeps one thread busy per Dask chunk, up to the tasks Dask keeps
    in flight for one computation. 0 for other data, 1 if counting fails.
    """
    chunk_count = getattr(request, 'chunk_count', None)
    if chunk_count is None:
        return 0
    try:
        chunks = max(0, chunk_count())
    except Exception:  # noqa: BLE001 - the read itself reports errors
        chunks = 1
    return min(chunks, _threads_per_slice())


class _LayerSlicer:
    """
    High level class to control the creation of a slice (via a slice request),
    submit it (synchronously or asynchronously) to a thread pool, and emit the
    results when complete.

    Each submit makes a group of requests, one per layer, that are emitted
    together in one ready event once all are read. A group starts once none of
    its layers belongs to an earlier group that has not been emitted. Until
    then it waits, and a newer submit that shares a layer with it merges into
    it: the newer request of a layer replaces and cancels the waiting one.
    Each layer is therefore read once at a time and its slices are emitted in
    request order, layers that update together are shown together, and groups
    of different layers don't wait for each other.

    Reads run in parallel, at most ``async_slicing_workers`` at once, the
    slowest layers of a group first. A group starts only once a read slot
    would otherwise stay idle, so that it reads its layers' latest requests. A read of Dask data starts
    only while the reads in flight leave threads of Dask's shared slicing pool
    idle.

    Events
    ------
    ready
        emitted after a group is sliced with a dict value that maps from each
        layer to its slice response. Note that this may be emitted on the main or
        a non-main thread. If usage of this event relies on something happening
        on the main thread, actions should be taken to ensure that the callback
        is also executed on the main thread (e.g. by emitting a Qt signal from
        the callback, as `QtViewer._emit_slice_ready` does).
    """

    def __init__(self) -> None:
        self.events = EmitterGroup(source=self, ready=Event)
        settings = get_settings().experimental
        self._max_reads = settings.async_slicing_workers
        self._executor: Executor = ThreadPoolExecutor(
            max_workers=self._max_reads
        )
        self._force_sync = not settings.async_
        # Guards everything below except _held and _holding.
        self._lock = Condition()
        # Groups that have not started, oldest first. They share no layer.
        self._waiting: list[_Group] = []
        # The started group of each layer, until the group is emitted.
        self._started: dict[weakref.ReferenceType[Layer], _Group] = {}
        # Requests of started groups waiting for a read slot.
        self._queued: deque[tuple[_Group, _SliceTask]] = deque()
        self._reads = 0
        # Threads of Dask's shared slicing pool that reads in flight keep busy.
        self._pool_threads = 0
        self._pool_size = _slice_pool_size()
        # Duration of each layer's latest read, to read the slowest first.
        self._read_times: weakref.WeakKeyDictionary[Layer, float] = (
            weakref.WeakKeyDictionary()
        )
        self._unfinished: set[Future[dict]] = set()
        # Optional adaptive read limit (#9970), for comparison only.
        self._read_limit: _ReadLimit | None = None
        self._storage_reads = 0
        self._shutdown = False
        # Requests submitted inside frame() blocks, on the main thread.
        self._held: dict[weakref.ReferenceType[Layer], _SliceTask] = {}
        self._holding = 0

    @contextmanager
    def force_sync(self) -> Generator[None, None, None]:
        """Context manager to temporarily force slicing to be synchronous.

        This should only be used from the main thread.

        >>> layer_slicer = _LayerSlicer()
        >>> layer = Image(...)  # an async-ready layer
        >>> with layer_slicer.force_sync():
        >>>     layer_slicer.submit(layers=[layer], dims=Dims())
        """
        prev = self._force_sync
        self._force_sync = True
        try:
            yield None
        finally:
            self._force_sync = prev

    @contextmanager
    def frame(self) -> Generator[None, None, None]:
        """Context manager to show the requests submitted inside together.

        The requests form one group, as if one submit had made them. This
        should only be used from the main thread, for example around the
        reloads of all layers after a camera change.
        """
        self._holding += 1
        try:
            yield None
        finally:
            self._holding -= 1
            if not self._holding:
                self._queue_held()

    def _queue_held(self) -> None:
        """Queue the requests held by frame() blocks as one group."""
        if self._held:
            held, self._held = self._held, {}
            self._queue(held)

    def wait_until_idle(self, timeout: float | None = None) -> None:
        """Wait for all slicing tasks to complete before returning.

        Attributes
        ----------
        timeout: float or None
            (Optional) time in seconds to wait before raising TimeoutError. If set as None,
            there is no limit to the wait time. Defaults to None

        Raises
        ------
        TimeoutError: when the timeout limit has been exceeded and the task is
            not yet complete
        """
        # Requests held by a frame() block on this thread would never start.
        if self._holding and current_thread() is main_thread():
            self._queue_held()
        with self._lock:
            if not self._lock.wait_for(
                lambda: not self._unfinished, timeout=timeout
            ):
                raise TimeoutError(
                    f'Slicing {len(self._unfinished)} tasks did not complete within timeout ({timeout}s).'
                )

    def submit(
        self,
        *,
        layers: Iterable[Layer],
        dims: Dims,
        force: bool = False,
    ) -> list[Future[dict]]:
        """Slices the given layers with the given dims.

        The requests form a group, which is emitted in one ready event once
        all of them are read. Inside a ``frame()`` block, the group also
        holds the requests of the other submits in the block.

        This should only be called from the main thread.

        Parameters
        ----------
        layers : iterable of layers
            The layers to slice.
        dims : Dims
            The dimensions values associated with the view to be sliced.
        force : bool
            True if slicing should be forced to occur, even when some cache thinks
            it already has a valid slice ready. False otherwise.

        Returns
        -------
        list of futures
            One future per layer sliced asynchronously, with a result that maps
            from the layer to its slice response. A future completes once its
            group has been emitted. Empty if no layer is sliced asynchronously.
        """
        logger.debug(
            '_LayerSlicer.submit: layers=%s, dims=%s, force=%s',
            layers,
            dims,
            force,
        )

        # Not all layer types will initially be asynchronously sliceable.
        # The following logic gives us a way to handle those in the short
        # term as we develop, and also in the long term if there are cases
        # when we want to perform sync slicing anyway.
        tasks: dict[weakref.ReferenceType[Layer], _SliceTask] = {}
        sync_layers = []
        for layer in layers:
            # Slicing of non-visible layers is handled differently by sync
            # and async slicing. For async, we do not make request since a
            # later change to visibility triggers slicing. For sync, we want
            # to set the slice input with `Layer._slice_dims` but don't want
            # to fetch data yet (only if/when it becomes visible in the future).
            # Further development should allow us to remove this special case
            # by making the sync and async slicing code paths almost identical.
            state = layer._slicing_state
            if (
                isinstance(state, _AsyncSliceable)
                and not self._force_sync
                and layer.visible
            ):
                weak_layer = weakref.ref(layer)
                if weak_layer in tasks:
                    continue
                if self._shutdown:
                    raise RuntimeError(
                        'cannot schedule new slices after shutdown'
                    )
                logger.debug('Making async slice request for %s', layer)
                request = state._make_slice_request(dims)
                state._set_unloaded_slice_id(request.id)
                tasks[weak_layer] = _SliceTask(
                    weak_layer, request, _pool_threads(request)
                )
            else:
                logger.debug('Sync slicing for %s', layer)
                sync_layers.append(layer)

        # A loaded-state observer of any of these layers can submit again
        # before we queue. Keep only requests that are still their layer's
        # latest, so that a newer request is never replaced by an older one.
        tasks = {
            weak_layer: task
            for weak_layer, task in tasks.items()
            if (layer := weak_layer()) is not None
            and layer._slicing_state._last_slice_id == task.request.id
        }
        if tasks:
            with self._lock:
                self._unfinished.update(task.future for task in tasks.values())
            for task in tasks.values():
                task.future.add_done_callback(
                    partial(self._on_slice_done, task)
                )
            if self._holding:
                replaced = [
                    old
                    for weak_layer in tasks
                    if (old := self._held.get(weak_layer)) is not None
                ]
                self._held.update(tasks)
                for old in replaced:
                    old.future.cancel()
            else:
                self._queue(tasks)

        # Synchronous slicing can run concurrently with the async tasks.
        for layer in sync_layers:
            layer._slice_dims(
                dims=dims,
                force=force,
            )

        return [task.future for task in tasks.values()]

    def _queue(
        self, tasks: dict[weakref.ReferenceType[Layer], _SliceTask]
    ) -> None:
        """Add a group, merged with the waiting groups that share a layer."""
        group = _Group(dict(tasks))
        replaced = []
        with self._lock:
            waiting: list[_Group] = []
            position = None
            for other in self._waiting:
                if other.tasks.keys().isdisjoint(tasks):
                    waiting.append(other)
                    continue
                # The merged group keeps the place of the oldest it merges.
                if position is None:
                    position = len(waiting)
                for weak_layer, task in other.tasks.items():
                    if weak_layer in tasks:
                        replaced.append(task)
                    else:
                        group.tasks[weak_layer] = task
            waiting.insert(
                len(waiting) if position is None else position, group
            )
            self._waiting = waiting
            self._dispatch()
        for task in replaced:
            logger.debug('Cancelling request %s', task.request.id)
            task.future.cancel()

    def _start_group(self) -> bool:
        """Start the oldest waiting group whose layers are free. Hold the lock."""
        for index, group in enumerate(self._waiting):
            if any(weak_layer in self._started for weak_layer in group.tasks):
                continue
            del self._waiting[index]
            group.unread = len(group.tasks)
            # A group lands with its slowest read, which should start first
            # when the group has more layers than read slots.
            for task in sorted(
                group.tasks.values(), key=self._read_time, reverse=True
            ):
                self._started[task.layer] = group
                self._queued.append((group, task))
            return True
        return False

    def _read_time(self, task: _SliceTask) -> float:
        layer = task.layer()
        return 0.0 if layer is None else self._read_times.get(layer, 0.0)

    def _dispatch(self) -> None:
        """Start reads while slots and Dask's pool allow. Hold the lock.

        A waiting group starts only once a read slot would otherwise stay
        idle, so until then it takes newer requests of its layers.
        """
        index = 0
        while self._reads < self._limit() and not self._shutdown:
            if index == len(self._queued):
                if self._start_group():
                    continue
                return
            group, task = self._queued[index]
            # Dask tasks beyond the pool's idle threads would queue behind
            # the reads in flight. Reads of other data don't use the pool.
            if task.threads and self._pool_threads >= self._pool_size:
                index += 1
                continue
            del self._queued[index]
            self._reads += 1
            self._pool_threads += task.threads
            self._executor.submit(
                self._read, group, task, self._start_measuring(task)
            )

    def _limit(self) -> int:
        """Reads that may run at once. The adaptive limit moves as reads start."""
        if self._read_limit is None:
            return self._max_reads
        return self._read_limit.limit

    def _start_measuring(self, task: _SliceTask) -> _Read | None:
        """Tell the adaptive read limit, if any, that a read starts."""
        from napari.components._read_limit import _reads_storage

        if self._read_limit is None or not _reads_storage(task.request):
            return None
        self._storage_reads += 1
        waiting = sum(
            1 for _, other in self._queued if _reads_storage(other.request)
        )
        return self._read_limit.start(self._storage_reads + waiting)

    def shutdown(self) -> None:
        """Shuts this down, preventing any new slice tasks from being submitted.

        This waits for any running tasks to finish, cancels any pending tasks,
        and disconnects any observers from this LayerSlicer's events.
        This should only be called from the main thread.
        """
        logger.debug('_LayerSlicer.shutdown')
        with self._lock:
            if self._shutdown:
                return
            self._shutdown = True
            cancelled = [
                task
                for group in self._waiting
                for task in group.tasks.values()
            ]
            self._waiting = []
            queued = list(self._queued)
            self._queued.clear()
        held, self._held = list(self._held.values()), {}
        for task in [*cancelled, *held, *(task for _, task in queued)]:
            task.future.cancel()
        # Unread requests of started groups count as read, so that their
        # groups finish with their reads in flight.
        for group, _ in queued:
            with self._lock:
                group.unread -= 1
                if group.unread:
                    continue
            self._emit(group)
        self._executor.shutdown(wait=True)
        self.events.disconnect()
        self.events.ready.disconnect()

    def _read(
        self, group: _Group, task: _SliceTask, measured: _Read | None
    ) -> None:
        """Read one request of a started group. Runs on a worker thread."""
        duration = None
        if task.future.set_running_or_notify_cancel():
            start = time.perf_counter()
            try:
                if task.layer() is not None:
                    task.response = task.request()
            except BaseException as exc:  # noqa: BLE001 - delivered via the future
                task.error = exc
            duration = time.perf_counter() - start
        with self._lock:
            self._reads -= 1
            self._pool_threads -= task.threads
            if measured is not None and self._read_limit is not None:
                self._storage_reads -= 1
                self._read_limit.finish(measured)
            if duration is not None and (layer := task.layer()) is not None:
                self._read_times[layer] = duration
            self._dispatch()
            group.unread -= 1
            if group.unread:
                return
        self._emit(group)

    def _emit(self, group: _Group) -> None:
        """Emit a group's responses, complete its futures, free its layers."""
        responses = {
            task.layer: task.response
            for task in group.tasks.values()
            if task.error is None and task.response is not None
        }
        # A layer's next group starts only after this one is emitted, so
        # each layer's slices arrive in order.
        error = None
        if responses and not self._shutdown:
            try:
                self.events.ready(value=responses)
            except BaseException as exc:  # noqa: BLE001 - delivered via the futures
                error = exc
        for task in group.tasks.values():
            if not task.future.running():
                continue  # cancelled before its read started
            if (exc := task.error or error) is not None:
                task.future.set_exception(exc)
            elif task.layer in responses:
                task.future.set_result({task.layer: task.response})
            else:
                task.future.set_result({})
        with self._lock:
            for weak_layer in group.tasks:
                del self._started[weak_layer]
            self._dispatch()

    def _on_slice_done(self, task: _SliceTask, future: Future[dict]) -> None:
        """Called when a task's future is done, on the main or a worker thread."""
        with self._lock:
            self._unfinished.discard(future)
            self._lock.notify_all()

        if future.cancelled():
            logger.debug('Cancelled request: %s', task.request.id)
            return

        if (exception := future.exception()) is not None:
            logger.debug('Request failed: %s', task.request.id)
            if layer := task.layer():
                # Mark the failed request as complete so layers don't
                # remain forever "loading" after an exception.
                layer._slicing_state._update_loaded_slice_id(task.request.id)

            from napari.utils.notifications import notification_manager

            notification_manager.receive_error(
                type(exception), exception, exception.__traceback__
            )
