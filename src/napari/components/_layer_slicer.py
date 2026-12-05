"""Handles the logic of asynchronously slicing of multiple layers.

See the NAP for more details: https://napari.org/dev/naps/4-async-slicing.html
"""

from __future__ import annotations

import logging
import weakref
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from threading import Condition
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    runtime_checkable,
)

from napari.layers import Layer
from napari.settings import get_settings
from napari.utils.events.event import EmitterGroup, Event

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    from napari.components import Dims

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
    future: Future[dict] = field(default_factory=Future)
    response: Any = None
    error: BaseException | None = None


@dataclass(eq=False)
class _Frame:
    """Slice requests that are read together and shown in one ready event."""

    tasks: dict[weakref.ReferenceType[Layer], _SliceTask] = field(
        default_factory=dict
    )
    unread: int = 0


class _LayerSlicer:
    """
    High level class to control the creation of a slice (via a slice request),
    submit it (synchronously or asynchronously) to a thread pool, and emit the
    results when complete.

    Requests are read in frames. While a frame is read, new requests collect
    in the next frame, at most one per layer: a newer request for a layer
    cancels its waiting one. Once every request of a frame has been read, its
    responses are emitted in one ready event and the next frame starts. The
    layers of a frame are therefore shown together, and each layer's slices
    are read and emitted in request order.

    Events
    ------
    ready
        emitted after a frame is sliced with a dict value that maps from each
        layer to its slice response. Note that this may be emitted on the main or
        a non-main thread. If usage of this event relies on something happening
        on the main thread, actions should be taken to ensure that the callback
        is also executed on the main thread (e.g. by emitting a Qt signal from
        the callback, as `QtViewer._emit_slice_ready` does).
    """

    def __init__(self) -> None:
        self.events = EmitterGroup(source=self, ready=Event)
        self._executor: Executor = ThreadPoolExecutor(max_workers=1)
        self._force_sync = not get_settings().experimental.async_
        # Guards the frames and the unfinished tasks.
        self._lock = Condition()
        self._reading: _Frame | None = None
        self._waiting = _Frame()
        self._unfinished: set[Future[dict]] = set()
        # Depth of frame() blocks on the main thread.
        self._holding = 0
        self._shutdown = False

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
        """Context manager to read the requests submitted inside as one frame.

        This should only be used from the main thread, for example around
        the reloads of all layers after a camera change.
        """
        self._holding += 1
        try:
            yield None
        finally:
            self._holding -= 1
            if not self._holding:
                with self._lock:
                    self._start_next_frame()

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

        The requests join the next frame, which starts once the frame being
        read, if any, has been emitted. A request replaces and cancels its
        layer's waiting request.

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
            frame has been emitted. Empty if no layer is sliced asynchronously.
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
                # A loaded-state observer can submit again before we queue
                # this request. Keep the newer request in that case.
                if state._last_slice_id == request.id:
                    tasks[weak_layer] = _SliceTask(weak_layer, request)
            else:
                logger.debug('Sync slicing for %s', layer)
                sync_layers.append(layer)

        if tasks:
            self._queue(list(tasks.values()))

        # Synchronous slicing can run concurrently with the async tasks.
        for layer in sync_layers:
            layer._slice_dims(
                dims=dims,
                force=force,
            )

        return [task.future for task in tasks.values()]

    def _queue(self, tasks: list[_SliceTask]) -> None:
        replaced = []
        with self._lock:
            for task in tasks:
                if (old := self._waiting.tasks.get(task.layer)) is not None:
                    replaced.append(old)
                self._waiting.tasks[task.layer] = task
                self._unfinished.add(task.future)
            if not self._holding:
                self._start_next_frame()
        for task in tasks:
            task.future.add_done_callback(partial(self._on_slice_done, task))
        for old in replaced:
            logger.debug('Cancelling request %s', old.request.id)
            old.future.cancel()

    def _start_next_frame(self) -> None:
        """Start the waiting frame unless a frame is read. Hold the lock."""
        if self._reading is not None or self._shutdown:
            return
        frame, self._waiting = self._waiting, _Frame()
        if not frame.tasks:
            return
        frame.unread = len(frame.tasks)
        self._reading = frame
        for task in frame.tasks.values():
            self._executor.submit(self._read, frame, task)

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
            queued = list(self._waiting.tasks.values())
            if self._reading is not None:
                queued.extend(self._reading.tasks.values())
        for task in queued:
            task.future.cancel()
        # Reads of cancelled tasks return at once, finishing their frame.
        self._executor.shutdown(wait=True)
        self.events.disconnect()
        self.events.ready.disconnect()

    def _read(self, frame: _Frame, task: _SliceTask) -> None:
        """Slice one layer of a frame. Runs on a worker thread."""
        if task.future.set_running_or_notify_cancel():
            try:
                if task.layer() is not None:
                    task.response = task.request()
            except BaseException as exc:  # noqa: BLE001 - delivered via the future
                task.error = exc
        with self._lock:
            frame.unread -= 1
            if frame.unread:
                return
        self._finish_frame(frame)

    def _finish_frame(self, frame: _Frame) -> None:
        """Emit a frame's responses, then start the next frame."""
        responses = {
            task.layer: task.response
            for task in frame.tasks.values()
            if task.error is None and task.response is not None
        }
        # No other frame starts before this one is emitted, so frames arrive
        # in order.
        error = None
        if responses and not self._shutdown:
            try:
                self.events.ready(value=responses)
            except BaseException as exc:  # noqa: BLE001 - delivered via the futures
                error = exc
        for task in frame.tasks.values():
            if not task.future.running():
                continue  # cancelled before its read started
            if (exc := task.error or error) is not None:
                task.future.set_exception(exc)
            elif task.layer in responses:
                task.future.set_result({task.layer: task.response})
            else:
                task.future.set_result({})
        with self._lock:
            self._reading = None
            self._start_next_frame()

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
