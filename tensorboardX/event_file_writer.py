# Copyright 2015 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Writes events to disk in a logdir."""


import multiprocessing
import multiprocessing.util
import os
import queue
import socket
import threading
import time
from typing import NamedTuple

from .proto import event_pb2
from .record_writer import RecordWriter, directory_check

_event_file_counter_lock = threading.Lock()
_event_file_counter = 0


def _next_event_file_id():
    global _event_file_counter
    with _event_file_counter_lock:
        _event_file_counter += 1
        return _event_file_counter


class EventsWriter:
    '''Writes `Event` protocol buffers to an event file.'''

    def __init__(self, file_prefix, filename_suffix=''):
        '''
        Events files have a name of the form
        '/some/file/path/events.out.tfevents.[timestamp].[hostname].[pid].[uid]'
        '''
        self._file_name = (
            f"{file_prefix}.out.tfevents.{int(time.time())}."
            f"{socket.gethostname()}.{os.getpid()}.{_next_event_file_id()}"
            f"{filename_suffix}"
        )
        self._num_outstanding_events = 0
        self._py_recordio_writer = RecordWriter(self._file_name)
        # Initialize an event instance.
        self._event = event_pb2.Event()
        self._event.wall_time = time.time()
        self._event.file_version = 'brain.Event:2'
        self._lock = threading.Lock()
        self.write_event(self._event)

    def write_event(self, event):
        '''Append "event" to the file.'''

        # Check if event is of type event_pb2.Event proto.
        if not isinstance(event, event_pb2.Event):
            raise TypeError("Expected an event_pb2.Event proto, "
                            f" but got {type(event)}")
        return self._write_serialized_event(event.SerializeToString())

    def _write_serialized_event(self, event_str):
        with self._lock:
            self._num_outstanding_events += 1
            self._py_recordio_writer.write(event_str)

    def flush(self):
        '''Flushes the event file to disk.'''
        with self._lock:
            self._num_outstanding_events = 0
            self._py_recordio_writer.flush()
        return True

    def close(self):
        '''Call self.flush().'''
        return_value = self.flush()
        with self._lock:
            self._py_recordio_writer.close()
        return return_value


class EventFileWriter:
    """Writes `Event` protocol buffers to an event file.

    The `EventFileWriter` class creates an event file in the specified directory,
    and asynchronously writes Event protocol buffers to the file. The Event file
    is encoded using the tfrecord format, which is similar to RecordIO.
    """

    def __init__(self, logdir, max_queue_size=10, flush_secs=120, filename_suffix=''):
        """Creates a `EventFileWriter` and an event file to write to.

        On construction the summary writer creates a new event file in `logdir`.
        This event file will contain `Event` protocol buffers, which are written to
        disk via the add_event method.
        The other arguments to the constructor control the asynchronous writes to
        the event file:

        Args:
          logdir: A string. Directory where event file will be written.
          max_queue_size: Integer. Size of the queue for pending events and summaries.
          flush_secs: Number. How often, in seconds, to flush the
            pending events and summaries to disk.
        """
        self._logdir = logdir
        directory_check(self._logdir)
        self._event_queue = multiprocessing.Queue(max_queue_size)
        self._ev_writer = EventsWriter(os.path.join(
            self._logdir, "events"), filename_suffix)
        self._flush_secs = flush_secs
        self._closed = False
        self._worker = _EventLoggerThread(self._event_queue, self._ev_writer,
                                          flush_secs)

        self._worker.start()
        # When a multiprocessing child exits, multiprocessing closes the
        # queue's pipe (a finalizer with exitpriority 10) while the worker
        # thread may still be reading from it. Before Python 3.13 this happens
        # before atexit handlers run (spawn) or instead of them (fork and
        # forkserver), so FileWriter's atexit cleanup comes too late or never
        # runs, and pending events are lost. Close the writer first (#598).
        # Not needed once Python 3.13 is the minimum supported version.
        self._close_at_exit = multiprocessing.util.Finalize(None, self.close, exitpriority=20)

    def get_logdir(self):
        """Returns the directory where event file will be written."""
        return self._logdir

    def reopen(self):
        """Reopens the EventFileWriter.
        Can be called after `close()` to add more events in the same directory.
        The events will go into a new events file and a new write/flush worker
        is created. Does nothing if the EventFileWriter was not closed.
        """
        if self._closed:
            self._closed = False
            self._worker = _EventLoggerThread(
                self._event_queue, self._ev_writer, self._flush_secs
            )
            self._worker.start()

    def add_event(self, event):
        """Adds an event to the event file.

        Args:
          event: An `Event` protocol buffer.
        """
        if not self._closed:
            self._event_queue.put(event)

    def flush(self):
        """Flushes the event file to disk.

        Call this method to make sure that all pending events have been written to
        disk.
        """
        if not self._closed:
            self._worker.wait_for_pending_events()
            self._ev_writer.flush()

    def close(self):
        """Performs a final flush of the event file to disk, stops the
        write/flush worker and closes the file. Call this method when you do not
        need the summary writer anymore.
        """
        if not self._closed:
            self._worker.stop()
            self._ev_writer.close()
            self._event_queue.close()
            self._event_queue = None  # this is critical
            self._worker = None  # this is critical too
            self._closed = True
            self._close_at_exit.cancel()


class _FlushRequest(NamedTuple):
    sequence: int


class _EventLoggerThread(threading.Thread):
    """Thread that logs events."""

    def __init__(self, queue, record_writer, flush_secs):
        """Creates an _EventLoggerThread.
        Args:
          queue: A Queue from which to dequeue data.
          record_writer: An data writer. Used to log brain events for
           the visualizer.
          flush_secs: How often, in seconds, to flush the
            pending file to disk.
        """
        threading.Thread.__init__(self)
        self.daemon = True
        self._queue = queue
        self._record_writer = record_writer
        self._flush_secs = flush_secs
        # The first data will be flushed immediately.
        self._next_flush_time = 0
        self._has_pending_data = False
        self._shutdown_signal = object()
        self._stopped_cleanly = False
        self._flush_lock = threading.Lock()
        self._drained = threading.Condition()
        self._requested = self._completed = 0
        self._owner_pid = os.getpid()

    def wait_for_pending_events(self):
        # A forked process has a copy of the thread's state, not the thread.
        if os.getpid() != self._owner_pid or threading.current_thread() is self:
            return
        with self._flush_lock:
            self._requested += 1
            # A marker in the same FIFO also covers events in the queue's feeder
            # thread and the event currently being written.
            if not self._send_signal(_FlushRequest(self._requested)):
                raise RuntimeError("Event writer stopped before flush")
            with self._drained:
                while self._completed < self._requested:
                    if not self.is_alive():
                        raise RuntimeError("Event writer stopped before flush")
                    self._drained.wait(0.1)

    def _send_signal(self, signal):
        # A failed writer may have left a full queue with no reader.
        while self.is_alive():
            try:
                self._queue.put(signal, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def stop(self):
        self._send_signal(self._shutdown_signal)
        self.join()
        if not self._stopped_cleanly:
            self._queue.cancel_join_thread()

    def run(self):
        # Here wait on the queue until an data appears, or till the next
        # time to flush the writer, whichever is earlier. If we have an
        # data, write it. If not, an empty queue exception will be raised
        # and we can proceed to flush the writer.
        while True:
            now = time.time()
            queue_wait_duration = self._next_flush_time - now
            data = None
            try:
                if queue_wait_duration > 0:
                    data = self._queue.get(True, queue_wait_duration)
                else:
                    data = self._queue.get(False)

                if type(data) == type(self._shutdown_signal):
                    self._stopped_cleanly = True
                    return
                if isinstance(data, _FlushRequest):
                    with self._drained:
                        self._completed = data.sequence
                        self._drained.notify()
                    continue
                self._record_writer.write_event(data)
                self._has_pending_data = True
            except queue.Empty:
                pass

            now = time.time()
            if now > self._next_flush_time:
                if self._has_pending_data:
                    # Small optimization - if there are no pending data,
                    # there's no need to flush, since each flush can be
                    # expensive (e.g. uploading a new file to a server).
                    self._record_writer.flush()
                    self._has_pending_data = False
                # Do it again in flush_secs.
                self._next_flush_time = now + self._flush_secs
