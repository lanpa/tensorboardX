"""A module for visualization with tensorboard
"""

from .global_writer import GlobalSummaryWriter as GlobalSummaryWriter
from .record_writer import RecordWriter as RecordWriter
from .writer import FileWriter as FileWriter
from .writer import SummaryWriter as SummaryWriter

try:
    from ._version import __version__ as __version__
except ImportError:
    __version__ = "unknown version"
