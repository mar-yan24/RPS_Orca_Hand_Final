"""Abstract frame source interface implemented by every camera backend."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType
from typing import Self

from rps_vision.types import Frame


class CameraError(RuntimeError):
    """Raised when a camera cannot be opened or stops delivering frames."""


class FrameSource(ABC):
    """Blocking source of camera frames."""

    @abstractmethod
    def start(self) -> None:
        """Open the device and begin streaming."""

    @abstractmethod
    def read(self, timeout_s: float = 1.0) -> Frame:
        """Return the next frame, raising CameraError if none arrives within timeout_s."""

    @abstractmethod
    def stop(self) -> None:
        """Stop streaming and release the device."""

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()
