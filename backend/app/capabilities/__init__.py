"""Capabilities package.

Legacy T/I/V/D 走 text.py/image.py/video.py/doc.py。
通用路径 "<cap>:<persona>" 走 generic.py。
"""

from app.capabilities.routing import dispatch_to_capability  # noqa: F401

__all__ = ["dispatch_to_capability"]
