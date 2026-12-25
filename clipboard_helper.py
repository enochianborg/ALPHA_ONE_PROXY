#!/usr/bin/env python3
"""
clipboard_helper.py - Clipboard access for the Brigid avatar.

Design goal: NEVER crash the app if no clipboard backend is available.
The constructor is lazy and non-fatal. copy()/paste() degrade gracefully
to a no-op when no backend can be obtained.

Primary backend: Windows native clipboard via ctypes (no external deps).
Fallback backend: pyperclip (if installed) when the ctypes path is unavailable.

Usage:
    from clipboard_helper import Clipboard
    cb = Clipboard()
    cb.copy("some text")
    text = cb.paste()
"""

import ctypes
from ctypes import wintypes

CF_UNICODETEXT = 13
GMEM_MOVEABLE = 0x0002


class ClipboardError(RuntimeError):
    """Raised when a clipboard operation fails at runtime."""


class Clipboard:
    """Minimal clipboard wrapper supporting copy and paste of plain text.

    The backend is resolved lazily on first use so that importing/constructing
    this class never raises. If no backend is available, copy() and paste()
    simply return False / "" respectively.
    """

    def __init__(self):
        self._backend = None

    # ------------------------------------------------------------------
    # Backend factory (called lazily on first copy/paste)
    # ------------------------------------------------------------------

    def _ensure_backend(self):
        if self._backend is not None:
            return self._backend
        try:
            self._backend = _WindowsClipboard()
        except Exception:
            self._backend = None
        if self._backend is None:
            try:
                import pyperclip  # type: ignore

                self._backend = _PyperclipBackend()
            except Exception:
                self._backend = None
        return self._backend

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def copy(self, text):
        """Copy plain text to the clipboard. Returns True on success."""
        backend = self._ensure_backend()
        if backend is None:
            return False
        return backend.copy(text)

    def paste(self):
        """Return the clipboard's plain text, or empty string if unavailable."""
        backend = self._ensure_backend()
        if backend is None:
            return ""
        return backend.paste()


class _WindowsClipboard:
    """Windows native clipboard backed by ctypes (CF_UNICODETEXT + GlobalAlloc)."""

    def __init__(self):
        self._user32 = ctypes.windll.user32
        self._kernel32 = ctypes.windll.kernel32

        self._user32.OpenClipboard.argtypes = [wintypes.HWND]
        self._user32.OpenClipboard.restype = wintypes.BOOL
        self._user32.CloseClipboard.argtypes = []
        self._user32.CloseClipboard.restype = wintypes.BOOL
        self._user32.EmptyClipboard.argtypes = []
        self._user32.EmptyClipboard.restype = wintypes.BOOL
        self._user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        self._user32.SetClipboardData.restype = wintypes.HANDLE
        self._user32.GetClipboardData.argtypes = [wintypes.UINT]
        self._user32.GetClipboardData.restype = wintypes.HANDLE

        self._kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        self._kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        self._kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        self._kernel32.GlobalLock.restype = wintypes.LPVOID
        self._kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        self._kernel32.GlobalUnlock.restype = wintypes.BOOL
        self._kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
        self._kernel32.GlobalFree.restype = wintypes.HGLOBAL

    def copy(self, text):
        text = "" if text is None else str(text)
        encoded = (text + "\x00").encode("utf-16-le")

        if not self._user32.OpenClipboard(None):
            raise ClipboardError("OpenClipboard failed")
        try:
            if not self._user32.EmptyClipboard():
                raise ClipboardError("EmptyClipboard failed")
            h_mem = self._kernel32.GlobalAlloc(GMEM_MOVEABLE, len(encoded))
            if not h_mem:
                raise ClipboardError("GlobalAlloc failed")
            ptr = self._kernel32.GlobalLock(h_mem)
            if not ptr:
                self._kernel32.GlobalFree(h_mem)
                raise ClipboardError("GlobalLock failed")
            try:
                ctypes.memmove(ptr, encoded, len(encoded))
            finally:
                self._kernel32.GlobalUnlock(h_mem)

            if not self._user32.SetClipboardData(CF_UNICODETEXT, h_mem):
                self._kernel32.GlobalFree(h_mem)
                raise ClipboardError("SetClipboardData failed")
        finally:
            self._user32.CloseClipboard()
        return True

    def paste(self):
        if not self._user32.OpenClipboard(None):
            return ""
        try:
            h_mem = self._user32.GetClipboardData(CF_UNICODETEXT)
            if not h_mem:
                return ""
            ptr = self._kernel32.GlobalLock(h_mem)
            if not ptr:
                return ""
            try:
                return ctypes.wstring_at(ptr)
            finally:
                self._kernel32.GlobalUnlock(h_mem)
        finally:
            self._user32.CloseClipboard()


class _PyperclipBackend:
    """Fallback clipboard backed by pyperclip."""

    def copy(self, text):
        import pyperclip  # type: ignore

        text = "" if text is None else str(text)
        pyperclip.copy(text)
        return True

    def paste(self):
        import pyperclip  # type: ignore

        return pyperclip.paste()