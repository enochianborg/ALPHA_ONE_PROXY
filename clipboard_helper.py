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
            windll = ctypes.windll.user32
            cf_text = 1
            empty = ctypes.windll.kernel32.EmptyClipboard()
            if not empty:
                raise RuntimeError("EmptyClipboard failed")
            self._backend = _WindowsClipboard(windll, cf_text)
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
    """Windows native clipboard backed by ctypes."""

    def __init__(self, windll, cf_text):
        self._windll = windll
        self._cf_text = cf_text

    def copy(self, text):
        if not self._windll.OpenClipboard(0):
            raise RuntimeError("OpenClipboard failed")
        try:
            self._windll.EmptyClipboard()
            cb = ctypes.c_wchar_p(text)
            handle = self._windll.SetClipboardData(self._cf_text, cb)
            if not handle:
                raise RuntimeError("SetClipboardData failed")
        finally:
            self._windll.CloseClipboard()
        return True

    def paste(self):
        if not self._windll.OpenClipboard(0):
            return ""
        try:
            handle = self._windll.GetClipboardData(self._cf_text)
            if not handle:
                return ""
            data = ctypes.widechar_from_handle(handle)
            return data
        finally:
            self._windll.CloseClipboard()


class _PyperclipBackend:
    """Fallback clipboard backed by pyperclip."""

    def copy(self, text):
        import pyperclip  # type: ignore

        pyperclip.copy(text)
        return True

    def paste(self):
        import pyperclip  # type: ignore

        return pyperclip.paste()