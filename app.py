"""Vercel / ASGI default entrypoint exporting the FastAPI application from api.py."""

from api import app

__all__ = ["app"]
