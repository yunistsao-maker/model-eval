"""Importers: outside formats -> the common format. The mirror image of adapters (common format -> tools).

Every source is converted once, to Case/Run, and scored from there. Nothing converts one
outside format straight into another.
"""
from . import otel

IMPORTERS = {"otel": otel}
