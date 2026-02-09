"""Matte Refiner plugin for Daydream Scope."""

import scope.core

from .pipeline import MatteRefinerPipeline


@scope.core.hookimpl
def register_pipelines(register):
    register(MatteRefinerPipeline)
