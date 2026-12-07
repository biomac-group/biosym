"""Shared pytest setup for the biosym tests."""
import gc

import jax
import pytest


@pytest.fixture(autouse=True, scope="module")
def _clear_jax_caches_after_module():
    """
    Free JAX's compiled functions after each test module.

    JAX keeps every compiled function in process-wide caches, and the machine code of each one lives in its own memory
    mappings. Over the whole suite the number of mappings reaches the Linux limit per process (``vm.max_map_count``,
    65530 by default). The next compile then fails inside LLVM ("Unable to allocate section memory") and the process
    aborts. Tests in the same module still share their compiled functions.
    """
    yield
    jax.clear_caches()
    gc.collect()
