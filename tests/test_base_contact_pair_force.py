"""A contact model that keeps its forces as states does not need a pairwise force law."""

import pytest

from biosym.model.contact.base_contact import BaseContact


class _StateBased(BaseContact):
    """Only the abstract methods of the framework; no `_pair_force`."""

    def get_n_states(self):
        return 0

    def get_n_constants(self):
        return 0

    def get_states(self):
        return []

    def get_constants(self):
        return []

    def process_eom(self, model, **kwargs):
        pass

    def reset(self):
        pass

    def plot(self, states, model, mode, ax, **kwargs):
        pass


def test_pair_force_is_not_abstract():
    assert "_pair_force" not in BaseContact.__abstractmethods__


def test_missing_pair_force_raises_a_clear_error_when_called():
    model = _StateBased.__new__(_StateBased)        # __init__ wants contact pairs; the method does not need them
    with pytest.raises(NotImplementedError, match="_pair_force"):
        model._pair_force({})
