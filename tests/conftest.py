import pytest

from mlkit.sample import make_sample_data


@pytest.fixture
def df():
    return make_sample_data()
