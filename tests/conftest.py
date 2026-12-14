import pytest

from mlkit.sample import make_sales_sample


@pytest.fixture
def sales_raw():
    return make_sales_sample()
