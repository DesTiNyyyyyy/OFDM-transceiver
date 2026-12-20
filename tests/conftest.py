import pytest
from config.system_config import SystemConfig
from src.resource_grid import ResourceGrid


@pytest.fixture
def config():
    
    return SystemConfig(random_seed=86)


@pytest.fixture
def rg(config):
    return ResourceGrid(config)