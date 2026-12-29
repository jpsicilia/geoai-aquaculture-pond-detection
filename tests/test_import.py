import aquaponds
from aquaponds import features, pipeline


def test_package_imports():
    assert aquaponds.__version__ == "0.1.0"
    assert callable(features.build_features)
    assert callable(pipeline.main)
