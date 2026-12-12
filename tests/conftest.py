def pytest_configure(config):
    config.addinivalue_line("markers", "synthetic: test sur une fixture synthétique générée (pas un document réel)")
