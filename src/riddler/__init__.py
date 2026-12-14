from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("riddler-sn")
except PackageNotFoundError:
    __version__ = "unknown"
