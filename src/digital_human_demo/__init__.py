from .config import DemoConfig

__all__ = ["DemoConfig", "DigitalHumanSession"]


def __getattr__(name):
    if name == "DigitalHumanSession":
        from .session import DigitalHumanSession

        return DigitalHumanSession
    raise AttributeError(name)
