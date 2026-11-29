from dataclasses import dataclass


@dataclass(frozen=True)
class LoadReport:
    status: str
    text: str
    cpu_percent: int | None = None
    gpu_temperatures: tuple[int, ...] = ()
