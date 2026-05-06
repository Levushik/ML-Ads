from dataclasses import dataclass


@dataclass
class Paths:
    """Конфигурация путей к файлам и директориям."""
    ads_seed: str = "data/ads_seed.csv"
    reports_dir: str = "reports"


# Глобальный объект с путями по умолчанию
paths = Paths()


@dataclass
class SyntheticConfig:
    """Конфигурация для генерации синтетических данных."""
    max_days: int = 180


# Опциональный объект конфигурации синтетических данных
synthetic_config = SyntheticConfig()
