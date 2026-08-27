# km_wachter.py
# KM-Waechter decides when a Vossberg Mobility car needs a service.
# Modernized small parts (type hints, docstrings) but logic preserved.

SERVICE_INTERVAL_KM = 15000
WARN_AT_PERCENT = 80


def wear_percent(km_since_service: int, interval: int) -> float:
    """Return how much of the service interval has been used as a percentage.

    Uses floating-point division so values like 14900/15000 produce ~99.33%.
    """
    if interval == 0:
        return 0.0
    return (km_since_service / interval) * 100.0


def needs_service(car: dict) -> bool:
    """Return True if the car has reached or exceeded the warning percent.

    If the car has no "last_service_km" reading at all, do NOT treat it as zero
    (missing readings should not be treated as fully worn).
    """
    # If there is no last_service_km reading, we cannot treat it as 0 — do not flag.
    if "last_service_km" not in car or car.get("last_service_km") is None:
        return False
    last = car["last_service_km"]
    km_since = car.get("odometer", 0) - last
    pct = wear_percent(km_since, SERVICE_INTERVAL_KM)
    return pct >= WARN_AT_PERCENT


def check_fleet(fleet: list) -> list:
    """Return list of car ids that need service."""
    flagged = []
    for car in fleet:
        if needs_service(car):
            flagged.append(car["id"])
            print(f"SERVICE DUE: {car['id']}")
    return flagged
