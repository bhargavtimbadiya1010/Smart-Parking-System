class ParkingSpaceError(Exception):
    pass

class ModelLoadError(ParkingSpaceError):
    pass

class RegionLoadError(ParkingSpaceError):
    pass

class ProcessingError(ParkingSpaceError):
    pass

class ConfigurationError(ParkingSpaceError):
    pass
