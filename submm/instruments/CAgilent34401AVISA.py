from typing import Optional, Union


class CAgilent34401AVISA:
    def __init__(
        self,
        adr: Union[int, str] = 22,
        tmo: float = 2,
        bufsize: int = 1000,
    ) -> None:
        self.gpibaddress = adr
        self.gpibtimeout = tmo
        self.gpibbuffersize = bufsize
        self._resource_manager = None
        self.io = None

        if isinstance(adr, int) and adr <= 0:
            return

        try:
            import pyvisa
        except ImportError as exc:
            raise RuntimeError("PyVISA is required to use the Agilent 34401A") from exc

        resource_name = adr if isinstance(adr, str) else f"GPIB0::{adr}::INSTR"
        self._resource_manager = pyvisa.ResourceManager()
        self.io = self._resource_manager.open_resource(resource_name)
        self.io.timeout = int(tmo * 1000)
        self.io.chunk_size = bufsize
        self.io.read_termination = "\n"
        self.io.write_termination = "\n"

    def _query_float(self, command: str) -> Optional[float]:
        if self.io is None:
            return None
        return float(self.io.query(command))

    def _write(self, command: str) -> None:
        if self.io is not None:
            self.io.write(command)

    def GetVolt(self) -> Optional[float]:
        return self._query_float("meas:volt:dc?")

    def GetCurrent(self) -> Optional[float]:
        return self._query_float("meas:current:dc?")

    def InitSyncVolt(self) -> None:
        self._write("TRIGGER:EXT")
        self._write("CONF:VOLT:DC 1")
        self._write("INITIATE")

    def InitSyncCurrent(self) -> None:
        self._write("TRIGGER:EXT")
        self._write("CONF:Current:DC 0.1")
        self._write("INITIATE")

    def Fetch(self) -> Optional[float]:
        return self._query_float("fetch?")

    def GetRes(self, range: Optional[str] = None) -> Optional[float]:
        command = "meas:res?" if range is None else f"meas:res? {range}"
        return self._query_float(command)

    def GetfRes(self, range: Optional[str] = None) -> Optional[float]:
        command = "meas:fres?" if range is None else f"meas:fres? {range}"
        return self._query_float(command)

    def close(self) -> None:
        if self.io is not None:
            self.io.close()
            self.io = None
        if self._resource_manager is not None:
            self._resource_manager.close()
            self._resource_manager = None

    def __enter__(self) -> "CAgilent34401AVISA":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()