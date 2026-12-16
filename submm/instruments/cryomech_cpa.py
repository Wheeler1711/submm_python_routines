'''
Cryomech CPA series compressor (e.g. CPA1110) over Modbus TCP (port 502).

    compressor = cryomech_cpa.compressor("169.254.174.10")
    compressor.get_data()      # dict: operating state, temperatures, pressures, motor current, hours, ...
    compressor.is_running()
    compressor.turn_off()      # stop the compressor (and so the pulse tube), e.g. for low vibration noise data
    compressor.turn_on()

The compressor's IP is set on its front panel; the first three numbers must match the network it is on.
Registers as in the Cryomech CPA digital panel manual and the Simons Observatory socs cryomech_cpa driver:
holding register 1 = 0x0001 starts, 0x00FF stops; input registers 1-53 hold the status, with 32-bit
values as floats, low 16-bit word first.
'''
import socket
import struct
import time

OPERATING_STATES = {0: "idling (ready to start)", 2: "starting", 3: "running", 5: "stopping",
                    6: "error lockout", 7: "error", 8: "helium overtemp cooldown", 9: "power related error",
                    15: "recovered from error"}
PRESSURE_UNITS = {0: "PSI", 1: "Bar", 2: "kPa"}
TEMPERATURE_UNITS = {0: "F", 1: "C", 2: "K"}

# 32-bit values: name -> first input register (1 based, as in the manual's 30001 + n)
_FLOAT_REGISTERS = {"warning_state": 3, "alarm_state": 5,
                    "coolant_in_temp": 7, "coolant_out_temp": 9, "oil_temp": 11, "helium_temp": 13,
                    "low_pressure": 15, "low_pressure_average": 17, "high_pressure": 19,
                    "high_pressure_average": 21, "delta_pressure_average": 23,
                    "motor_current": 25, "hours_of_operation": 27}
_N_REGISTERS = 53

_START = 0x0001
_STOP = 0x00FF


class compressor(object):

    def __init__(self, ip = "169.254.174.10", port = 502, unit = 1, timeout = 5):
        self.ip = ip
        self.port = port
        self.unit = unit
        self.timeout = timeout
        self._transaction = 0

    # ------------------------------------------------------------- modbus tcp

    def _request(self, function, payload):
        '''send one Modbus TCP request and return the reply's data after the function code'''
        self._transaction = (self._transaction + 1) & 0xFFFF
        pdu = bytes([function]) + payload
        frame = struct.pack(">HHHB", self._transaction, 0, len(pdu) + 1, self.unit) + pdu
        with socket.create_connection((self.ip, self.port), timeout = self.timeout) as sock:
            sock.sendall(frame)
            header = self._recv_exactly(sock, 7)
            transaction, protocol, length, unit = struct.unpack(">HHHB", header)
            body = self._recv_exactly(sock, length - 1)
        if transaction != self._transaction:
            raise IOError("compressor reply is for transaction %d, expected %d" % (transaction, self._transaction))
        if body[0] == function | 0x80:
            raise IOError("compressor returned modbus exception code %d for function %d" % (body[1], function))
        if body[0] != function:
            raise IOError("compressor replied with function %d to function %d" % (body[0], function))
        return body[1:]

    @staticmethod
    def _recv_exactly(sock, n):
        data = b""
        while len(data) < n:
            chunk = sock.recv(n - len(data))
            if not chunk:
                raise IOError("compressor closed the connection")
            data += chunk
        return data

    def read_input_registers(self, start = 1, count = _N_REGISTERS):
        '''raw 16-bit input registers start .. start + count - 1 (start is the protocol address, 1 = 30002)'''
        data = self._request(0x04, struct.pack(">HH", start, count))
        byte_count = data[0]
        return list(struct.unpack(">%dH" % (byte_count//2), data[1:1 + byte_count]))

    def write_register(self, address, value):
        '''write one holding register (function 6)'''
        self._request(0x06, struct.pack(">HH", address, value))

    # ---------------------------------------------------------------- status

    def get_data(self):
        '''
        Everything the compressor reports, as a dict: operating_state (code) and operating_state_name,
        compressor_on, warning_state, alarm_state, temperatures, pressures (in temperature_unit /
        pressure_unit), motor_current (A), hours_of_operation, serial_number, model, software_revision
        '''
        registers = self.read_input_registers(1, _N_REGISTERS)
        def reg(n):  # the n-th register of the reply, 1 based like the socs byte map
            return registers[n - 1]
        def float32(n):  # low word first
            return struct.unpack(">f", struct.pack(">HH", reg(n + 1), reg(n)))[0]
        data = {"operating_state": reg(1),
                "operating_state_name": OPERATING_STATES.get(reg(1), "unknown (%d)" % reg(1)),
                "compressor_on": bool(reg(2))}
        for name, n in _FLOAT_REGISTERS.items():
            data[name] = float32(n)
        data["warning_state"] = int(data["warning_state"])
        data["alarm_state"] = int(data["alarm_state"])
        data["pressure_unit"] = PRESSURE_UNITS.get(reg(29), str(reg(29)))
        data["temperature_unit"] = TEMPERATURE_UNITS.get(reg(30), str(reg(30)))
        data["serial_number"] = reg(31)
        data["model"] = "%d_%d" % (reg(32) >> 8, reg(32) & 0xFF)
        data["software_revision"] = "%d.%d" % (reg(33) >> 8, reg(33) & 0xFF)
        return data

    def get_state(self):
        '''operating state name, e.g. "running" or "idling (ready to start)"'''
        return self.get_data()["operating_state_name"]

    def is_running(self):
        return self.get_data()["compressor_on"]

    # --------------------------------------------------------------- control

    def turn_on(self, wait = False, timeout = 120):
        '''start the compressor; with wait, return once it reports running (False on timeout)'''
        self.write_register(1, _START)
        if wait:
            return self.wait_for(True, timeout)

    def turn_off(self, wait = False, timeout = 120):
        '''stop the compressor; with wait, return once it reports stopped (False on timeout)'''
        self.write_register(1, _STOP)
        if wait:
            return self.wait_for(False, timeout)

    def wait_for(self, running, timeout = 120, poll_time = 2):
        '''wait until compressor_on == running; True if reached within timeout s'''
        start = time.time()
        while time.time() - start < timeout:
            data = self.get_data()
            if data["compressor_on"] == running and data["operating_state"] in ((3,) if running else (0,)):
                return True
            time.sleep(poll_time)
        return False
