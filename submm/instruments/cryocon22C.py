'''
Cryo-con Model 22C temperature controller (e.g. for a blackbody).

It can be connected by Ethernet (the default, our unit is at 192.168.1.5), GPIB or USB (a serial port
emulator); pass the matching address:
    temp_control()                              # Ethernet, 192.168.1.5
    temp_control("192.168.0.50")                # Ethernet: raw socket on port 5000
    temp_control("GPIB0::12::INSTR")            # GPIB, address 12
    temp_control("/dev/ttyUSB0")                # USB/RS-232 (ASRL/dev/ttyUSB0::INSTR also works), baud_rate 9600
    temp_control("TCPIP::192.168.0.50::5000::SOCKET")

get_temp() reads input `channel` and set_temp() sets the setpoint of control loop `loop`. Temperatures are in
the units the input is set to on the instrument (normally K).
'''
import re
import pyvisa as visa

_NUMBER = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")


def _resource_name(address, port = 5000):
    '''pyvisa resource name from a GPIB/serial/TCPIP resource name, a serial device path or an IP address'''
    if "::" in address:
        return address
    if address.startswith("/dev/") or address.upper().startswith("COM"):
        return "ASRL%s::INSTR" % address
    return "TCPIP::%s::%d::SOCKET" % (address, port)


def _to_float(reply):
    '''number in an instrument reply such as "300.012K"; nan when there is none (e.g. "-.-" for no sensor)'''
    match = _NUMBER.search(reply)
    return float(match.group(0)) if match else float("nan")


class temp_control(object):

    def __init__(self, address = '192.168.1.5', channel = 'A', loop = 1, max_temp = None,
                 baud_rate = 9600, timeout = 5, resource_manager = None):
        '''
        address: GPIB/serial/TCPIP resource name, serial device path or IP address (see module docstring)
        channel: input read by get_temp() ('A' or 'B')
        loop: control loop set by set_temp() (1 or 2)
        max_temp: if given, set_temp() refuses setpoints above it
        '''
        self.address = address
        self.channel = channel
        self.loop = loop
        self.max_temp = max_temp
        rm = resource_manager if resource_manager is not None else visa.ResourceManager("@py")
        name = _resource_name(address)
        kwargs = dict(timeout = int(timeout*1000))
        if name.startswith("ASRL"):
            # the USB port is a serial port emulator, line feed terminated
            kwargs.update(baud_rate = baud_rate, read_termination = "\n", write_termination = "\n")
        elif name.endswith("SOCKET"):
            # replies end in "\r\n": read to the "\n", query() strips the "\r"
            kwargs.update(read_termination = "\n", write_termination = "\n")
        self.obj1 = rm.open_resource(name, **kwargs)

    def query(self, command):
        return self.obj1.query(command).strip()

    def write(self, command):
        self.obj1.write(command)

    def identify(self):
        return self.query('*IDN?')

    def close(self):
        self.obj1.close()

    def get_temp(self, ch = None):
        '''temperature of input ch (default self.channel), nan if there is no reading'''
        ch = self.channel if ch is None else ch
        return _to_float(self.query('INPUT ' + str(ch) + ':TEMP?'))

    def set_temp(self, temp, loop = None):
        '''set the setpoint of control loop (default self.loop); does not turn the heater on'''
        loop = self.loop if loop is None else loop
        if self.max_temp is not None and temp > self.max_temp:
            raise ValueError("setpoint %g is above max_temp %g" % (temp, self.max_temp))
        self.write('LOOP ' + str(loop) + ':SETPT ' + str(temp))

    def get_set_temp(self, loop = None):
        loop = self.loop if loop is None else loop
        return _to_float(self.query('LOOP ' + str(loop) + ':SETPT?'))

    def get_heater_output(self, loop = None):
        '''heater output of the control loop in % of full scale'''
        loop = self.loop if loop is None else loop
        return _to_float(self.query('LOOP ' + str(loop) + ':HTRREAD?'))

    def turn_heater_on(self):
        '''engage the control loops (CONTROL)'''
        self.write('CONTROL')

    def turn_heater_off(self):
        '''disengage the control loops (STOP)'''
        self.write('STOP')
