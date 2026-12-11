'''
Bluefors temperature controller over its HTTP JSON API (port 5001).
Python version of the MATLAB CBlueforsTC class. Uses HTTP for everything,
including setting the heater (the MATLAB class used the websocket on port 5002).

Same method names as cryocon22C.temp_control so either can be used:
    tc = bluefors_tc.temp_control()
    tc.get_temp()          # latest temperature of the default channel in K
    tc.set_temp(0.150)     # heater setpoint in K
    tc.turn_heater_off()

Temperatures are in K, resistances in Ohm, heater power in W.
'''
import datetime
import requests


class temp_control(object):

    def __init__(self, ip = "169.254.174.7", port = 5001, channel = 7, heater = 4, timeout = 5):
        '''
        ip, port: address of the temperature controller
        channel: default thermometer channel (1-12), e.g. FAA or MC
        heater: default heater (1-4) used by set_temp
        '''
        self.url = "http://%s:%d" % (ip, port)
        self.channel = channel
        self.heater = heater
        self.timeout = timeout

    def _get(self, path):
        response = requests.get(self.url + path, timeout = self.timeout)
        response.raise_for_status()
        return response.json()

    def _post(self, path, body):
        response = requests.post(self.url + path, json = body, timeout = self.timeout)
        response.raise_for_status()
        return response.json()

    # ---------------------------------------------------------------- reading

    def get_system(self):
        '''serial number, software and api version etc.'''
        return self._get("/system")

    def get_channels(self):
        '''settings of all thermometer channels (list of dicts, see 'active')'''
        return self._get("/channels")["data"]

    def get_heaters(self):
        '''settings of all heaters (list of dicts: name, active, pid_mode, setpoint (K), power (W), ...)'''
        return self._get("/heaters")["data"]

    def get_latest(self):
        '''
        Latest measurement of whichever channel the scanner measured last:
        dict with channel_nr, temperature (K), resistance (Ohm), timestamp
        '''
        return self._get("/channel/measurement/latest")

    def get_history(self, channel = None, seconds = 60, fields = ("temperature", "resistance")):
        '''
        Measurements of one channel over the last `seconds` seconds:
        dict with a list per field, plus timestamp
        '''
        channel = self.channel if channel is None else channel
        now = datetime.datetime.now(datetime.timezone.utc)
        body = {"channel_nr": channel,
                "start_time": (now - datetime.timedelta(seconds = seconds)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "stop_time": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "fields": list(fields) + ["timestamp"]}
        return self._post("/channel/historical-data", body)["measurements"]

    def get_temp(self, ch = None, seconds = 120):
        '''
        Latest temperature of channel ch in K.
        The scanner cycles through channels, so the most recent reading of the requested
        channel is taken from the history if the very latest measurement is another channel.
        Returns None if there is no reading in the last `seconds` seconds.
        '''
        ch = self.channel if ch is None else ch
        latest = self.get_latest()
        if latest.get("channel_nr") == ch:
            return latest.get("temperature")
        temperatures = self.get_history(ch, seconds, fields = ("temperature",)).get("temperature", [])
        return temperatures[-1] if len(temperatures) > 0 else None

    def get_temp_mK(self, ch = None):
        temp = self.get_temp(ch)
        return None if temp is None else temp*1000

    def get_heater_history(self, heater = None, seconds = 60, fields = ("power", "current")):
        heater = self.heater if heater is None else heater
        now = datetime.datetime.now(datetime.timezone.utc)
        body = {"heater_nr": heater,
                "start_time": (now - datetime.timedelta(seconds = seconds)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "stop_time": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "fields": list(fields) + ["timestamp"]}
        return self._post("/heater/historical-data", body)["measurements"]

    # ---------------------------------------------------------------- control

    def update_heater(self, heater = None, allow_fridge_heaters = False, **settings):
        '''
        Send any heater settings, e.g. active = True, pid_mode = 1, setpoint = 0.15 (K),
        power = 1e-6 (W, manual mode), target_temperature, resistance
        Heaters 1-3 run the fridge (heat switches still/MXC and still heater on our system),
        so changing them is refused unless allow_fridge_heaters = True.
        '''
        heater = self.heater if heater is None else heater
        if heater in (1, 2, 3) and not allow_fridge_heaters:
            raise ValueError("heater %d runs the fridge (heat switch / still heater); "
                             "pass allow_fridge_heaters = True if you really mean it" % heater)
        body = {"heater_nr": heater}
        body.update(settings)
        return self._post("/heater/update", body)

    def set_temp(self, temp, heater = None):
        '''set the PID setpoint in K'''
        return self.update_heater(heater, setpoint = float(temp))

    def set_temp_mK(self, temp_mK, heater = None):
        return self.set_temp(temp_mK/1000., heater)

    def turn_heater_on(self, heater = None):
        return self.update_heater(heater, active = True)

    def turn_heater_off(self, heater = None):
        return self.update_heater(heater, active = False)
