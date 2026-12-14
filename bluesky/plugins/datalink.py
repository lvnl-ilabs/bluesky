""" Datalink: CPDLC dialogues between the controllers and the pilots, and ADS-C level predictions at restriction points."""
import numpy as np
import bluesky as bs
import re
from bluesky import core, stack, traf
from bluesky.network.publisher import state_publisher, StatePublisher
from bluesky.tools import geo
from bluesky.tools.aero import ft, nm, fpm, g0, vcasormach2tas # g0 for gravity, vcasormach2tas for CAS/mach @ given alt -> TAS
from bluesky.plugins import uco
from openap import WRAP

from bluesky.plugins.iLabs_AP.iLP_ESTIMATOR import EEI # for climbing
from bluesky.plugins.iLabs_AP.descent import Descent
from bluesky.traffic.performance.openap.phase import DE # openap's flight phase for descent

TIMEOUT = 120 # [s]
REQUEST_TIMEOUT = 250   # [s] for ATC to answer a pilot request
REPLY_DELAY = (5, 20)   # [s] of the simulated pilot
EXEC_DELAY = (5, 15)
MARGIN = 1.1            # on the rate a crossing needs
PSL_GRACE = 15          # [s] before a wrong selected level alerts
ADSC_EVERY = 5          # [s] between ADS-C predictions
ADSC_GRACE_CPDLC = 30   # [s] after the pilot flies a level uplink before a prediction can warn
ADSC_GRACE_VOICE = 60   # [s] the same after any other new selected level: voice, or a simulated sector
ADSC_TOL = 2            # [FL] a predicted level this close to a restriction still meets it
MIN_RATE = 500          # [ft/min] slowest normal climb or descent
EPP_EVERY = 60          # [s] between a flight's EPP reports
EPP_EVENT = 30          # [s] after a route change or a loaded crossing until the next EPP report
EPP_POINTS = 20         # route points ahead in an EPP
EPP_STEP = 1            # [nm] steps of the EPP prediction
STAR_IAFS = ('ARTIP', 'RIVER', 'SUGOL') # Schiphol arrivals cross these at or below STAR_LEVEL
STAR_LEVEL = 100        # [FL]
OPEN = ('OPEN', 'STANDBY')
AMBER = ('UNABLE', 'TIMEOUT')
REPLIES = ('WILCO', 'UNABLE', 'STANDBY')
CROSS_WORDS = {'AT': 'AT', 'ABV': 'AT OR ABOVE', 'BLW': 'AT OR BELOW'}
VOICE_TYPES = {'EFL': 'Level', 'DCT': 'Route', 'HDG': 'Route', 'PHD': 'Route', 'CTO': 'Route', 'SPD': 'Speed',
               'TOC': 'Transfer'} # dialogue type an ATR command replaces

FREQUENCIES = {
    'RA1': ('AMSTERDAM ACC', '134.375'),
    'RA2': ('AMSTERDAM ACC', '124.880'),
    'RA3': ('AMSTERDAM ACC', '123.850'),
    'RA4': ('AMSTERDAM ACC', '125.750'),
    'RA5': ('AMSTERDAM ACC', '123.705'),
    'IN2': ('AMSTERDAM ACC', '128.580'),
    'IN3': ('AMSTERDAM ACC', '130.955'),
    'APP': ('SCHIPHOL APPROACH', '119.055'),
    'FIC': ('AMSTERDAM INFORMATION', '124.300'),
    'MIL': ('DUTCH MIL', '125.930'),
    'MUAC': ('MAASTRICHT', '135.960'),
    'EXT': ('EXT', '129.575'),
}

datalink = None
descent_limits = {}


def init_plugin():
    global datalink
    datalink = Datalink()
    config = {
        'plugin_name': 'DATALINK',
        'plugin_type': 'sim',
    }
    return config


@state_publisher(topic='DLDATA', dt=1000)
def dldata():
    if not uco.uco or not uco.uco.active():
        return None
    return dict(id=traf.id, capable=datalink.capable.tolist(), logged_on=datalink.logged_on.tolist(),
                cleared=datalink.cleared.tolist(), spd=datalink.spd.tolist(), dialogues=datalink.dialogues,
                psl=(bs.sim.simt - datalink.psl_since >= PSL_GRACE).tolist(), adsc=datalink.adsc.tolist(),
                checks=datalink.checks, epp=datalink.epp, epp_at=datalink.epp_at.tolist())


def descent_limit(actype):
    ''' Fastest descent of a type in WRAP [m/s], None if WRAP doesn't know it '''
    if actype not in descent_limits:
        try:
            descent_limits[actype] = -WRAP(actype).descent_vs_concas()['minimum']
        except ValueError:
            descent_limits[actype] = None
    return descent_limits[actype]


def active(d):
    ''' Waiting for the pilot, waiting to be flown, or amber '''
    return d['state'] in OPEN + AMBER or (d['state'] == 'WILCO' and d['options'])


class Datalink(core.Entity):
    def __init__(self):
        super().__init__()
        self.dialogues = []
        self.viewed = set() # flights open in a pilot panel
        self.restrictions = [] # level restrictions at points, from ADSCREST
        self.last_check = -1e9
        self.eei = EEI() # climb data table
        self.eei.TTG = self.eei.TT.groupby('AC_id')

        with self.settrafarrays():
            self.capable = np.array([], dtype=bool)
            self.logged_on = np.array([], dtype=bool)
            self.cleared = np.array([], dtype=int) # [FL] accepted by WILCO, 0 when none
            self.cleared_ok = [] # [ft] selected altitudes that keep the cleared level
            self.spd = np.array([], dtype=int) # [kt] given by voice or a flown uplink, 0 when none
            self.cross_level = np.array([], dtype=int) # [FL] first level of a loaded crossing
            self.psl_since = np.array([]) # [s] since the selected level differs from the cleared one
            self.pending = [] # loaded crossing: (point, level after it or 0)
            self.adsc = np.array([], dtype=bool)
            self.checks = [] # per restriction point ahead: its level, the predicted level and whether that meets it
            self.epp = [] # the flight's own profile at its last ADS-C report
            self.epp_at = np.array([]) # [s] sim time of the last EPP report
            self.epp_due = np.array([]) # [s] sim time of the next EPP report
            self.epp_route = [] # (active waypoint, number of waypoints) at the last update
            self.last_sel = np.array([]) # [m] selected altitude at the last update
            self.sel_since = np.array([]) # [s] sim time the selected altitude last changed
            self.grace = np.array([]) # [s] how long that change keeps predictions from warning
            self.executed_at = np.array([]) # [s] sim time the pilot last flew an uplink
            self.climb = [] # [ft/min] climb table rate per FL, looked up at first climb

    def create(self, n=1):
        super().create(n)
        self.capable[-n:] = True
        self.logged_on[-n:] = True
        self.cleared[-n:] = 0
        self.cleared_ok[-n:] = [[] for _ in range(n)]
        self.spd[-n:] = 0
        self.cross_level[-n:] = 0
        self.psl_since[-n:] = np.nan
        self.pending[-n:] = [None for _ in range(n)]
        self.adsc[-n:] = True
        self.checks[-n:] = [[] for _ in range(n)]
        self.epp[-n:] = [[] for _ in range(n)]
        # each flight reports on its own clock
        self.epp_due[-n:] = bs.sim.simt + np.random.uniform(0, EPP_EVERY, n)
        self.epp_route[-n:] = [None] * n
        self.last_sel[-n:] = np.nan
        self.sel_since[-n:] = bs.sim.simt
        self.grace[-n:] = ADSC_GRACE_VOICE
        self.executed_at[-n:] = np.nan
        self.climb[-n:] = [None] * n # set climb rate for AC to none until it's looked up for first time

    def reset(self):
        super().reset()
        self.dialogues = []
        self.viewed = set()
        self.restrictions = []
        self.last_check = -1e9

    @core.timed_function(name='datalink', dt=1)
    def update(self):
        simt = bs.sim.simt
        for d in self.dialogues:
            i = traf.id2idx(d['acid'])
            if i < 0:
                if active(d):
                    self.close(d)
                continue
            if d['state'] in (OPEN if d.get('origin') else ('OPEN',)) and simt >= d['t_timeout']:
                d.update(state='TIMEOUT', t_last=simt, t_timeout=None, t_auto=None, auto_left=None)
                if d.get('origin'):
                    d['answer'] = 'ATC TIME OUT - REPEAT REQUEST'
            elif d['t_auto'] is not None and simt >= d['t_auto']:
                if d['state'] in OPEN:
                    self.reply(d, 'UNABLE' if d['achievable'] is False else 'WILCO')
                elif d['state'] == 'WILCO':
                    try:
                        self.execute(i, d, 'LOAD' if 'LOAD' in d['options'] else 'SET', d['value'])
                    except ValueError:
                        # point already passed, a crossing can still do SET
                        if 'SET' in d['options']:
                            self.execute(i, d, 'SET', d['value'])
                        else:
                            d.update(state='UNABLE', reply='UNABLE', t_last=simt, t_auto=None, auto_left=None)
                elif d.get('air') in OPEN:
                    self.air_reply(d, 'UNABLE')

        # an ALT from somewhere else drops the cleared level (with VNAV on it's just the route levels)
        for i in np.flatnonzero(self.cleared):
            if not traf.swvnav[i] and round(traf.selalt[i] / ft) not in self.cleared_ok[i]:
                self.cleared[i] = 0

        # crossing point passed: normal rate again, and on to the cleared level after an AT
        for i, pend in enumerate(self.pending):
            if pend and self.distance(i, pend[0]) is None:
                stack.stack(f'VS {traf.id[i]} 0')
                if pend[1]:
                    stack.stack(f'ALT {traf.id[i]} FL{pend[1]}')
                self.pending[i] = None

        selected = np.round(traf.selalt / ft / 100)
        differs = (self.cleared > 0) & (selected != self.cleared) & (selected != self.cross_level)
        self.psl_since[~differs] = np.nan
        self.psl_since[differs & np.isnan(self.psl_since)] = simt

        changed = ~np.isclose(traf.selalt, self.last_sel)
        self.sel_since[changed] = simt
        # an executed uplink's ALT reaches the flight within a couple of seconds
        self.grace[changed] = np.where(simt - self.executed_at[changed] <= 3, ADSC_GRACE_CPDLC, ADSC_GRACE_VOICE)
        self.last_sel[:] = traf.selalt

        # set climb/descend rate if >100ft away from selected altitude (selalt)
        for i in np.flatnonzero(np.abs(traf.selalt - traf.alt) > 100 * ft):
            #vsdef = default vertical speed in bluesky (1500 ft/min)
            traf.ap.vsdef[i] = self.rate(i, traf.alt[i], traf.selalt[i] > traf.alt[i])

        if simt - self.last_check >= ADSC_EVERY:
            self.last_check = simt
            for i in range(traf.ntraf):
                self.checks[i] = self.predict(i) if self.adsc[i] else []

        for i in np.flatnonzero(self.adsc):
            route = traf.ap.route[i]
            now, last = (route.iactwp, route.nwp), self.epp_route[i]
            # a new next waypoint, passed or by a DCT, brings a report soon
            if last and now != last:
                self.epp_due[i] = min(self.epp_due[i], simt + EPP_EVENT)
            self.epp_route[i] = now
            if simt >= self.epp_due[i]:
                self.epp[i] = self.profile(i)
                self.epp_at[i] = simt
                self.epp_due[i] = simt + EPP_EVERY

    def error(self, text):
        ''' An error for the ATR that sent the command, or the normal BlueSky error for a scenario '''
        if stack.sender():
            bs.net.send('DLERROR', text)
            return True
        return False, text

    def publish(self):
        StatePublisher('DLDATA').send_replace()
        return True

    def find(self, dlg):
        return next((d for d in self.dialogues if d['id'] == dlg), None)

    def schedule(self, d, delays):
        ''' Simulated pilot's next step, on hold while the flight is in a pilot panel '''
        wait = np.random.uniform(*delays)
        if d['acid'] in self.viewed:
            d.update(t_auto=None, auto_left=wait)
        else:
            d.update(t_auto=bs.sim.simt + wait, auto_left=None)

    def close(self, d, state='CLOSED'):
        # was: the state it closed from
        d.update(was=d['state'], state=state, t_last=bs.sim.simt, t_timeout=None, t_auto=None, auto_left=None)

    def requests(self, acid):
        ''' A flight's pilot requests still waiting for ATC '''
        return [r for r in self.dialogues if r['acid'] == acid and r.get('origin') and r['state'] in OPEN]

    def answer(self, r, text):
        ''' Closes a pilot request with the uplink the pilot sees, '' when a clearance answers it '''
        self.close(r)
        r['answer'] = text

    def settle(self, d):
        ''' An uplink answers the pilot's open requests of its type (UNABLE first when it isn't what was asked),
        a transfer all of them '''
        for r in self.requests(d['acid']):
            if d['dtype'] == 'Transfer':
                self.answer(r, 'REQUEST AGAIN WITH NEXT UNIT')
            elif r['dtype'] == d['dtype']:
                granted = d['kind'] in ('CLIMB', 'DESCEND', 'DIRECT', 'SPEED') \
                    and all(d['params'].get(k) == v for k, v in r['params'].items())
                self.answer(r, '' if granted else 'UNABLE')

    def finish(self, acid, dtype):
        ''' New instruction: replaces open dialogues of its type, closes amber ones '''
        for d in self.dialogues:
            if d['acid'] == acid and d['dtype'] == dtype and active(d):
                self.close(d, 'CLOSED' if d['state'] in AMBER else 'REPLACED')

    def distance(self, i, point):
        ''' Distance [nm] along the route to a point ahead, or None when it isn't ahead '''
        route = traf.ap.route[i]
        ahead = route.wpname[route.iactwp:] if route.iactwp >= 0 else []
        if point not in ahead:
            return None
        k = route.iactwp + ahead.index(point) + 1
        lat = np.append(traf.lat[i], route.wplat[route.iactwp:k])
        lon = np.append(traf.lon[i], route.wplon[route.iactwp:k])
        return geo.kwikdist(lat[:-1], lon[:-1], lat[1:], lon[1:]).sum()

    def rates(self, i, d):
        ''' Rate a crossing needs and the type's limit [m/s], None if n/a. Also kept on the dialogue in fpm '''
        p = d['params']
        target = p['cross'] * 100 * ft
        change = {'AT': abs(target - traf.alt[i]), 'ABV': target - traf.alt[i], 'BLW': traf.alt[i] - target}[p['cond']]
        needed = MARGIN * change * traf.gs[i] / (self.distance(i, p['point']) * nm) if change > 0 else None
        limit = traf.perf.vsmax[i] if target > traf.alt[i] else descent_limit(traf.type[i])
        d.update(achievable=bool(needed is None or limit is None or needed <= limit),
                 rate_needed=None if needed is None else int(needed / fpm),
                 rate_max=None if limit is None else int(limit / fpm))
        return needed, limit

    def climb_table(self, i):
        ''' Fetches climb rates in ft/min per FL from performance plugin table. Default to A320 if type isnt in table '''
        if self.climb[i] is None:
            actype = traf.type[i] if traf.type[i] in self.eei.AC_ids else 'A320'

            callsign = traf.id[i]
            # split callsign into letters and numbers parts (e.g. 'KLM123' -> ['KLM', '123']), the letters = airline code only if there are 3 letters
            # e.g 'KLM' = airline code but 'PHLABS' is not
            airline = re.split(r'\d', callsign)[0] if len(re.split(r'\d', callsign)[0]) == 3 else '' 

            table, _, _ = self.eei.select(traf.id[i], actype, None, airline=airline, DEST=traf.ap.dest[i])
            self.climb[i] = table['ROCD'].to_numpy()
        return self.climb[i]

    def rate(self, i, alt, up):
        ''' Normal climb/descent rate (m/s) at a given alt. use climb table for climb and BADA-descent for descent '''
        if up:
            table = self.climb_table(i)
            rate = table[min(int(alt / ft / 100), len(table) -1)] * fpm
        else:
            # descend
            tas = vcasormach2tas(traf.cas[i] , alt)
            thrust, drag, _ = Descent.TandD_openAP(i, alt, tas, DE)
            rate = -((thrust - drag) * tas / (traf.perf.mass[i] * g0) * Descent.esf(alt, traf.cas[i] ))
        return float(max(rate, MIN_RATE * fpm))


    def level_at(self, i, dist, cleared=None):
        ''' Level [FL] the flight will have after dist [nm]: towards its selected altitude at its normal rates,
        or towards a level [m] it would be cleared to now '''
        alt, target = traf.alt[i], traf.selalt[i] if cleared is None else cleared
        if abs(target - alt) < 100 * ft:
            return round(target / ft / 100)
        up = target > alt
        limit = traf.perf.vsmax[i] if up else descent_limit(traf.type[i])
        dist = dist * nm
        while dist > 0 and abs(target - alt) >= 1 * ft:
            rate = abs(traf.selvs[i]) if cleared is None and abs(traf.selvs[i]) > 0.1 else self.rate(i, alt, up)
            if limit:
                rate = min(rate, limit)
            # the same CAS is a higher true airspeed higher up
            speed = max(vcasormach2tas(traf.cas[i], alt) + traf.gs[i] - traf.tas[i], 1.)
            step = min(500 * ft, abs(target - alt), rate * dist / speed)
            alt = alt + step if up else alt - step
            dist -= 500 * ft / rate * speed
        return round(alt / ft / 100)

    def applies(self, i, r):
        ''' Whether a restriction's conditions (ORIG=, DEST=, RFL> or RFL<) hold for a flight '''
        rfl = round(max((a for a in traf.ap.route[i].wpalt if a > 0), default=0) / ft / 100)
        for key, op, value in r['when']:
            if key in ('ORIG', 'DEST'):
                have = traf.ap.orig[i] if key == 'ORIG' else traf.ap.dest[i]
                if not (have.startswith(value[:-1]) if value.endswith('*') else have == value):
                    return False
            elif not (rfl > value if op == '>' else rfl <= value):
                return False
        return True

    def predict(self, i):
        ''' The flight's predicted level at each restriction point ahead that applies to it, with its selected level '''
        checks = []
        for r in self.restrictions:
            if not self.applies(i, r):
                continue
            dist = self.distance(i, r['point'])
            if dist is None:
                continue
            fl = self.level_at(i, dist)
            meets = lambda fl: {'AT': abs(fl - r['level']) <= ADSC_TOL, 'ABV': fl >= r['level'] - ADSC_TOL,
                                'BLW': fl <= r['level'] + ADSC_TOL}[r['cond']]
            # only a ? once even a clearance given now can't make it
            still = meets(self.level_at(i, dist, r['level'] * 100 * ft))
            new_clearance = bs.sim.simt - self.sel_since[i] < self.grace[i]
            checks.append(dict(point=r['point'], cond=r['cond'], level=r['level'], fl=fl, ok=bool(meets(fl) or still or new_clearance),
                               dist=round(float(dist), 1)))
        return checks

    def profile(self, i):
        ''' The flight's own plan over the next route points, as its EPP gives it: climb now to cruise level,
        descend as late as possible for the constraints its crew has loaded '''
        route = traf.ap.route[i]
        if route.iactwp < 0 or route.iactwp >= route.nwp:
            return []
        ahead = range(route.iactwp, min(route.iactwp + EPP_POINTS, route.nwp))
        names = [route.wpname[k] for k in ahead]
        lat = np.append(traf.lat[i], [route.wplat[k] for k in ahead])
        lon = np.append(traf.lon[i], [route.wplon[k] for k in ahead])
        ends = np.cumsum(geo.kwikdist(lat[:-1], lon[:-1], lat[1:], lon[1:])) * nm # [m] to each point

        # constraints in the FMS: the destination, the Schiphol STAR levels and a loaded crossing
        hi, lo = np.full(len(names), np.inf), np.zeros(len(names))
        hi[[k for k in range(len(names)) if route.wptype[ahead[k]] == route.dest]] = 0.
        if traf.ap.dest[i] == 'EHAM':
            hi[[k for k, name in enumerate(names) if name in STAR_IAFS]] = STAR_LEVEL * 100 * ft
        s = np.unique(np.append(np.arange(0, ends[-1], EPP_STEP * nm), ends))
        cap = np.full(len(s), np.inf) # only a crossing stops a climb before it
        loaded = next((d for d in reversed(self.dialogues) if self.pending[i] and d['acid'] == traf.id[i]
                       and d.get('exec') == 'LOAD' and d['params'].get('point') == self.pending[i][0]), None)
        if loaded and loaded['params']['point'] in names:
            k, p = names.index(loaded['params']['point']), loaded['params']
            if p['cond'] != 'ABV':
                hi[k] = min(hi[k], p['cross'] * 100 * ft)
                cap[s <= ends[k]] = hi[k]
            if p['cond'] != 'BLW':
                lo[k] = p['cross'] * 100 * ft

        planned = [a for a in route.wpalt[route.iactwp:] if a > 0]
        cruise = max(max(planned, default=self.cleared[i] * 100 * ft), traf.alt[i])

        nxt = np.searchsorted(ends, s) # next point of each step
        floor = np.maximum.accumulate(lo[::-1])[::-1][nxt]
        def speed(alt):
            return np.maximum(vcasormach2tas(traf.cas[i], alt) + traf.gs[i] - traf.tas[i], 1.)
        climb_max, descent_max = traf.perf.vsmax[i], descent_limit(traf.type[i])

        # backwards from each constraint: the highest level that still makes it at the normal descent rate
        down = np.full(len(s), np.inf)
        down[np.searchsorted(s, ends)] = hi
        for m in range(len(s) - 2, -1, -1):
            if down[m + 1] < cruise:
                rate = self.rate(i, down[m + 1], False)
                rate = min(rate, descent_max) if descent_max else rate
                down[m] = min(down[m], down[m + 1] + rate * (s[m + 1] - s[m]) / speed(down[m + 1]))

        alt = np.full(len(s), traf.alt[i])
        for m in range(1, len(s)):
            a, step = alt[m - 1], s[m] - s[m - 1]
            top, low = min(cruise, cap[m]), max(down[m], floor[m])
            if a < min(top, low) - ft:
                alt[m] = min(a + min(self.rate(i, a, True), climb_max) * step / speed(a), top, low)
            elif a > low + ft:
                rate = self.rate(i, a, False)
                rate = min(rate, descent_max) if descent_max else rate
                alt[m] = max(a - rate * step / speed(a), low)
            else:
                alt[m] = a
        t = bs.sim.simt + np.append(0, np.cumsum(np.diff(s) / speed((alt[1:] + alt[:-1]) / 2)))

        marks = [(m, name, '') for m, name in zip(np.searchsorted(s, ends), names)]
        toc = next((m for m in range(1, len(s)) if alt[0] < cruise - ft <= alt[m]), None)
        if toc:
            marks.append((toc, '', 'TOC'))
        drops = [m for m in range(1, len(s)) if alt[m] < alt[m - 1] - ft]
        if drops and drops[0] > 1: # already descending: its top of descent is behind it
            marks.append((drops[0] - 1, '', 'TOD'))

        epp = []
        for m, name, kind in sorted(marks, key=lambda mark: mark[0]):
            k = nxt[m]
            start = ends[k - 1] if k else 0.
            f = (s[m] - start) / (ends[k] - start) if ends[k] > start else 1.
            epp.append(dict(name=name, kind=kind, lat=float(lat[k] + f * (lat[k + 1] - lat[k])),
                            lon=float(lon[k] + f * (lon[k + 1] - lon[k])), fl=int(round(alt[m] / ft / 100)), t=float(t[m])))
        return epp

    def message(self, i, cmd, args, unit):
        ''' The dialogue for a CPDLC message, or ValueError with the reason it can't be given '''
        d = dict(acid=traf.id[i], params={}, value='', field='', options=[],
                 achievable=None, rate_needed=None, rate_max=None)
        if cmd == 'EFL':
            level = int(args[0])
            if level == round(traf.alt[i] / ft / 100):
                raise ValueError('Level is the actual level')
            kind = 'CLIMB' if level * 100 * ft > traf.alt[i] else 'DESCEND'
            d.update(kind=kind, dtype='Level', text=f'{kind} TO FL{level:03d}', summary=f'{kind} {level:03d}',
                     params=dict(level=level), value=f'{level:03d}', field='cfl', options=['SET'])
            if len(args) > 1:
                point, cond, cross = args[1], args[2], int(args[3])
                if cond not in CROSS_WORDS:
                    raise ValueError('Invalid crossing')
                if (cond, kind) in (('ABV', 'DESCEND'), ('BLW', 'CLIMB')):
                    raise ValueError(f'{cond} needs a {"climb" if cond == "ABV" else "descent"}')
                now = round(traf.alt[i] / ft / 100)
                if (kind == 'CLIMB' and not now < cross <= level) or (kind == 'DESCEND' and not level <= cross < now):
                    raise ValueError('Crossing level not between actual and cleared level')
                if self.distance(i, point) is None:
                    raise ValueError('Point not in planned route')
                d['text'] += f' CROSS {point} {CROSS_WORDS[cond]} FL{cross:03d}'
                d['summary'] += f' {point} {cond} {cross:03d}'
                d['params'].update(point=point, cond=cond, cross=cross)
                d['options'] = ['LOAD', 'SET']
                self.rates(i, d)
        elif cmd == 'DCT':
            if self.distance(i, args[0]) is None:
                raise ValueError('Point not in planned route')
            d.update(kind='DIRECT', dtype='Route', text=f'PROCEED DIRECT TO {args[0]}', summary=f'DCT {args[0]}',
                     params=dict(point=args[0]), value=args[0], field='dct', options=['LOAD'])
        elif cmd == 'HDG':
            hdg = int(args[0]) % 360 or 360
            d.update(kind='HEADING', dtype='Route', text=f'FLY HEADING {hdg:03d}', summary=f'HDG {hdg:03d}',
                     params=dict(hdg=hdg), value=f'{hdg:03d}', field='hdg', options=['SET'])
        elif cmd == 'PHD':
            d.update(kind='PRESENT', dtype='Route', text='CONTINUE PRESENT HEADING', summary='PHD',
                     field='hdg', options=['SET'])
        elif cmd == 'SPD':
            spd = int(args[0])
            d.update(kind='SPEED', dtype='Speed', text=f'MAINTAIN {spd}', summary=f'SPD {spd}',
                     params=dict(spd=spd), value=str(spd), field='spd', options=['SET'])
        elif cmd == 'TOC':
            to = uco.TOC_NAMES.get(args[0], args[0]) if args else uco.uco.next(i)
            if not to:
                raise ValueError('No next unit')
            if to == uco.uco.uco[i]:
                raise ValueError(f'Flight already with {to}')
            if to not in FREQUENCIES:
                raise ValueError(f'No frequency for {to}')
            name, freq = FREQUENCIES[to]
            d.update(kind='CONTACT', dtype='Transfer', text=f'CONTACT {name} {freq}', summary=f'CONTACT {to}',
                     params=dict(unit=to), value=to, field='callsign')
        elif cmd == 'CHK':
            if unit not in FREQUENCIES:
                raise ValueError(f'No frequency for {unit}')
            d.update(kind='CHECK', dtype='Instruction', text=f'CHECK STUCK MICROPHONE {FREQUENCIES[unit][1]}',
                     summary='CHECK MIC')
        elif cmd == 'CTO':
            to, vias = args[0], list(args[1:])
            if self.distance(i, to) is None:
                raise ValueError('Point not in planned route')
            if any(bs.navdb.getwpidx(via) < 0 for via in vias):
                raise ValueError('Unknown point')
            d.update(kind='CLEARED', dtype='Route', summary=f'CTO {to}',
                     text=f'ROUTE CHANGE --- CLEARED TO {to}' + (' VIA ' + ' '.join(vias) if vias else ''),
                     params=dict(to=to, vias=vias), value=to, field='dct', options=['LOAD'])
        else:
            raise ValueError('Invalid message')
        return d

    def run(self, i, d, value=''):
        ''' Fly a clearance, from the pilot or by voice '''
        acid, p, kind = traf.id[i], d['params'], d['kind']
        if kind in ('CLIMB', 'DESCEND'):
            level = int(value) if value else p['level']
            crossing = 'point' in p and not value # SET flies just the level
            if crossing and self.distance(i, p['point']) is None:
                raise ValueError(f'{p["point"]} already passed')
            cmds = [f'VS {acid} 0'] if self.pending[i] else []
            self.pending[i] = None
            self.cleared_ok[i].append(level * 100)
            if crossing:
                needed, limit = self.rates(i, d)
                rate = needed if limit is None or needed is None else min(needed, limit)
                first = p['cross'] if p['cond'] == 'AT' else level # AT levels off at the crossing level first
                cmds.append(f'ALT {acid} FL{first}' + (f' {rate / fpm:.0f}' if rate and rate > self.rate(i, traf.alt[i], first * 100 * ft > traf.alt[i]) else ''))
                self.pending[i] = (p['point'], level if p['cond'] == 'AT' else 0)
                self.cleared_ok[i].append(first * 100)
                self.cross_level[i] = first
            else:
                cmds.append(f'ALT {acid} FL{level}')
        elif kind == 'DIRECT':
            if self.distance(i, p['point']) is None:
                raise ValueError(f'{p["point"]} already passed')
            cmds = [f'DIRECT {acid} {p["point"]}']
        elif kind == 'HEADING':
            cmds = [f'HDG {acid} {int(value) if value else p["hdg"]}']
        elif kind == 'PRESENT':
            cmds = [f'HDG {acid} {int(value) if value else round(traf.trk[i])}']
        elif kind == 'SPEED':
            self.spd[i] = int(value) if value else p['spd']
            cmds = [f'SPD {acid} {self.spd[i]}']
        elif kind == 'CONTACT':
            uco.uco.toc(i, p['unit'])
            cmds = []
        elif kind == 'CLEARED':
            route = traf.ap.route[i]
            if self.distance(i, p['to']) is None:
                raise ValueError(f'{p["to"]} already passed')
            old = route.wpname[route.iactwp:route.wpname.index(p['to'], route.iactwp)]
            cmds = [f'{acid} BEFORE {p["to"]} ADDWPT {via}' for via in p['vias'] if via not in old]
            cmds += [f'DELWPT {acid} {wp}' for wp in old if wp not in p['vias']]
            cmds.append(f'DIRECT {acid} {p["vias"][0] if p["vias"] else p["to"]}')
        else:
            cmds = []
        stack.stack(*cmds)

    def reply(self, d, reply):
        i = traf.id2idx(d['acid'])
        d.update(state=reply, reply=reply, t_last=bs.sim.simt, t_timeout=None)
        if reply == 'STANDBY':
            return
        d.update(t_auto=None, auto_left=None)
        if reply == 'WILCO':
            if d['dtype'] == 'Level':
                self.cleared[i] = d['params']['level']
                self.cleared_ok[i] = [round(traf.selalt[i] / ft)]
                self.cross_level[i] = 0
            if d['kind'] == 'CONTACT':
                self.run(i, d) # hands over at WILCO
            if d['options']:
                self.schedule(d, EXEC_DELAY)

    def air_reply(self, d, reply):
        ''' Pilot answers a dialogue already closed on the ground, nothing gets flown '''
        d.update(air=reply, reply=reply)
        if reply != 'STANDBY':
            d.update(t_auto=None, auto_left=None)

    def execute(self, i, d, how, value=''):
        self.executed_at[i] = bs.sim.simt
        self.run(i, d, value if how == 'SET' else '')
        if how == 'LOAD':
            self.epp_due[i] = min(self.epp_due[i], bs.sim.simt + EPP_EVENT)
        d.update(state='EXECUTED', exec=how if how == 'LOAD' else f'SET {value}'.strip(), t_auto=None, auto_left=None)

    @stack.command
    def dlup(self, acid: 'txt', cmd: 'txt', *args: 'txt'):
        ''' Uplink: DLUP acid cmd [values] unit, or DLUP ALL CHK unit for all of a unit's flights '''
        try:
            *args, unit = args
            if acid == 'ALL' and cmd == 'CHK':
                for i in range(traf.ntraf):
                    if self.logged_on[i] and uco.uco.uco[i] == unit:
                        try:
                            self.uplink(i, cmd, args, unit)
                        except ValueError:
                            pass
                return self.publish()
            i = traf.id2idx(acid)
            if i < 0:
                raise ValueError('Unknown flight')
            if not self.logged_on[i]:
                raise ValueError('Flight not logged on')
            if cmd != 'CHK' and uco.uco.uco[i] != unit:
                raise ValueError('Not UCO')
            self.uplink(i, cmd, args, unit)
        except ValueError as e:
            return self.error(str(e))
        return self.publish()

    def uplink(self, i, cmd, args, unit):
        d = self.message(i, cmd, args, unit)
        if any(o['acid'] == d['acid'] and o['dtype'] == d['dtype'] and o['state'] in OPEN and not o.get('origin')
               for o in self.dialogues):
            raise ValueError('Dialogue of this type open')
        self.settle(d)
        self.finish(d['acid'], d['dtype'])
        simt = bs.sim.simt
        d.update(id=len(self.dialogues) + 1, sender=unit, state='OPEN', was='', reply='', exec='',
                 t_sent=simt, t_last=simt, t_timeout=simt + TIMEOUT)
        self.dialogues.append(d)
        self.schedule(d, REPLY_DELAY)

    def request(self, i, kind, value):
        acid = traf.id[i]
        if kind in ('LVL', 'SPD') and not value.isdigit():
            raise ValueError('Invalid value')
        if kind == 'LVL':
            level = int(value)
            if level == round(traf.alt[i] / ft / 100):
                raise ValueError('Level is the actual level')
            d = dict(dtype='Level', text=f'REQUEST FL{level:03d}', summary=f'REQ {level:03d}', params=dict(level=level),
                     value=f'{level:03d}', field='cfl')
        elif kind == 'DCT':
            if self.distance(i, value) is None:
                raise ValueError('Point not in planned route')
            d = dict(dtype='Route', text=f'REQUEST DIRECT TO {value}', summary=f'REQ DCT {value}',
                     params=dict(point=value), value=value, field='dct')
        elif kind == 'SPD':
            spd = int(value)
            d = dict(dtype='Speed', text=f'REQUEST {spd}', summary=f'REQ SPD {spd}', params=dict(spd=spd),
                     value=str(spd), field='spd')
        else:
            raise ValueError('Invalid request')
        if any(o['acid'] == acid and o['dtype'] == d['dtype'] and o['state'] in OPEN for o in self.dialogues):
            raise ValueError('Dialogue of this type open')
        simt = bs.sim.simt
        d.update(id=len(self.dialogues) + 1, acid=acid, origin='pilot', kind='REQUEST', sender=uco.uco.uco[i],
                 state='OPEN', was='', reply='', exec='', answer='', options=[], achievable=None, rate_needed=None,
                 rate_max=None, t_sent=simt, t_last=simt, t_timeout=simt + REQUEST_TIMEOUT, t_auto=None, auto_left=None)
        self.dialogues.append(d)

    @stack.command
    def dlreq(self, acid: 'acid', kind: 'txt', value: 'txt'):
        ''' Pilot request: DLREQ acid LVL 240, DLREQ acid DCT ARTIP or DLREQ acid SPD 250 '''
        try:
            if not self.logged_on[acid]:
                raise ValueError('Flight not logged on')
            self.request(acid, kind, value)
        except ValueError as e:
            return self.error(str(e))
        return self.publish()

    @stack.command
    def dlfcu(self, acid: 'acid', field: 'txt', value: int):
        ''' Pilot sets the FCU without a message: DLFCU acid ALT 240, HDG 90 or SPD 250 '''
        if field == 'ALT':
            self.cleared_ok[acid].append(value * 100) # the pilot's own level, not a clearance, so PSL still alerts
            value = f'FL{value:03d}'
        stack.stack(f'{field} {traf.id[acid]} {value}')
        return True

    @stack.command
    def dlanswer(self, acid: 'txt', reply: 'txt'):
        ''' Controller's UNABLE or STANDBY to a flight's open pilot requests '''
        open_requests = self.requests(acid)
        if not open_requests:
            return self.error('No open request')
        simt = bs.sim.simt
        for r in open_requests:
            if reply == 'STANDBY':
                r.update(state='STANDBY', answer='STANDBY', t_last=simt, t_timeout=simt + REQUEST_TIMEOUT)
            else:
                self.answer(r, 'UNABLE')
        return self.publish()

    @stack.command
    def cross(self, acid: 'acid', level: 'txt', point: 'txt', cond: 'txt', cross: 'txt'):
        ''' Fly a crossing at once: CROSS acid 240 ARTIP ABV 180 (AT, ABV or BLW) '''
        try:
            self.run(acid, self.message(acid, 'EFL', [level, point, cond, cross], ''))
        except ValueError as e:
            return self.error(str(e))
        return True

    @stack.command
    def dlcancel(self, acid: 'acid', cmd: 'txt', value: 'txt' = ''):
        ''' Voice instruction given, replaces uplinks of its type. SPD 000 means route speeds again '''
        dtype = VOICE_TYPES.get(cmd)
        for r in self.requests(traf.id[acid]):
            if dtype == 'Transfer':
                self.answer(r, 'REQUEST AGAIN WITH NEXT UNIT')
            elif r['dtype'] == dtype:
                self.answer(r, 'UNABLE')
        self.finish(traf.id[acid], dtype)
        if dtype == 'Level':
            self.cleared[acid] = 0
            if self.pending[acid]:
                self.pending[acid] = None
                stack.stack(f'VS {traf.id[acid]} 0')
        if dtype == 'Speed':
            self.spd[acid] = int(value or 0)
            if not self.spd[acid]:
                traf.swvnavspd[acid] = True
        return self.publish()

    @stack.command
    def dlview(self, acid: 'txt', on: 'onoff'):
        ''' Pilot panel opened (simulated pilot paused) or closed. The timeout keeps running '''
        simt = bs.sim.simt
        for d in self.dialogues:
            if d['acid'] != acid:
                continue
            if on and d['t_auto'] is not None:
                d.update(t_auto=None, auto_left=d['t_auto'] - simt)
            elif not on and d['auto_left'] is not None:
                d.update(t_auto=simt + d['auto_left'], auto_left=None)
        if on:
            self.viewed.add(acid)
        else:
            self.viewed.discard(acid)
        return True

    @stack.command
    def dlreply(self, dlg: int, reply: 'txt'):
        ''' Pilot panel: WILCO, UNABLE or STANDBY '''
        d = self.find(dlg)
        if d is None:
            return self.error('Unknown dialogue')
        if d.get('air') in OPEN and reply in REPLIES and reply != d['air']:
            self.air_reply(d, reply)
            return self.publish()
        if d['state'] == 'TIMEOUT':
            return self.error('Timed out: contact ATC by voice')
        if d['state'] not in OPEN or d.get('origin') or reply not in REPLIES or reply == d['state']:
            return self.error('Reply not possible')
        self.reply(d, reply)
        return self.publish()

    @stack.command
    def dlexec(self, dlg: int, how: 'txt', value: 'txt' = ''):
        ''' Pilot panel: LOAD, or SET with a value '''
        d = self.find(dlg)
        if d is None:
            return self.error('Unknown dialogue')
        if not (d['state'] == 'WILCO' or (d['state'] == 'EXECUTED' and how == 'SET')) or how not in d['options']:
            return self.error('Execution not possible')
        try:
            self.execute(traf.id2idx(d['acid']), d, how, value)
        except ValueError as e:
            return self.error(str(e))
        return self.publish()

    @stack.command
    def dlack(self, acid: 'txt'):
        ''' ACK: the controller acknowledges a flight's UNABLE and timed-out dialogues '''
        for d in self.dialogues:
            if d['acid'] == acid and d['state'] in AMBER:
                self.close(d)
        return self.publish()

    @stack.command
    def dlclose(self, acid: 'txt'):
        ''' CLOSE DLG: closes open dialogues on the ground only '''
        for d in self.dialogues:
            if d['acid'] == acid and d['state'] in OPEN and d.get('origin'):
                self.answer(d, 'UNABLE')
            elif d['acid'] == acid and d['state'] in OPEN:
                self.close(d)
                d['air'] = d['was'] # still open for the pilot
                self.schedule(d, REPLY_DELAY)
        return self.publish()

    @stack.command
    def adscrest(self, point: 'txt', cond: 'txt', level: 'txt', *conditions: 'txt'):
        ''' Level restriction checked against ADS-C: ADSCREST SONEB ABV 210 [ORIG=EHAM] [DEST=EB*] [RFL>250] [RFL<250] '''
        if cond not in CROSS_WORDS or not level.isdigit():
            return False, 'ADSCREST point AT/ABV/BLW level [conditions]'
        when = []
        for c in conditions:
            key, op, value = (c[:4], '=', c[5:]) if c[4:5] == '=' else (c[:3], c[3], c[4:])
            if key not in ('ORIG', 'DEST', 'RFL') or (key == 'RFL') != (op in '<>') or (key == 'RFL' and not value.isdigit()):
                return False, f'Unknown condition {c}'
            when.append((key, op, int(value) if key == 'RFL' else value))
        self.restrictions.append(dict(point=point, cond=cond, level=int(level), when=when))
        return True

    @stack.command(name='ADSC')
    def adsccmd(self, acid: 'acid', on: 'onoff'):
        ''' Whether a flight has ADS-C '''
        self.adsc[acid] = on
        self.epp_due[acid] = bs.sim.simt
        if not on:
            self.checks[acid] = []
            self.epp[acid] = []
        return self.publish()

    @stack.command
    def dlcap(self, acid: 'acid', on: 'onoff'):
        ''' Whether a flight supports CPDLC; OFF also logs it off '''
        self.capable[acid] = on
        self.logged_on[acid] &= on
        return self.publish()

    @stack.command
    def dllogon(self, acid: 'acid', on: 'onoff'):
        ''' Whether a CPDLC-capable flight is logged on '''
        if on and not self.capable[acid]:
            return self.error('Flight not CPDLC capable')
        self.logged_on[acid] = on
        return self.publish()
