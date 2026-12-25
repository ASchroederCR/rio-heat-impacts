"""Heat index, shared by the analysis and the daily forecast refresh."""
import numpy as np


def heat_index_f(t, r):
    """Same Rothfusz/NWS steps the HeatReady docs describe. t in C, r in %."""
    T = t * 1.8 + 32
    H = (-42.379 + 2.04901523*T + 10.14333127*r - .22475541*T*r - .00683783*T*T - .05481717*r*r
         + .00122874*T*T*r + .00085282*T*r*r - .00000199*T*T*r*r)
    H = np.where((r < 13) & (T >= 80) & (T <= 112), H - ((13-r)/4)*np.sqrt(np.clip((17-abs(T-95))/17, 0, None)), H)
    H = np.where((r > 85) & (T >= 80) & (T <= 87), H + ((r-85)/10)*((87-T)/5), H)
    return np.where(H < 80, .5*(T + 61 + (T-68)*1.2 + r*.094), H)


f2c = lambda f: (f - 32) / 1.8
