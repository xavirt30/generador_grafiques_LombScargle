import numpy as np
import matplotlib.pyplot as plt
import lightkurve as lk
from astropy.timeseries import LombScargle

catalogs = {
    "1": ("TESS", "SPOC"),
    "2": ("Kepler", "Kepler"),
    "3": ("K2", "K2")
}

mission,author=catalogs[input("Cataleg (1 TESS, 2 Kepler, 3 K2): ")]
target=input("Nom de l'objecte: ")

search=lk.search_lightcurve(
    307210830,
    mission="TESS",
    author="SPOC",
    exptime=120
)
print(search)

if len(search)==0:
    raise SystemExit("No s'han trobat dades.")

curves = search.download_all(
    quality_bitmask="none",
    flux_column="sap_flux"
)

time=np.concatenate([c.time.value for c in curves])
flux=np.concatenate([c.flux.value for c in curves])

valid=np.isfinite(time) & np.isfinite(flux)
time,flux=time[valid], flux[valid]

order=np.argsort(time)
time,flux=time[order],flux[order]

#Lo de lomb
frequency, power = LombScargle(time, flux).autopower(
    minimum_frequency=1 / (max(time) - min(time)),
    maximum_frequency=10,
    samples_per_peak=3
)

period = 1 / frequency
order = np.argsort(period)

plt.figure(figsize=(9, 5))
plt.plot(period[order], power[order])

plt.xscale("log")
plt.xlabel("Periode (dies)")
plt.ylabel("Potencia")
plt.title(target + " - Lomb-Scargle")

plt.tight_layout()
plt.savefig("grafica_lomb_" + target.replace(" ", "_") + ".png", dpi=150)
plt.close()
