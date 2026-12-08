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
frequency,power=LombScargle(time,flux).autopower()
period=1/frequency
order=np.argsort(period)

fig,(ax1,ax2)=plt.subplots(2,1,figsize=(10,7))

ax1.scatter(time,flux,s=2)
ax1.set(title=target + " - Corba de llum bruta",xlabel="Temps (dies)",ylabel="SAP Flux")

ax2.plot(period[order],power[order])
ax2.set_xscale("log")
ax2.set(title="Periode Lomb–Scargle",xlabel="Periode (dies)",ylabel="Potencia")

plt.tight_layout()
plt.savefig("analisi_{}.png".format(target))
plt.close()