import numpy as np
import matplotlib.pyplot as plt
import lightkurve as lk
from astropy.timeseries import LombScargle
from pathlib import Path
from astroquery.mast import Catalogs
from astropy.table import Table

targets=[]
catalog_data=[]

while True:
    target=input("Nom  de l'objecte (ENTER per acavar): ")
    if not target:
        break

    targets.append(target)

if not targets:
    raise SystemExit("No has introduit cap objecte.")

base_dir=Path(input("Directori on guardar resultats: ").strip()).expanduser()
folder_name=input("Nom de la carpeta: ").strip()

output_dir=base_dir / folder_name
output_dir.mkdir(parents=True, exist_ok=True)

for target in targets:
    try:
        tic = Catalogs.query_object(
            target,
            radius="5s",
            catalog="TIC"
        )

        if len(tic) == 0:
            print(f"No s'han trobat dades al catàleg TIC per a {target}")
        else:
            row = tic[0]
            tic_columns = {name.lower(): name for name in tic.colnames}

            columns = [
                "id", "objtype", "ra", "dec", "tmag",
                "teff", "logg", "rad", "mass", "d",
                "lumclass", "lum"
            ]

            values = [target]

            for column in columns:
                real_column = tic_columns.get(column.lower())

                if real_column is None:
                    values.append("")
                    continue

                value = row[real_column]

                if np.ma.is_masked(value):
                    value = ""
                else:
                    value = value.item() if hasattr(value, "item") else value

                values.append(value)

            catalog_data.append(values)

    except Exception as e:
        print(f"Error consultant el TIC per a {target}: {e}")

    # Cerca de dades de TESS
    try:
        search = lk.search_lightcurve(
            target,
            mission="TESS",
            author="SPOC",
            exptime=120
        )
    except TimeoutError:
        print(f"Temps d'espera esgotat per a {target}. Es continua amb el següent objecte.")
        continue

    print(search)

    if len(search) == 0:
        print(f"No s'han trobat dades per a {target}")
        continue

    curves = search.download_all(
        quality_bitmask="none",
        flux_column="sap_flux"
    )

    time = np.concatenate([c.time.value for c in curves])
    flux = np.concatenate([c.flux.value for c in curves])

    valid = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[valid], flux[valid]

    time_order = np.argsort(time)
    time, flux = time[time_order], flux[time_order]

    # Lomb-Scargle
    frequency, power = LombScargle(time, flux).autopower(
        minimum_frequency=1 / (max(time) - min(time)),
        maximum_frequency=10,
        samples_per_peak=3
    )

    period = 1 / frequency
    period_order = np.argsort(period)

    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(10, 8),
        gridspec_kw={"height_ratios": [1, 1.2]}
    )

    ax1.scatter(time, flux, s=2)
    ax1.set_title(target + " - Light Curve")
    ax1.set_xlabel("Time (days)")
    ax1.set_ylabel("SAP Flux")

    ax2.plot(period[period_order], power[period_order])
    ax2.set_xscale("log")
    ax2.set_xlabel("Period (days)")
    ax2.set_ylabel("Power")
    ax2.set_title(target + " - Lomb-Scargle")

    plt.tight_layout()

    filename = "grafica_lomb_" + target.replace(" ", "_") + ".png"

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Grafica guardada: {output_dir / filename}")
    
# Crear la taula
if catalog_data:

    table = Table(
        rows=catalog_data,
        names=[
            "Object",
            "TIC ID",
            "Object Type",
            "RA",
            "Dec",
            "TESS Magnitude",
            "Effective Temperature",
            "Surface Gravity",
            "Radius",
            "Mass",
            "Distance",
            "Luminosity Class",
            "Luminosity"
        ]
    )

    table.write(
        output_dir / "TESS_catalogue.csv",
        format="ascii.csv",
        overwrite=True
    )

    table.write(
        output_dir / "TESS_catalogue.tex",
        format="ascii.latex",
        overwrite=True
    )

    print("Taula general del catàleg TESS generada.")
else:
    print("No s'han pogut recuperar dades del catàleg TIC.")