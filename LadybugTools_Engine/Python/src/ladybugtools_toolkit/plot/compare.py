from ladybug.epw import EPW, EPWFields
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path
from ..ladybug_extension.epw import collection_to_series, EPW_PROPERTIES
from ..ladybug_extension.datacollection import to_unit_system
from python_toolkit.bhom.analytics import bhom_analytics
from python_toolkit.plot.timeseries import timeseries

@bhom_analytics()
def compare_epw_key_hist(
    epws: list[EPW],
    key: str,
    ax: plt.Axes = None,
    bins: list[float] = None,
    unit_system: str = "SI",
    **kwargs
    ) -> plt.Axes:

    if key not in EPW_PROPERTIES:
        raise ValueError(f"The key: {key}, is not a valid epw key. Please select one from the list in: ladybugtools_toolkit.ladybug_extension.epw EPW_PROPERTIES")

    serieses = [collection_to_series(to_unit_system(getattr(i, key), unit_system)) for i in epws]
    df = pd.concat(serieses, axis=1, keys=[Path(epw.file_path).stem for epw in epws])
    
    if bins is None:
        bins = np.linspace(df.values.min(), df.values.max(), 31)
    elif len(bins) == 0:
        bins = np.linspace(df.values.min(), df.values.max(), 31)
        
    style_context = kwargs.pop("style_context", "python_toolkit.bhom")
    with plt.style.context(style_context):
        if ax is None:
            ax = plt.gca()
        ax.hist(df.values, bins=bins, label = df.columns, density=False, **kwargs)
        ax.legend()
        ax.set_ylabel("Number of hours (/8760)")
        ax.set_xlabel(serieses[0].name)
    return ax

@bhom_analytics()
def compare_epw_key_line(
    epws: list[EPW],
    key: str,
    ax: plt.Axes = None,
    unit_system: str = "SI",
    **kwargs
    ) -> plt.Axes:

    if key not in EPW_PROPERTIES:
        raise ValueError(f"The key: {key}, is not a valid epw key. Please select one from the list in: ladybugtools_toolkit.ladybug_extension.epw EPW_PROPERTIES")

    serieses = [collection_to_series(to_unit_system(getattr(epw, key), unit_system)) for epw in epws]

    style_context = kwargs.get("style_context", "python_toolkit.bhom")
    with plt.style.context(style_context):
        if ax is None:
            ax = plt.gca()

        for series, epw in zip(serieses, epws):
            ax = timeseries(series, ax=ax, label=Path(epw.file_path).stem, **kwargs)

        ax.set_ylabel(serieses[0].name)
        ax.legend()

    return ax