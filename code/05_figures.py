# figures, table, and latex number macros for product/

import importlib.util
import json
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RAW, DER, FIG = ROOT / "data/raw", ROOT / "data/derived", ROOT / "product/figures"
CRS = "ESRI:102022"
BLUE, ORANGE, GREY, RED, NAVY, GREEN = "#2b6cb0", "#dd6b20", "#a0aec0", "#c53030", "#1a365d", "#2f855a"
THETAS = ("1", "3.8", "8")

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})

spec = importlib.util.spec_from_file_location("ma", ROOT / "code/02_market_access.py")
ma = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ma)


def latex_int(x):
    return f"{x:,.0f}".replace(",", "{,}")


def dma(df, new, old, theta):
    return np.log(df[f"ma_{new}_t{theta}"]) - np.log(df[f"ma_{old}_t{theta}"])


def osm_lengths():
    out = {}
    for name in ("all", "paved", "unpaved"):
        result = json.loads((RAW / f"osm_length_{name}.json").read_text())["result"]
        out[name] = pd.Series({int(x["timestamp"][:4]): x["value"] / 1000 for x in result})
    df = pd.DataFrame(out)
    df["untagged"] = df["all"] - df["paved"] - df["unpaved"]
    return df


def stretch(a, lo=2, hi=98):
    v = np.nanpercentile(a, [lo, hi])
    return np.clip((a - v[0]) / (v[1] - v[0] + 1e-9), 0, 1)


def load_chip(seg_id, year):
    return np.load(DER / f"satellite/chip_{seg_id}_{year}.npy")  # red, green, blue, swir1


def is_cloud_free(seg_id, year):
    return np.isfinite(load_chip(seg_id, year)).mean() > 0.99


def is_complete(seg_id, year=2024):
    c = load_chip(seg_id, year)
    return np.isfinite(c).mean() > 0.99 and c.shape[1] > 0.8 * c.shape[2]


def base_map(ax, ken, adm1):
    adm1.boundary.plot(ax=ax, color="#e2e8f0", lw=0.3)
    ken.boundary.plot(ax=ax, color="black", lw=0.6)
    ax.set_axis_off()


def grid_gdf(df):
    cells = gpd.points_from_xy(df["x"], df["y"]).buffer(2500, cap_style=3)
    return gpd.GeoDataFrame(df, geometry=cells, crs=CRS)


def fig1_network_map(roads, ken, adm1, corr, hubs):
    fig, ax = plt.subplots(figsize=(4.2, 4.6))
    base_map(ax, ken, adm1)
    paved = roads["spd2024"] >= 50
    roads[~paved].plot(ax=ax, color=ORANGE, lw=0.25, alpha=0.7)
    roads[paved & ~roads["upgraded"]].plot(ax=ax, color=GREY, lw=0.6)
    roads[roads["upgraded"]].plot(ax=ax, color=BLUE, lw=1.4)
    corr.plot(ax=ax, color=RED, lw=0.8, ls="--")
    sample = gpd.read_file(DER / "satellite/sample_segments.gpkg")
    sample.centroid.plot(ax=ax, color="black", marker="x", markersize=5, lw=0.5, zorder=6)
    hubs.plot(ax=ax, color="black", markersize=6, zorder=5)
    for name, p in zip(hubs.index, hubs.geometry):
        offset = (-30, 3) if name == "Malaba" else (3, 2)
        ax.annotate(name, (p.x, p.y), xytext=offset, textcoords="offset points", fontsize=6)

    handles = [Line2D([], [], color=BLUE, lw=1.4, label="Unpaved$\\rightarrow$paved in OSM, 2010–24"),
               Line2D([], [], color=GREY, lw=0.8, label="Paved (2025), no recorded change"),
               Line2D([], [], color=ORANGE, lw=0.6, label="Unpaved / default-unpaved (2025)"),
               Line2D([], [], color=RED, lw=0.8, ls="--", label="Straight-line planned corridors (IV)"),
               Line2D([], [], color="black", marker="x", ls="", ms=3, label="Satellite-checked sample segment")]
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6)
    fig.savefig(FIG / "fig1_network_map.pdf")


def fig2_road_panel(roads):
    lengths = osm_lengths()
    sat = pd.read_csv(DER / "satellite/segment_classification.csv")
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1])
    a0, a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2:4])

    # (a) mapped length by surface tag
    a0.stackplot(lengths.index, lengths["paved"] / 1e3, lengths["unpaved"] / 1e3, lengths["untagged"] / 1e3,
                 labels=["paved", "unpaved", "no tag"], colors=[BLUE, ORANGE, GREY])
    a0.set(ylabel="'000 km in OSM", xticks=[2010, 2016, 2022])
    a0.set_title("(a) OSM main roads, by\nsurface tag", fontsize=8)
    a0.legend(frameon=False, loc="upper left", fontsize=6)

    # (b) recorded upgrades by year
    up = roads[roads["upgraded"]].copy()
    up["year"] = pd.to_datetime(up["upgrade_date"]).dt.year
    km = up.groupby("year")["len_km"].sum().reindex(range(2010, 2025), fill_value=0)
    a1.bar(km.index, km.values, color=[BLUE if y <= 2020 else GREY for y in km.index])
    a1.set(ylabel="km", xticks=[2010, 2016, 2022])
    a1.set_title("(b) Unpaved$\\rightarrow$paved tag\nchanges (grey: 2021-24)", fontsize=8)

    # (c) classifier probabilities, baseline vs endline
    colors = {"PAVED_NOW": BLUE, "UNPAVED_NOW": ORANGE, "CAND": RED, "NOTAG": GREY}
    labels = {"PAVED_NOW": "tagged paved, no change", "UNPAVED_NOW": "tagged unpaved",
              "CAND": "OSM upgrade 2010-24", "NOTAG": "no surface tag"}
    for k, c in colors.items():
        d = sat[sat["stratum"] == k]
        a2.scatter(d["p_paved_2010"], d["p_paved_2024"], s=9, color=c, alpha=0.8, lw=0,
                   label=f"{labels[k]} (n={len(d)})")
    a2.axhline(0.5, color="black", lw=0.4, ls=":")
    a2.axvline(0.5, color="black", lw=0.4, ls=":")
    a2.text(0.02, 0.97, "upgraded\n2010-24", fontsize=6, va="top", transform=a2.transAxes)
    a2.set(xlabel="P(paved), Landsat 5/7, 2009-11", ylabel="P(paved), Landsat 8/9, 2023-24",
           xlim=(0, 1), ylim=(0, 1))
    a2.set_title("(c) Satellite classification of 269 sampled 2 km segments", fontsize=8)
    a2.legend(frameon=False, fontsize=5.5, loc="lower right")

    # (d to g) clearest confirmed upgrade, then a paved and an unpaved reference
    cand = sat[(sat["stratum"] == "CAND") & sat["sat_upgrade"]].copy()
    cand["jump"] = cand["p_paved_2024"] - cand["p_paved_2010"]
    upgrade = int(next(i for i in cand.sort_values("jump", ascending=False)["seg_id"]
                       if is_cloud_free(int(i), 2010) and is_cloud_free(int(i), 2024)))

    def pick(stratum, most_paved):
        d = sat[sat["stratum"] == stratum].sort_values("p_paved_2024", ascending=not most_paved)
        return int(next(i for i in d["seg_id"] if is_complete(int(i))))

    ref = cand.set_index("seg_id").loc[upgrade, "ref"]
    name = ref if isinstance(ref, str) else "OSM way"
    chips = [(upgrade, 2010, f"(d) {name}, 2010"), (upgrade, 2024, f"(e) {name}, 2024"),
             (pick("PAVED_NOW", True), 2024, "(f) paved reference, 2024"),
             (pick("UNPAVED_NOW", False), 2024, "(g) unpaved reference, 2024")]
    for j, (seg_id, year, title) in enumerate(chips):
        ax = fig.add_subplot(gs[1, j])
        c = load_chip(seg_id, year)
        rgb = np.dstack([stretch(c[3]), stretch(c[0]), stretch(c[1])])  # swir1, red, green false colour
        ax.imshow(np.nan_to_num(rgb))
        ax.set_axis_off()
        ax.set_title(title, fontsize=7)

    fig.tight_layout()
    fig.savefig(FIG / "fig2_road_panel.pdf")


def fig3_ma_change(df, ken, adm1, theta="3.8"):
    g = grid_gdf(df)
    g["d_tag"] = dma(g, "net2024", "net2010tag", theta)
    g["d_iv"] = dma(g, "netIV", "net2010tag", theta)
    g["d_osm"] = dma(g, "net2024", "net2010osm", theta)
    panels = [("d_tag", "(a) OSM-recorded upgrades"), ("d_iv", "(b) Straight-line corridors (IV)"),
              ("d_osm", "(c) Naive OSM panel")]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0))
    for ax, (col, title) in zip(axes, panels):
        v = g[col].clip(lower=0)
        g.assign(v=v).plot(ax=ax, column="v", cmap="viridis", vmin=0, vmax=np.nanquantile(v, 0.99), legend=True,
                           legend_kwds={"shrink": 0.6, "label": "$\\Delta\\log MA$"})
        base_map(ax, ken, adm1)
        ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_ma_change.pdf")


def missed_upgrade_scale(sat):
    # satellite upgrades on paved roads with no recorded change, net of the false positive rate on
    # unpaved roads, plus confirmed osm upgrades, relative to all osm upgrades (in km)
    fp = sat["UNPAVED_NOW"]["sat_upgrade"]
    missed_km = max(sat["PAVED_NOW"]["sat_upgrade"] - fp, 0) * sat["PAVED_NOW"]["pop_km"]
    confirmed_km = sat["CAND"]["sat_upgrade"] * sat["CAND"]["pop_km"]
    return (confirmed_km + missed_km) / sat["CAND"]["pop_km"]


def first_stage(df):
    # raw first stage of the iv, cells more than 25 km from a hub
    s = df[df["dist_hub_km"] > 25]
    y = dma(s, "net2024", "net2010tag", "3.8")
    z = dma(s, "netIV", "net2010tag", "3.8")
    X = np.column_stack([np.ones(len(z)), z])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    V = np.linalg.inv(X.T @ X) * (e @ e) / (len(y) - 2)
    se = np.sqrt(V[1, 1])
    return {"b": b[1], "se": se, "F": (b[1] / se) ** 2, "n": len(y)}


def table1_ma(df):
    scenarios = [("Upgrades recorded in OSM, 2010--24", "net2024", "net2010tag"),
                 ("Only upgrades dated 2010--20", "net2024", "net2010early"),
                 ("Smaller speed gain from paving", "net2024_gap15", "net2010tag_gap15"),
                 ("Adding missed upgrades found by satellite$^a$", None, None),
                 ("Straight line corridors (instrument)", "netIV", "net2010tag"),
                 ("Naive OSM panel (new mapping counted as new roads)", "net2024", "net2010osm")]
    sat = json.loads((DER / "satellite/summary.json").read_text())["by_stratum"]
    scale = missed_upgrade_scale(sat)
    w = df["pop2010"]

    rows = []
    for th in THETAS:
        for label, new, old in scenarios:
            d = dma(df, "net2024", "net2010tag", th) * scale if new is None else dma(df, new, old, th)
            rows.append({"theta": th, "scenario": label, "mean": np.average(d, weights=w),
                         "p90": np.nanquantile(d, 0.9), "share10": np.average(d > np.log(1.1), weights=w)})
    t = pd.DataFrame(rows)

    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{Avg.\ $\Delta\log$ MA (population weighted)} & \multicolumn{2}{c}{At $\theta=3.8$} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
             r"Road panel assumption & $\theta=1$ & $\theta=3.8$ & $\theta=8$ & 90th pct. & Pop.\ share $>$10\% \\",
             r"\midrule"]
    by = t.set_index(["scenario", "theta"])
    for label, _, _ in scenarios:
        r = by.loc[label]
        lines.append(f"{label} & {r.loc['1', 'mean']:.3f} & {r.loc['3.8', 'mean']:.3f} & {r.loc['8', 'mean']:.3f} & "
                     f"{r.loc['3.8', 'p90']:.3f} & {r.loc['3.8', 'share10']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (FIG / "table1_ma.tex").write_text("\n".join(lines))

    fs = first_stage(df)
    mean = t.set_index(["theta", "scenario"])["mean"]
    macros = {"MAtag": f"{mean[('3.8', scenarios[0][0])]:.3f}", "MAosm": f"{mean[('3.8', scenarios[-1][0])]:.2f}",
              "MAsat": f"{mean[('3.8', scenarios[3][0])]:.3f}", "SATscale": f"{scale:.1f}",
              "FSb": f"{fs['b']:.3f}", "FSse": f"{fs['se']:.3f}", "FSF": f"{fs['F']:.0f}", "FSN": latex_int(fs["n"])}
    return t, fs, macros


def balance(df):
    # standardized slope of each baseline trait on the instrument, no controls
    s = df[df["dist_hub_km"] > 25]
    z = dma(s, "netIV", "net2010tag", "3.8")
    z = (z - z.mean()) / z.std()
    traits = {"log1p_ntl2010": np.log1p(s["ntl2010"]), "log1p_pop2010": np.log1p(s["pop2010"]),
              "forest2000_share": s["forest2000_share"], "dist_corr_km": s["dist_corr_km"]}
    return {k: round(float(np.polyfit(z, (v - v.mean()) / v.std(), 1)[0]), 3) for k, v in traits.items()}


def fig4_outcomes(df, roads):
    pts = gpd.GeoSeries(gpd.points_from_xy(df["x"], df["y"]), crs=CRS)
    df = df.assign(dist_up=pts.distance(roads[roads["upgraded"]].geometry.union_all()).to_numpy() / 1000)
    bins = [0, 5, 10, 20, 35, 50, 75, 100, 1e9]
    bands = ["0-5", "5-10", "10-20", "20-35", "35-50", "50-75", "75-100", ">100"]
    forest = df["forest30_share"] >= 0.10
    df["band"] = pd.cut(df["dist_up"], bins, labels=bands, right=False)
    df["dntl"] = np.log1p(df["ntl2024"]) - np.log1p(df["ntl2010"])
    df["dpop"] = np.log1p(df["pop2020"]) - np.log1p(df["pop2010"])
    df["dbuilt"] = 100 * (df["built2020_share"] - df["built2010_share"])
    df["h30"] = (100 * df["loss30_share"] / df["forest30_share"]).where(forest)
    df["h75"] = (100 * df["loss75_share"] / df["forest75_share"]).where(df["forest75_share"] >= 0.05)
    df["cci_dtree"] = (100 * (df["cci_tree2020"] - df["cci_tree2010"]) / df["forest30_share"]).where(forest)
    df["cci_dcrop"] = 100 * (df["cci_crop2020"] - df["cci_crop2010"])

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.3))

    # (a) national hansen series by canopy threshold
    annual = pd.read_csv(DER / "hansen_annual.csv").groupby(["year", "canopy"])["km2"].sum().unstack()
    for thr, c in [(0, GREY), (30, BLUE), (75, NAVY)]:
        ax[0].plot(annual.index, annual[thr], color=c, lw=1.2, marker="o", ms=2, label=f"canopy $\\geq${thr}%")
    ax[0].axvspan(2010.5, 2020.5, color="#edf2f7", zorder=0)
    ax[0].set(ylabel="km$^2$ per year", ylim=(0, None), xticks=[2001, 2010, 2020])
    ax[0].set_title("(a) Hansen tree-cover loss, Kenya\n(shaded: paving window)", fontsize=8)
    ax[0].legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.2))

    def gradient(a, specs, title):
        # mean by distance band relative to cells more than 100 km away, 95% ci
        for col, label, c, offset in specs:
            g = df.dropna(subset=[col]).groupby("band", observed=True)[col].agg(["mean", "std", "count"])
            g = g.assign(m=g["mean"] - g.loc[">100", "mean"], se=g["std"] / np.sqrt(g["count"]))
            a.errorbar(np.arange(len(g)) + offset, g["m"], yerr=1.96 * g["se"], fmt="o", color=c, ms=2.5,
                       capsize=1.5, lw=0.8, label=label)
        a.axhline(0, color="black", lw=0.5)
        a.set_xticks(range(len(bands)), bands, rotation=45, fontsize=6)
        a.set_xlabel("km to nearest OSM-upgraded road", fontsize=7)
        a.set_title(title, fontsize=8)
        a.legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.55))

    gradient(ax[1], [("dntl", "$\\Delta\\log(1+$NTL$)$ 2010-24", BLUE, -0.2),
                     ("dpop", "$\\Delta\\log(1+$pop.$)$ 2010-20", ORANGE, 0),
                     ("dbuilt", "$\\Delta$ built-up, pp 2010-20", GREY, 0.2)],
             "(b) Economic outcomes vs. >100 km")
    gradient(ax[2], [("h30", "Hansen loss, % of $\\geq$30% forest", BLUE, -0.2),
                     ("h75", "Hansen loss, % of $\\geq$75% forest", NAVY, 0),
                     ("cci_dtree", "ESA CCI $\\Delta$ tree, % of 2000 forest", GREEN, 0.2)],
             "(c) Forest outcomes vs. >100 km")
    ax[1].set_ylabel("Difference vs. >100 km")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_outcomes.pdf")

    national = {"cci_tree2010": np.average(df["cci_tree2010"]), "cci_tree2020": np.average(df["cci_tree2020"]),
                "cci_crop2010": np.average(df["cci_crop2010"]), "cci_crop2020": np.average(df["cci_crop2020"]),
                "hansen_km2_1120": annual.loc[2011:2020, 30].sum(), "h75_1720": annual.loc[2017:2020, 75].mean(),
                "h75_2122": annual.loc[2021:2022, 75].mean()}
    cols = ["dntl", "dpop", "dbuilt", "h30", "h75", "cci_dtree", "cci_dcrop"]
    return df.groupby("band", observed=True)[cols].mean(), national


def road_macros(roads):
    upgraded = roads.loc[roads["upgraded"]]
    year = pd.to_datetime(upgraded["upgrade_date"]).dt.year
    return {"UPkm": latex_int(upgraded["len_km"].sum()),
            "UPkmEarly": latex_int(upgraded.loc[year <= 2020, "len_km"].sum()),
            "UPkmLate": latex_int(upgraded.loc[year > 2020, "len_km"].sum())}


def satellite_macros():
    sat = json.loads((DER / "satellite/summary.json").read_text())
    by = sat["by_stratum"]
    return {"SATacc": f"{100 * sat['cv_accuracy']:.0f}", "SATntrain": str(sat["n_train"]),
            "SATcand": f"{100 * by['CAND']['sat_upgrade']:.0f}",
            "SATmissed": f"{100 * by['PAVED_NOW']['sat_upgrade']:.0f}",
            "SATfp": f"{100 * by['UNPAVED_NOW']['sat_upgrade']:.0f}",
            "SATamb": f"{100 * np.mean([by[k]['ambiguous'] for k in by]):.0f}",
            "SATnotagpaved": f"{100 * by['NOTAG']['paved_2024']:.0f}"}


def outcome_macros(national):
    return {"CCItreeA": f"{100 * national['cci_tree2010']:.1f}", "CCItreeB": f"{100 * national['cci_tree2020']:.1f}",
            "HANkm": latex_int(national["hansen_km2_1120"]),
            "HANseventeen": f"{national['h75_1720']:.0f}", "HANtwentyone": f"{national['h75_2122']:.0f}"}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    roads = gpd.read_file(DER / "roads.gpkg")
    roads["len_km"] = roads.length / 1000
    ken = gpd.read_file(RAW / "gadm41_KEN_0.json").to_crs(CRS)
    adm1 = gpd.read_file(RAW / "gadm41_KEN_1.json").to_crs(CRS)
    corr = ma.corridor_lines()
    hubs = gpd.GeoSeries(gpd.points_from_xy(*zip(*ma.HUBS.values())), index=list(ma.HUBS), crs=4326).to_crs(CRS)
    df = pd.read_parquet(DER / "grid_ma.parquet").merge(pd.read_parquet(DER / "grid_outcomes.parquet"),
                                                        on=["row", "col"])

    fig1_network_map(roads, ken, adm1, corr, hubs)
    fig2_road_panel(roads)
    fig3_ma_change(df, ken, adm1)
    table, fs, macros = table1_ma(df)
    print(table.round(3).to_string(), "\nfirst stage", fs)
    gradients, national = fig4_outcomes(df, roads)
    print(gradients.round(3).to_string(), "\n", national)

    bal = balance(df)
    print("balance, cells more than 25 km from hubs:", bal)
    macros |= road_macros(roads) | satellite_macros() | outcome_macros(national)
    macros |= {"BALntl": f"{bal['log1p_ntl2010']:.2f}", "BALpop": f"{bal['log1p_pop2010']:.2f}",
               "BALforest": f"{bal['forest2000_share']:.2f}"}
    (FIG / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))


if __name__ == "__main__":
    main()
