"""Hospital-admission figures -> plots/7..11. Run after hospital.py."""
from make_plots import *
from matplotlib.colors import LinearSegmentedColormap, Normalize
R = json.load(open(p("data/hospital.json"), encoding="utf-8")); M = json.load(open(p("data/mortality.json")))
SIH = "Admissions: SIH/DATASUS, urgent, natural causes, Rio residents, 2016–2025 (Mar 2020–Mar 2022 left out). Public system only. Heat: downscaled heat index, estimated from ERA5-Land."
pct = lambda v: f"{(v-1)*100:+.0f}%"

def clean(a, grid="y"): a.grid(axis=grid, color=GRID); a.set_axisbelow(True); a.tick_params(length=0)

def correlation():
    b = R["bands"]; f, a = plt.subplots(figsize=(10, 5.8)); f.subplots_adjust(left=.08, right=.97, top=.80, bottom=.20); x = np.arange(len(b)); v = np.array([q[:2] for q in b.values()])*100
    a.axhline(0, color=INK2, lw=1); a.vlines(x, v[:, 0]-100-v[:, 1], v[:, 0]-100+v[:, 1], color=C[0], lw=2); a.plot(x, v[:, 0]-100, "o", ms=10, color=C[0])
    for i, q in enumerate(v): a.text(i+.09, q[0]-100, f"{q[0]-100:+.1f}%", va="center", size=11)
    a.set_xticks(x, [f"{k}°C\n{q[2]} days" for k, q in b.items()]); a.set_ylim(-5, 5); a.set_yticks([-4, -2, 0, 2, 4], ["−4%", "−2%", "0", "+2%", "+4%"]); clean(a); a.set_xlim(-.4, 5.6); a.set_xlabel("Daily maximum heat index")
    c = R["correlation"]; head(f, "Hot days bring slightly more hospital admissions, but the link is weak", f"Urgent admissions compared with the same weekday in the four weeks either side. Bars: 95% interval.\nRank correlation with heat: {c['season_and_weekday_adjusted']:.2f} after this adjustment ({c['raw_spearman']:.2f} before).", SIH+"\nHolidays and 1st of month excluded."); save(f, "7_admissions_by_heat_band.png")

def ages():
    G = ["0-4", "5-59", "60-79", "80+"]; f, ax = plt.subplots(1, 5, figsize=(15.5, 5.6), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.35]}); f.subplots_adjust(left=.045, right=.985, top=.76, bottom=.17, wspace=.25)
    for a, n in zip(ax, G):
        d = R["age"][n]; g, r, l, h = (np.array(d[c]) for c in ("grid", "rr", "lo", "hi")); a.fill_between(g, l, h, color=SEQ[0], lw=0); a.plot(g, r, color=C[0], lw=2); a.axhline(1, color=INK2, lw=1); v = d["hi40"]; a.plot(40, v[0], "o", color=C[1], ms=8)
        a.text(40, 1.36, f"{pct(v[0])} at 40°C\n({pct(v[1])} to {pct(v[2])})", ha="right", va="center", size=10); a.set_ylim(.8, 1.5); a.set_xlim(20, 45); a.set_xticks([20, 28, 36, 44]); a.set_title(f"Aged {n.replace('-', '–')}", loc="left", size=12, weight="bold"); clean(a); a.set_xlabel("Daily max heat index, °C")
    ax[0].set_ylabel("Relative risk of admission"); b = ax[4]; T = [("80+", "80+"), ("60-79", "60-79"), ("all", "all")]
    for y, (k, m) in enumerate(T):
        for dy, src, col, lab in ((.13, M["groups"][m]["rr_hi40"], C[1], "Deaths"), (-.13, R["age"][k]["hi40"], C[0], "Admissions")): b.plot([(z-1)*100 for z in src[1:]], [y+dy]*2, color=col, lw=2); b.plot((src[0]-1)*100, y+dy, "o", ms=8, color=col, label=lab if y == 0 else None)
    b.axvline(0, color=INK2, lw=1); b.set_yticks(range(3), ["80+", "60–79", "All ages"]); b.set_ylim(-.5, 2.9); b.set_xlim(-8, 36); b.set_xticks([0, 10, 20, 30], ["0", "+10%", "+20%", "+30%"]); clean(b, "x"); b.set_title("Added risk at 40°C:\ndeaths vs admissions", loc="left", size=12, weight="bold"); b.legend(frameon=False, loc="upper right", ncol=2, fontsize=9.5, handletextpad=.2, columnspacing=.8)
    head(f, "Heat clearly raises hospital admissions only after age 80", f"Effects add up over 8 days, relative to a {R['reference']:.0f}°C day. Shading and lines: 95% interval.", SIH+" Deaths: SIM/DATASUS."); save(f, "8_admissions_by_age.png")

def causes():
    d = R["cause"]; con = [k for k in d if "control" in k]; o = sorted([k for k in d if k not in con], key=lambda k: d[k]["hi40"][0]); names = con+o; y = np.r_[np.arange(len(con)), np.arange(len(o))+len(con)+.6]
    tot = R["age"]["all"]["per_year"]; sg = lambda v: f"{v:+.0f}".replace("-0", "0").replace("+0", "0") if round(v) == 0 else f"{v:+.0f}"
    f, a = plt.subplots(figsize=(14, 6.8)); f.subplots_adjust(left=.17, right=.56, top=.77, bottom=.15); a.axvline(0, color=INK2, lw=1); tr = a.get_yaxis_transform(); X = (1.04, 1.40, 1.76)
    for x, h in zip(X, ("Change at 40°C\n(95% interval)", "Admissions a year\n(share of urgent)", "Extra a year from extreme\nheat (95% interval)")): a.text(x, y[-1]+.62, h, transform=tr, va="bottom", size=10.5, weight="bold")
    for yy, k in zip(y, names):
        q = d[k]; v = [(z-1)*100 for z in q["hi40"]]; e = q["extreme_per_year"]; c = CTRL if k in con else C[0]; a.plot(v[1:], [yy]*2, color=c, lw=2); a.plot(v[0], yy, "o", ms=9, color=c)
        n = f"{q['per_year']:,}" + ("" if k.startswith("Scheduled") else f"  ({q['per_year']/tot:.1%})")
        for x, t_ in zip(X, (f"{sg(v[0])}%  ({sg(v[1])} to {sg(v[2])})", n, f"{sg(e[0])}  ({sg(e[1])} to {sg(e[2])})")): a.text(x, yy, t_, transform=tr, va="center", size=10.5)
    a.set_yticks(y, [k.replace(" (control)", "\n(control)") for k in names]); a.set_ylim(-.5, y[-1]+.5); a.set_xlim(-20, 100); a.set_xticks([-20, 0, 20, 40, 60, 80, 100], ["−20%", "0", "+20%", "+40%", "+60%", "+80%", "+100%"]); clean(a, "x")
    head(f, "Dehydration and gut infections rise the most in heat", f"Percent change in admissions at a 40°C heat index against a {R['reference']:.0f}°C day. Heat should not affect the controls.", SIH+f"\nExtreme heat = days above the 95th percentile ({R['p95']:.1f}°C). Shares are of the {tot:,} urgent natural-cause admissions a year. Several causes were tested, so results whose interval nearly reaches zero could be chance."); save(f, "9_admissions_by_cause.png")

def regions():
    d = pd.read_csv(p("data/hospital_regions.csv"), encoding="utf-8-sig").set_index("region"); q = g.join(d[["shrunk"]], on="region"); f = plt.figure(figsize=(14, 7)); a, b = f.add_axes([.01, .10, .56, .72]), f.add_axes([.71, .13, .27, .70])
    cm, nm = LinearSegmentedColormap.from_list("d", ["#338ced", MID, "#eb6263"] if DARK else ["#257de0", MID, "#ec4647"]), Normalize(-15, 15); q.assign(v=(q.shrunk-1)*100).plot("v", ax=a, cmap=cm, norm=nm, edgecolor="none"); rg = q.dissolve("region"); rg.boundary.plot(ax=a, color=BG, lw=1.4); frame(a)
    big = q.assign(area=q.area).sort_values("area").groupby("region").geometry.last().representative_point()
    order = d.rr.sort_values().index; num2 = {r: len(order)-i for i, r in enumerate(order)}
    for r, pt in big.items(): a.text(pt.x, pt.y, num2[r], ha="center", va="center", size=9.5, weight="bold", bbox=dict(boxstyle="circle,pad=.2", fc=BG, ec=INK2, lw=.8))
    c = f.colorbar(plt.cm.ScalarMappable(nm, cm), cax=f.add_axes([.05, .15, .2, .022]), orientation="horizontal", ticks=[-15, 0, 15]); c.outline.set_visible(False); c.ax.set_xticklabels(["−15%", "0", "+15%"]); c.ax.set_title("Pooled estimate at 40°C", size=10, loc="left", color=INK2)
    y = np.arange(len(d)); b.axvline(0, color=INK2, lw=1); D = d.loc[order]; b.hlines(y, (D.lo-1)*100, (D.hi-1)*100, color=C[0], lw=2); b.plot((D.rr-1)*100, y, "o", ms=7, color=C[0]); b.set_yticks(y, [f"{num2[r]}  {r}" for r in order]); b.set_xlim(-20, 35); b.set_xticks([-20, 0, 20], ["−20%", "0", "+20%"]); clean(b, "x"); b.set_title("Region on its own, 95% interval", size=11, loc="left", color=INK2)
    P = R["region_pool"]; head(f, "No clear difference between regions in how heat affects admissions", f"Change in urgent admissions at a local 40°C heat index against a {R['reference']:.0f}°C day, by planning region. Map colours are pulled toward the city average because single-region estimates are noisy.", SIH+f" Region from home postcode; {R['share_placed']:.0%} of admissions placed."); save(f, "10_map_heat_effect_by_region.png")

def rates():
    d = pd.read_csv(p("data/hospital_bairros.csv"), encoding="utf-8-sig").set_index("bairro"); q = g.join(d[["asr"]]); f = plt.figure(figsize=(14, 6.6)); a, b = f.add_axes([.01, .08, .60, .74]), f.add_axes([.68, .15, .30, .66]); cut = np.nanquantile(q.asr, [0, .2, .4, .6, .8, 1])
    q[q.asr.isna()].plot(ax=a, color=ND, edgecolor=BG, lw=.5); q[q.asr.notna()].plot("asr", ax=a, cmap=ListedColormap(SEQ), norm=BoundaryNorm(cut, 5), edgecolor=BG, lw=.5); H.boundary.plot(ax=a, color=C[1], lw=1.5); frame(a)
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=SEQ[i], label=f"{cut[i]:.0f}–{cut[i+1]:.0f}") for i in range(5)]+[plt.Rectangle((0, 0), 1, 1, fc=ND, label="not ranked"), Line2D([], [], color=C[1], lw=2, label="20 hottest bairros")], ncol=4, loc="upper left", bbox_to_anchor=(0, 1.13), frameon=False, fontsize=9.5, title="Admissions per 1,000 people a year", title_fontsize=9.5, alignment="left")
    z = q[q.asr.notna()]; hh = z.index.isin(H.index); b.scatter(z.income[~hh], z.asr[~hh], s=26, color=DOT2, lw=0); b.scatter(z.income[hh], z.asr[hh], s=40, color=C[1], ec=BG, lw=.6); b.set_xscale("log"); b.set_xticks([1500, 3000, 6000, 12000], ["1,500", "3,000", "6,000", "12,000"]); b.minorticks_off(); b.set_xlabel("Mean income of household heads, R$ a month (log scale)"); b.set_ylabel("Admissions per 1,000"); clean(b); b.set_ylim(0); b.set_title(f"Against income: rank correlation {R['rate_corr']['income']:.2f}".replace("-", "−"), size=11, loc="left")
    head(f, "Public hospital use follows income more than heat", f"Urgent admissions per 1,000 residents, age-adjusted, Apr 2022–Dec 2025. Rank correlation with downscaled heat is {R['rate_corr']['air']:.2f}.", SIH.replace("2016–2025 (Mar 2020–Mar 2022 left out)", "Apr 2022–Dec 2025").replace("Heat: downscaled heat index, estimated from ERA5-Land.", "Heat: HeatReady downscaled.")+" Private care, common in richer areas, is missing. Rates omit admissions that could not be placed."); save(f, "11_map_admission_rates.png")

if __name__ == "__main__":
    for fn in (correlation, ages, causes, regions, rates): fn()
