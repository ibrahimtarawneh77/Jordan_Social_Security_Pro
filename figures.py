"""Reproducible charts that render without a graphical desktop."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import colormaps, rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from wordcloud import WordCloud

from analysis import frequencies, time_counts
from data_generation import LABELS, REACTIONS, SEED, sectors

INK = "#183550"
COLORS = {"positive": "#00796D", "negative": "#BD482D", "neutral": "#506BA8"}
FILES = (
    "chart1_sentiment_distribution.png",
    "chart2_reaction_breakdown.png",
    "chart3_sentiment_over_time.png",
    "chart4_peak_hours_heatmap.png",
    "chart5_wordcloud.png",
    "chart6_engagement_by_sector.png",
)
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.labelcolor": INK,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "grid.color": "#DBE4EC",
}


def canvas(title, height):
    fig = Figure(figsize=(10, height), dpi=160, facecolor="white")
    fig.text(0.02, 1 - 0.12 / height, title, va="top", size=16, weight="bold")
    return fig


def distribution(df):
    counts = df.sentiment_label.value_counts().reindex(LABELS, fill_value=0)
    fig = canvas("Generated sentiment labels", 2.65)
    ax = fig.add_axes((0.145, 0.065, 0.81, 0.71))
    for i, (label, count) in enumerate(counts.items()):
        pct = count / len(df)
        ax.barh(i, 1, height=0.56, color="#EBF1F5")
        ax.barh(i, pct, height=0.56, color=COLORS[label])
        ax.text(1.31, i, f"{count:,}   ({pct:.1%})", va="center", ha="right", weight="bold")
    ax.set(yticks=range(3), yticklabels=[s.title() for s in LABELS], xticks=[], xlim=(0, 1.32))
    ax.invert_yaxis()
    return fig


def reactions(df):
    totals = df[list(REACTIONS)].sum().sort_values(ascending=False)
    fig = canvas("Reaction counts excluding likes", 3.35)
    ax = fig.add_axes((0.125, 0.12, 0.84, 0.70))
    names = [name.removeprefix("reaction_").title() for name in totals.index]
    bars = ax.barh(names, totals, height=0.62, color="#326B8B")
    ax.bar_label(bars, labels=[f"{n:,}" for n in totals], padding=6, weight="bold")
    ax.set_xlim(0, max(int(totals.max()), 1) * 1.15)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="x")
    return fig


def trend(df):
    counts = time_counts(df)
    fig = canvas("Monthly comment counts by generated label", 4.45)
    axes = fig.subplots(3, 1, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.85, bottom=0.12, hspace=0.28)
    x = np.arange(len(counts))
    for ax, label in zip(axes, LABELS, strict=True):
        color = COLORS[label]
        y = counts[label].to_numpy()
        ax.plot(x, y, color=color, linewidth=1.8, marker="o", markersize=3.5)
        ax.fill_between(x, y, color=color, alpha=0.1)
        ax.text(
            -0.065,
            0.5,
            label.title(),
            va="center",
            ha="right",
            color=color,
            transform=ax.transAxes,
            weight="bold",
        )
        ax.set_ylim(0, max(1, counts.to_numpy().max()) * 1.1)
        ax.set_xlim(-0.4, len(counts) - 0.6)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=2, integer=True))
        ax.grid(axis="both")
    ticks = x[:: max(1, (len(x) + 7) // 8)]
    axes[-1].set_xticks(ticks, [counts.index[i].strftime("%b %y") for i in ticks])
    return fig


def hours(df):
    values = time_counts(df, by_hour=True).to_numpy().T
    values = np.vstack([values, values.sum(axis=0)])
    fig = canvas("Hourly comment counts by generated label", 3.15)
    ax = fig.add_axes((0.122, 0.21, 0.86, 0.55))
    # One scale for label rows. Totals have a separate neutral background.
    top = max(1, int(values[:3].max()))
    palette = colormaps["Blues"]
    grid = palette(0.04 + 0.91 * values / top)
    grid[-1] = (0.87, 0.92, 0.94, 1)
    ax.imshow(grid, aspect="auto")
    for (row, col), value in np.ndenumerate(values):
        ax.text(
            col,
            row,
            str(value),
            ha="center",
            va="center",
            size=9.5,
            weight="bold" if row == 3 else "normal",
            color="white" if row < 3 and value / top > 0.57 else INK,
        )
    ax.set_xticks(range(24), [f"{h:02d}" for h in range(24)], fontsize=9.5)
    ax.set_yticks(range(4), [label.title() for label in LABELS] + ["Total"])
    ax.set_xticks(np.arange(0.5, 24, 1), minor=True)
    ax.set_yticks(np.arange(0.5, 4, 1), minor=True)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.set_xlabel("Hour of day (24-hour clock)")
    return fig


def words(df):
    fig = canvas("Frequent words in the English templates", 3.55)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.72, bottom=0.025, wspace=0.06)
    for ax, label in zip(fig.subplots(1, 2), ("positive", "negative"), strict=True):
        counts = frequencies(df, label)
        ax.set_title(label.title(), color=COLORS[label], weight="bold", size=13)
        ax.axis("off")
        if counts:
            cloud = WordCloud(
                width=840,
                height=420,
                background_color="white",
                color_func=lambda *a, color=COLORS[label], **kw: color,
                max_words=30,
                prefer_horizontal=1,
                random_state=SEED,
            )
            ax.imshow(cloud.generate_from_frequencies(counts), interpolation="bilinear")
        else:
            ax.text(0.5, 0.5, "No terms", ha="center")
    return fig


def engagement(df):
    means = df.groupby(["sector", "sentiment_label"]).engagement_score.mean().unstack()
    means = means.reindex(index=sectors, columns=LABELS)
    fig = canvas("Mean interactions per comment by sector", 3.95)
    ax = fig.add_axes((0.24, 0.06, 0.74, 0.69))
    ax.set(xlim=(-0.5, 2.5), ylim=(4.5, -0.5), xticks=[], yticks=range(5), yticklabels=sectors)
    for x, label in enumerate(LABELS):
        color = COLORS[label]
        ax.text(x, -0.85, label.title(), color=color, ha="center", weight="bold", size=12)
        for y, value in enumerate(means[label]):
            ax.barh(y, 0.95, left=x - 0.475, height=0.90, color=color, alpha=0.08)
            ax.text(
                x,
                y,
                f"{value:.1f}" if pd.notna(value) else "—",
                ha="center",
                va="center",
                size=13,
                color=color,
                weight="bold",
            )
    return fig


def save_charts(df: pd.DataFrame, folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / name for name in FILES]
    with rc_context(STYLE):
        for path, draw in zip(
            paths, (distribution, reactions, trend, hours, words, engagement), strict=True
        ):
            figure = draw(df)
            figure.savefig(path, dpi=160)
            figure.clear()
    return paths
