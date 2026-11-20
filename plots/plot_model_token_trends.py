"""Plot LLM token-limit trends over time (context window & output cap).

Produces a two-panel publication-quality figure:
    Panel A: max context / input window over time
    Panel B: max output limit over time

Figure 1 of the paper. The data are the public limits listed in CSV_DATA below.

Usage:
    python plots/plot_model_token_trends.py --out-dir figs
writes model_token_trends.{pdf,png,svg} into --out-dir.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
from matplotlib.lines import Line2D

# Paper-style rcParams; figsize matches single-column width (about 3.5 inch) so
# LaTeX does not downscale and 9pt source text renders at 9pt.
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.labelsize": 10,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

try:
    from adjustText import adjust_text
    HAS_ADJUST_TEXT = True
except ImportError:
    HAS_ADJUST_TEXT = False


CSV_DATA = """provider,model,release_date,max_context,max_output,context_type,note
OpenAI,GPT-4,2023-03-01,8192,8192,official_api,baseline older API model
OpenAI,GPT-4o,2024-05-01,128000,16384,official_api,OpenAI API
OpenAI,GPT-4.1,2025-04-01,1047576,32768,official_api,OpenAI API
OpenAI,GPT-5,2025-08-01,400000,128000,official_api,OpenAI API
OpenAI,GPT-5.4,2026-01-01,1050000,128000,official_api,OpenAI API
OpenAI,GPT-5.5,2026-04-01,1050000,128000,official_api,OpenAI API
Anthropic,Claude Haiku 4.5,2025-10-01,200000,64000,official_api,Anthropic Messages API
Anthropic,Claude Sonnet 4.6,2026-02-01,1000000,128000,official_api,Anthropic Messages API
Anthropic,Claude Opus 4.7,2026-04-01,1000000,128000,official_api,Anthropic Messages API
Google,Gemini 2.5 Pro,2025-03-01,1048576,65536,official_api,Google Gemini API
Google,Gemini 3.1 Pro,2026-04-01,1048576,65536,official_api,Google Gemini API
DeepSeek,DeepSeek V4 Pro,2026-04-01,1048576,,official_context_only,DeepSeek API (V4 Pro tier); max output not separately published
Qwen,Qwen3-235B Thinking 2507,2025-07-01,262144,81920,official_api,"Qwen docs; native 262k, extendable to 1M"
Mistral,Mistral Large 3,2025-12-01,256000,,official_context_only,Mistral docs; no separate fixed max output cap
Kimi,Kimi K2.6,2026-04-01,256000,,official_context_only,Kimi API model list; max output not separately published
"""


PROVIDER_COLORS = {
    "OpenAI":    "#4E79A7",
    "Anthropic": "#F28E2B",
    "DeepSeek":  "#00A6A6",
    "Qwen":      "#E15759",
    "Mistral":   "#B07AA1",
    "Google":    "#8E63CE",
    "Kimi":      "#EDC948",
}

BG_COLOR = "#FFFFFF"
GRID_COLOR = "#D9D9D6"
TEXT_COLOR = "#1F2937"

MILESTONE_MODELS = {
    "GPT-4",
    "GPT-4o",
    "GPT-4.1",
    "GPT-5.5",
    "Claude Opus 4.7",
    "Gemini 3.1 Pro",
    "DeepSeek V4 Pro",
    "Qwen3-235B Thinking 2507",
}

LABEL_OVERRIDES = {
    "Qwen3-235B Thinking 2507": "Qwen3-235B Thinking",
}

# Hand-tuned offsets (dx_pt, dy_pt, ha, va) for crowded panel-A 1M region.
# Three milestone labels are pulled apart with leader lines so they don't
# overlap on a 3.4-inch single column. Other labels fall back to inline.
MANUAL_LABEL_POS = {
    # Narrow single-column layout, keep labels close to their points and
    # nudge so they don't collide with the panel title above or x-axis below.
    ("GPT-4",            "max_context"): (  6,  -2, "left",  "top"),
    ("GPT-4.1",          "max_context"): (-30, -14, "right", "top"),
    ("Claude Opus 4.7",  "max_context"): ( -2, -22, "right", "top"),
    ("GPT-4",            "max_output"):  (  6,  -2, "left",  "top"),
    ("GPT-4.1",          "max_output"):  (-30, -10, "right", "top"),
    ("GPT-5",            "max_output"):  (  6, -12, "left",  "top"),
}

FOOTNOTE = (
    "Limits are taken from official API/model-card documentation where available. "
    "Some open-weight or hosted models do not publish a separate fixed max-output cap; "
    "these are omitted from the output panel. Product UI limits and cloud deployment "
    "caps may differ. Dates are rounded to month for visualization."
)


def load_dataframe() -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(CSV_DATA))
    df["release_date"] = pd.to_datetime(df["release_date"])
    df["max_context"] = pd.to_numeric(df["max_context"], errors="coerce")
    df["max_output"] = pd.to_numeric(df["max_output"], errors="coerce")
    return df


def style_axis(ax: plt.Axes, ylabel: str, title: str) -> None:
    ax.set_facecolor(BG_COLOR)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=10))
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: _format_token_count(v))
    )
    ax.yaxis.set_minor_locator(
        mticker.LogLocator(base=10.0, subs=tuple(range(2, 10)), numticks=12)
    )
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())

    # Sparser tick spacing so labels don't overlap on a 3.4-inch column.
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(1, 7)))

    ax.grid(True, which="major", color=GRID_COLOR, linewidth=0.6, alpha=0.9)
    ax.grid(True, which="minor", color=GRID_COLOR, linewidth=0.3, alpha=0.5)
    ax.set_axisbelow(True)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID_COLOR)

    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    ax.set_ylabel(ylabel, color=TEXT_COLOR, fontsize=10, labelpad=2)
    ax.set_title(title, color=TEXT_COLOR, fontsize=10, loc="left", pad=3,
                 fontweight="bold")


def _format_token_count(v: float) -> str:
    if v <= 0:
        return ""
    if v >= 1_000_000:
        out = v / 1_000_000
        return f"{out:.0f}M" if out >= 10 or out == int(out) else f"{out:.1f}M"
    if v >= 1_000:
        out = v / 1_000
        return f"{out:.0f}K" if out >= 10 or out == int(out) else f"{out:.1f}K"
    return f"{v:.0f}"


def plot_panel(
    ax: plt.Axes,
    df: pd.DataFrame,
    value_col: str,
    ylabel: str,
    title: str,
    draw_frontier: bool = True,
    label_models: set | None = None,
) -> list:
    sub = df.dropna(subset=[value_col]).copy()
    sub = sub.sort_values("release_date")

    text_artists: list = []
    labelled = label_models if label_models is not None else MILESTONE_MODELS

    for _, row in sub.iterrows():
        provider = row["provider"]
        color = PROVIDER_COLORS.get(provider, "#888888")
        is_extended = row["context_type"] == "extended/evaluated"
        marker_kwargs = dict(
            s=20,
            edgecolors=color,
            linewidths=1.0,
            zorder=3,
        )
        if is_extended:
            marker_kwargs.update(facecolors="none", alpha=0.9)
        else:
            marker_kwargs.update(facecolors=color, alpha=0.85)

        ax.scatter(row["release_date"], row[value_col], **marker_kwargs)

        if row["model"] in labelled:
            label = LABEL_OVERRIDES.get(row["model"], row["model"])
            spec = MANUAL_LABEL_POS.get((row["model"], value_col))
            if spec is not None:
                dx, dy, ha, va = spec
                txt = ax.annotate(
                    label,
                    xy=(row["release_date"], row[value_col]),
                    xytext=(dx, dy), textcoords="offset points",
                    fontsize=9, color=TEXT_COLOR,
                    ha=ha, va=va, zorder=5,
                    arrowprops=dict(arrowstyle="-", color=TEXT_COLOR,
                                    alpha=0.45, lw=0.5,
                                    shrinkA=1, shrinkB=2),
                )
            else:
                txt = ax.text(
                    row["release_date"], row[value_col], label,
                    fontsize=9, color=TEXT_COLOR,
                    ha="left", va="bottom", zorder=4,
                )
                text_artists.append(txt)

    if draw_frontier and not sub.empty:
        frontier = sub.sort_values("release_date").copy()
        running_max: list[float] = []
        cur = 0.0
        for v in frontier[value_col].to_numpy():
            cur = max(cur, float(v))
            running_max.append(cur)
        frontier["_frontier"] = running_max
        frontier_pts = frontier.drop_duplicates(subset="_frontier", keep="first")
        ax.plot(
            frontier_pts["release_date"],
            frontier_pts["_frontier"],
            color=TEXT_COLOR,
            linewidth=0.9,
            alpha=0.35,
            linestyle="--",
            zorder=2,
            label="_frontier",
        )

    style_axis(ax, ylabel=ylabel, title=title)
    return text_artists


def build_legend(fig: plt.Figure, providers_present: list[str]) -> None:
    provider_handles = [
        Line2D(
            [0], [0],
            marker="o", linestyle="",
            markerfacecolor=PROVIDER_COLORS[p],
            markeredgecolor=PROVIDER_COLORS[p],
            markersize=6,
            label=p,
        )
        for p in providers_present
    ]
    marker_handles = [
        Line2D([0], [0], marker="o", linestyle="",
               markerfacecolor="#555555", markeredgecolor="#555555",
               markersize=6, label="Official API limit"),
        Line2D([0], [0], marker="o", linestyle="",
               markerfacecolor="none", markeredgecolor="#555555",
               markersize=6, markeredgewidth=1.4,
               label="Extended / evaluated"),
        Line2D([0], [0], color=TEXT_COLOR, linestyle="--",
               linewidth=0.9, alpha=0.5, label="Maximum length"),
    ]

    # Single combined legend at the very bottom, providers + frontier marker.
    # bbox_to_anchor y picked to clear the x-axis tick labels (subplots_adjust
    # bottom=0.36 leaves room).
    all_handles = provider_handles + [marker_handles[-1]]  # drop "Extended"
    leg = fig.legend(
        handles=all_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=4,
        frameon=False,
        fontsize=9,
        handletextpad=0.3,
        columnspacing=0.9,
    )
    for txt in leg.get_texts():
        txt.set_color(TEXT_COLOR)


def make_figure(df: pd.DataFrame) -> plt.Figure:
    # Don't override font.family, keep the Times New Roman set at module top.
    plt.rcParams.update({
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "savefig.facecolor": BG_COLOR,
        "figure.facecolor": BG_COLOR,
    })

    # True single-column width (3.5 inch) -> no LaTeX downscale -> fonts at
    # native size. Leave extra bottom space (0.32) for the legend so it does
    # not crowd the x-axis.
    fig, axes = plt.subplots(
        1, 2, figsize=(3.5, 2.7), dpi=300,
        sharex=True,
    )
    fig.subplots_adjust(left=0.15, right=0.99, top=0.90, bottom=0.34,
                        wspace=0.55)
    fig.patch.set_facecolor(BG_COLOR)

    # Panels are narrow, keep only 3 sparse milestone labels per panel.
    panel_a_labels = {"GPT-4", "GPT-4.1", "Claude Opus 4.7"}
    panel_b_labels = {"GPT-4", "GPT-4.1", "GPT-5"}
    text_a = plot_panel(
        axes[0], df,
        value_col="max_context",
        ylabel="Max context (tokens)",
        title="A. Max context window",
        label_models=panel_a_labels,
    )
    text_b = plot_panel(
        axes[1], df,
        value_col="max_output",
        ylabel="Max output (tokens)",
        title="B. Max output limit",
        label_models=panel_b_labels,
    )

    if HAS_ADJUST_TEXT:
        for ax, texts in ((axes[0], text_a), (axes[1], text_b)):
            if texts:
                try:
                    adjust_text(
                        texts,
                        ax=ax,
                        expand=(1.4, 1.6),
                        force_text=(0.6, 0.8),
                        force_static=(0.4, 0.6),
                        arrowprops=dict(arrowstyle="-", color=TEXT_COLOR,
                                        alpha=0.45, lw=0.5,
                                        shrinkA=2, shrinkB=2),
                    )
                except Exception:
                    pass

    providers_present = sorted(df["provider"].unique(),
                               key=lambda p: list(PROVIDER_COLORS).index(p))
    build_legend(fig, providers_present)

    # No suptitle, no footnote, title becomes paper caption to save space.
    return fig


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default="figs")
    out_dir = Path(ap.parse_args().out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataframe()
    fig = make_figure(df)

    paths = {
        "pdf": out_dir / "model_token_trends.pdf",
        "png": out_dir / "model_token_trends.png",
        "svg": out_dir / "model_token_trends.svg",
    }
    for fmt, path in paths.items():
        fig.savefig(path, format=fmt, dpi=300, bbox_inches="tight",
                    facecolor=BG_COLOR)
    plt.close(fig)

    print("Wrote:")
    for path in paths.values():
        print(f"  {path}")
    if not HAS_ADJUST_TEXT:
        print("(adjustText not installed, labels placed without overlap optimization.)")


if __name__ == "__main__":
    main()
