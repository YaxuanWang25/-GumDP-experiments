"""Single-row legend shared by Figures 2 and 3."""

from matplotlib.font_manager import findfont, get_font
from matplotlib.ft2font import LoadFlags
from matplotlib.transforms import ScaledTranslation


def add_legend(fig, fontsize):
    handles, labels = fig.axes[0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.15 / fig.get_figheight()),
        ncol=len(labels),
        frameon=False,
        fontsize=fontsize,
        handlelength=1.6,
        handletextpad=0.35,
        columnspacing=0.9,
        borderaxespad=0.0,
    )

    # The manuscript centers entries by PDF glyph advances (1/1000 em).
    # Matplotlib positions them by FreeType text widths (1/64 pt).
    font = get_font(findfont(legend.get_texts()[0].get_fontproperties()))
    font.set_size(fontsize, 72)
    unscaled = LoadFlags.NO_SCALE | LoadFlags.NO_HINTING
    corrections = []
    for label in labels:
        font.set_text(label, 0, flags=LoadFlags.NO_HINTING)
        width = font.get_width_height()[0] / 64
        advances = (font.load_char(ord(c), flags=unscaled).horiAdvance for c in label)
        pdf_width = sum(round(w * 1000 / font.units_per_EM) for w in advances) * fontsize / 1000
        corrections.append(pdf_width - width)

    offset = -sum(corrections) / 2
    for line, text, delta in zip(legend.get_lines(), legend.get_texts(), corrections):
        line.set_linewidth(0.9)
        line.set_markersize(2.6)
        shift = ScaledTranslation(offset / 72, 0, fig.dpi_scale_trans)
        for obj in (line, text):
            obj.set_transform(obj.get_transform() + shift)
        offset += delta
    return legend
