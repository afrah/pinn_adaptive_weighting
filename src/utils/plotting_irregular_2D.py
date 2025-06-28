import os
import sys
from matplotlib.animation import FuncAnimation
import seaborn as sns

import numpy as np
import matplotlib.pyplot as plt

from mpl_toolkits.axes_grid1 import ImageGrid

import numpy as np
import matplotlib.tri as tri


import matplotlib.pyplot as plt


from mpl_toolkits.axes_grid1 import ImageGrid


def update_contourf_irregular_2D(frame_number, xs, ys, data, axsets, pcfsets, kwargs):
    list_of_collections = []
    for x, y, d, ax, pcfset, kw in zip(xs, ys, data, axsets, pcfsets, kwargs):
        pcfset = ax.scatter(x, y, c=d[frame_number, :], **kw)  # shading='gouraud' ,
        list_of_collections.append(pcfset)
    return list_of_collections


def grid_contour_plots_irregular_2D(
    data,
    nrows_ncols,
    titles,
    x,
    y,
    timeStp,
    dirname,
    ticks,
    fontsize,
    labelsize,
    axes_pad,
):
    npts = 200
    fig = plt.figure(figsize=(15, 15))
    xi = np.linspace(x.min(), x.max(), npts)
    yi = np.linspace(y.min(), y.max(), npts)

    grid = ImageGrid(
        fig,
        111,
        direction="row",
        nrows_ncols=nrows_ncols,
        label_mode="1",
        axes_pad=axes_pad,
        share_all=False,
        cbar_mode="each",
        cbar_location="right",
        cbar_size="5%",
        cbar_pad=0.0,
    )

    # CREATE ARGUMENTS DICT FOR CONTOURPLOTS
    minmax_list = []
    kwargs_list = []
    for d in data:
        minmax_list.append([np.min(d[timeStp, :]), np.max(d[timeStp, :])])
        kwargs_list.append(
            dict(cmap="coolwarm", vmin=minmax_list[-1][0], vmax=minmax_list[-1][1])
        )

    axsets = []
    # CREATE PLOTS
    pcfsets = []
    for ax, z, kwargs, minmax, title in zip(
        grid, data, kwargs_list, minmax_list, titles
    ):
        triang = tri.Triangulation(x, y)
        interpolator = tri.LinearTriInterpolator(triang, z[timeStp, :])
        Xi, Yi = np.meshgrid(xi, yi)
        zi = interpolator(Xi, Yi)

        pcf = [
            ax.pcolormesh(xi, yi, zi, shading="gouraud", **kwargs)
        ]  # shading='gouraud' ,
        pcfsets.append(pcf)
        cb = ax.cax.colorbar(
            pcf[0], ticks=np.linspace(minmax[0], minmax[1], ticks), format="%.3e"
        )
        cb.ax.tick_params(labelsize=labelsize)
        ax.cax.tick_params(labelsize=labelsize)
        ax.set_title(title, fontsize=fontsize, pad=7)
        ax.set_ylabel("y", labelpad=labelsize, fontsize=fontsize, rotation="horizontal")
        ax.set_xlabel("x", fontsize=fontsize)
        ax.tick_params(labelsize=labelsize)
        ax.set_xlim(x.min(), x.max())
        ax.set_ylim(y.min(), y.max())
        ax.set_aspect("equal")
        axsets.append(ax)

    fig.set_size_inches(15, 15, True)
    # fig.subplots_adjust(left=0.7, bottom=0, right=2.2, top=1, wspace=None, hspace=None)
    plt.savefig(dirname, dpi=300, bbox_inches="tight")
    plt.close(
        "all",
    )
    return fig, axsets, pcfsets, kwargs_list


#########################################################


def draw_contourf_irregular_2D(
    time,
    xfa,
    yfa,
    data,
    titles,
    nrows_ncols,
    dirname,
    values,
    ticks=5,
    fontsize=10,
    labelsize=7,
    axes_pad=1.4,
):
    """
    draw results
    """
    # minmax = [xfa.min(), xfa.max(), yfa.min(), yfa.max()]
    print("nrows_ncols", nrows_ncols)
    (nrows, ncols) = nrows_ncols

    for index in values:
        file = os.path.join(dirname, f"tricontourf_{index}.png")
        fig, axsets, pcfsets, kwargs_list = grid_contour_plots_irregular_2D(
            data,
            nrows_ncols,
            titles,
            xfa,
            yfa,
            index,
            file,
            ticks,
            fontsize=fontsize,
            labelsize=labelsize,
            axes_pad=axes_pad,
        )
