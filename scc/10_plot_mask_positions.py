"""Where each substructure mask acts: halo stars in x-y, x-z and y-z, one column per mask.

Columns (a column is skipped if its mask is missing):
    everything | bound (Alex) | messy stream (Emily) | Nondh streams | Danny streams | leftovers
Rows: x-y, x-z, y-z projections in the host principal frame (z = disc normal), kpc.
Each panel is a 2D histogram of stellar mass (or star counts with --weights number) per pixel,
on one shared log colour scale, so the panels can be compared directly by eye.

Two ways to draw the mask columns:
    --mode full         (default) every star the mask flags. Masks overlap (98% of Nondh's
                        stars are also in Danny's list; ~9k Danny stars are bound), so a star
                        can appear in more than one column.
    --mode progressive  the disjoint pieces of 06: what each step removes that earlier steps
                        did not (bound -> messy -> Nondh -> Danny). Columns then add up to
                        "everything" exactly.
"leftovers" = stars kept by all masks (the all-masks selection) in both modes.

Optional radius range (e.g. the 150-250 kpc plateau): --r-range 150 250

Needs: <sim>-<snap>-halostars.npz (02/07) and <sim>-<snap>-streammasks.npz (05/07).
    python scc/10_plot_mask_positions.py
    python scc/10_plot_mask_positions.py --mode progressive
    python scc/10_plot_mask_positions.py --r-range 150 250 --extent 260

Output: <results-dir>/<sim>-<snap>/<sim>-<snap>-mask-positions[-progressive][-r150-250].png
"""
import argparse
import os

import numpy as np

# same names/colours as 06 (title colour of each column)
MASKS = [('bound', 'bound_alex', 'Alex bound', 'royalblue'),
         ('messy', 'messy', 'Emily messy streams', 'fuchsia'),
         ('nondh', 'nondh', 'Nondh streams', 'darkorange'),
         ('danny', 'danny', 'Danny streams', 'tomato')]
PROJECTIONS = [(0, 1, 'x', 'y'), (0, 2, 'x', 'z'), (1, 2, 'y', 'z')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sim', default='m12i')
    ap.add_argument('--snap', type=int, default=600)
    ap.add_argument('--mode', choices=['full', 'progressive'], default='full')
    ap.add_argument('--weights', choices=['mass', 'number'], default='mass')
    ap.add_argument('--r-range', type=float, nargs=2, default=None, metavar=('RMIN', 'RMAX'),
                    help='only stars with RMIN < r < RMAX [kpc]')
    ap.add_argument('--extent', type=float, default=300., help='half-width of each panel [kpc]')
    ap.add_argument('--pixel', type=float, default=2., help='pixel size [kpc]')
    ap.add_argument('--data-dir', default=os.environ.get('DIPOLE_DATA_DIR',
                                                         '/projectnb/fire-reflex/rpei/data'))
    ap.add_argument('--results-dir', default=os.environ.get('DIPOLE_RESULTS_DIR',
                                                            '/projectnb/fire-reflex/rpei/results'))
    args = ap.parse_args()
    tag = f'{args.sim}-{args.snap}'
    out_dir = os.path.join(args.results_dir, tag)
    os.makedirs(out_dir, exist_ok=True)

    d = np.load(os.path.join(args.data_dir, f'{tag}-halostars.npz'))
    sm = np.load(os.path.join(args.data_dir, f'{tag}-streammasks.npz'))
    if not np.array_equal(d['star_index'], sm['star_index']):
        raise SystemExit('streammasks.npz is not aligned with halostars.npz: rerun 05')
    xyz = d['xyz'].astype(np.float64)
    dist = d['dist'].astype(np.float64)
    w = d['mass'].astype(np.float64) if args.weights == 'mass' else np.ones(len(dist))
    keep = {'bound_alex': d['mask_bound_alex']} if 'mask_bound_alex' in d.files else {}
    keep.update({k[5:]: sm[k].astype(bool) for k in sm.files if k.startswith('mask_')})

    sel = np.ones(len(dist), bool)
    if args.r_range is not None:
        sel = (dist > args.r_range[0]) & (dist < args.r_range[1])

    # columns: (title, colour, boolean selection of stars to draw)
    columns = [('everything', 'black', sel)]
    cur = sel.copy()                                   # kept by all masks so far
    for name, key, label, color in MASKS:
        if key not in keep:
            print(f'(no mask for {name}: column skipped)')
            continue
        removed = ~keep[key]
        columns.append((label, color, sel & removed if args.mode == 'full' else cur & removed))
        cur &= keep[key]
    columns.append(('leftovers', 'dimgray', cur))

    W_tot = w[sel].sum()
    for label, _, m in columns:
        print(f'{label:20s} {m.sum():10,d} stars  {100 * w[m].sum() / W_tot:6.2f}% of the '
              f'{args.weights}')

    # ---------------------------------------------------------------- plot --
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    edges = np.arange(-args.extent, args.extent + args.pixel / 2, args.pixel)
    hists = [[np.histogram2d(xyz[m, i], xyz[m, j], bins=[edges, edges], weights=w[m])[0]
              for i, j, _, _ in PROJECTIONS] for _, _, m in columns]
    # one colour scale for all panels: from one typical star particle to the brightest pixel
    vmax = max(h.max() for row in hists for h in row)
    vmin = np.median(w[sel])
    norm = LogNorm(vmin=vmin, vmax=vmax)
    unit = r'$M_\odot$' if args.weights == 'mass' else 'stars'

    ncol = len(columns)
    fig, axes = plt.subplots(3, ncol, figsize=(2.6 * ncol + 0.8, 8.8), sharex=True, sharey=True,
                             squeeze=False)
    for c, (label, color, m) in enumerate(columns):
        for r, (i, j, xl, yl) in enumerate(PROJECTIONS):
            ax = axes[r, c]
            h = np.ma.masked_less_equal(hists[c][r], 0)
            im = ax.pcolormesh(edges, edges, h.T, norm=norm, cmap='magma_r', rasterized=True)
            ax.set_aspect('equal')
            ax.plot(0, 0, '+', color='cyan', ms=6, mew=1)          # host centre
            ax.tick_params(labelbottom=True)      # each row has its own horizontal axis
            ax.set_xlabel(f'{xl} [kpc]', labelpad=1)
            if c == 0:
                ax.set_ylabel(f'{yl} [kpc]')
            if r == 0:
                ax.set_title(f'{label}\n{m.sum():,d} stars, {100 * w[m].sum() / W_tot:.1f}%',
                             fontsize=9, color=color)
    fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01,
                 label=f'{unit} per {args.pixel:g} kpc pixel')

    title = f'{args.sim}: stars flagged by each mask'
    if args.mode == 'progressive':
        title += ' (progressive: what each step adds)'
    if args.r_range is not None:
        title += f', {args.r_range[0]:g} < r < {args.r_range[1]:g} kpc'
    if args.snap != 600:
        title += f' (snapshot {args.snap})'
    fig.suptitle(title, fontsize=12)

    suffix = '' if args.mode == 'full' else '-progressive'
    if args.weights == 'number':
        suffix += '-number'
    if args.r_range is not None:
        suffix += f'-r{args.r_range[0]:g}-{args.r_range[1]:g}'
    out = os.path.join(out_dir, f'{tag}-mask-positions{suffix}.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print('saved', out)


if __name__ == '__main__':
    main()
