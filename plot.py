"""Build the README figure from results/sensitivity.csv without retraining."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from digits import ROOT


def draw():
    with (ROOT / 'results/sensitivity.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    groups = {g: {int(r['seed']): r for r in rows if float(r['gamma']) == g}
              for g in (.001, .01)}
    if not groups[.001] or groups[.001].keys() != groups[.01].keys():
        raise ValueError('Need matching seeds for both settings')
    seeds = sorted(groups[.001])
    x = np.arange(len(seeds))
    ink, teal, red = '#172e46', '#007a78', '#c04b30'
    fig, ax = plt.subplots(figsize=(12, 5.1))
    fig.subplots_adjust(left=.073, right=.978, top=.76, bottom=.31)
    fig.text(.073, .905, 'RBF SVM on Digits', fontsize=20, weight='bold', color=ink)
    fig.text(.073, .827, f'{len(seeds)} stratified splits     /     898 training images     /     899 test images     /     C = 1',
             fontsize=12, color='#506277')
    acc = {g: [float(groups[g][s]['accuracy']) * 100 for s in seeds] for g in groups}
    ax.vlines(x, acc[.01], acc[.001], color='#c5d4df', lw=2.5)
    for g, color in [(.001, teal), (.01, red)]:
        ax.scatter(x, acc[g], color=color, s=60, zorder=3, label=f'gamma = {g}   ({np.mean(acc[g]):.2f}% mean)')
    ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1.01, 1.16), ncol=2, fontsize=11)
    ax.set(ylim=(73, 102), xlim=(-.6, len(seeds)-.4))
    ax.set_yticks(range(75, 101, 5), [f'{i}%' for i in range(75, 101, 5)])
    ax.set_xticks(x, [str(s) for s in seeds])
    ax.tick_params(length=0, colors='#516478', labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e4ebef')
    ax.spines[:].set_visible(False)
    tr = ax.get_xaxis_transform()
    ax.text(-.67, -.087, 'Seed', transform=tr, ha='right', fontsize=10, color=ink)
    for i, s in enumerate(seeds):
        label = groups[.01][s]['most_frequent_wrong_prediction']
        ax.text(i, -.275, label, transform=tr, ha='center', va='center', color=ink,
                weight='bold', fontsize=12, bbox=dict(boxstyle='round,pad=.38',
                fc={'8':'#f9ded1','5':'#dbeaf5','3':'#ede3f7'}.get(label, '#eeeeee'), ec='none'))
    fig.text(.073, .058, 'Boxed digits show the most frequent incorrect prediction for gamma = 0.01 in each split.',
             fontsize=11.5, color=ink)
    fig.savefig(ROOT / 'results/splits.png', dpi=150, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    draw()
