#!/usr/bin/env python
import argparse, csv
from pathlib import Path
import numpy as np
from db_trad.datasets import make_synthetic_subsets
from db_trad.db_trad import db_trad_labels
from db_trad.utils import precision_recall_accuracy, lineplot, plot_trajectories

def main():
    parser = argparse.ArgumentParser(description='Run DB-TRAD experiments on synthetic trajectory subsets.')
    parser.add_argument('--n-subsets', type=int, default=5)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--eps', type=float, nargs='+', default=[0.6, 0.7, 0.8, 0.9])
    parser.add_argument('--min-trs', type=int, nargs='+', default=[20, 25])
    parser.add_argument('--make-plots', action='store_true')
    parser.add_argument('--outdir', type=str, default='examples/outputs')
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    subsets = make_synthetic_subsets(n_subsets=args.n_subsets, seed=args.seed)

    for eps in args.eps:
        for min_trs in args.min_trs:
            results = []
            y_prec, y_rec = [], []
            x_sizes = []
            for k in range(1, len(subsets) + 1):
                trajs = []
                y_true_all = []
                for (tr, y) in subsets[:k]:
                    trajs.extend(tr)
                    y_true_all.append(y)
                y_true = np.concatenate(y_true_all, axis=0)
                y_pred = db_trad_labels(trajs, eps=eps, min_trs=min_trs)
                prec, rec, acc = precision_recall_accuracy(y_true, y_pred)
                size = len(y_true)
                results.append((size, prec, rec, acc))
                x_sizes.append(size); y_prec.append(prec); y_rec.append(rec)
                if args.make_plots and k == 1:
                    plot_trajectories(trajs, y_pred, path=str(outdir / f'sample_trajs_eps{eps}_min{min_trs}.png'))
            csv_path = outdir / f'metrics_eps{eps}_min{min_trs}.csv'
            with open(csv_path, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['n_trajectories', 'precision', 'recall', 'accuracy'])
                for row in results:
                    w.writerow(row)
            if args.make_plots:
                lineplot(x_sizes, y_prec, title=f'Precision vs. Training Size (eps={eps}, MinTrs={min_trs})',
                         xlabel='Number of trajectories', ylabel='Precision',
                         path=str(outdir / f'precision_vs_training_size_eps{eps}_min{min_trs}.png'))
                lineplot(x_sizes, y_rec, title=f'Recall vs. Training Size (eps={eps}, MinTrs={min_trs})',
                         xlabel='Number of trajectories', ylabel='Recall',
                         path=str(outdir / f'recall_vs_training_size_eps{eps}_min{min_trs}.png'))
    print(f'Wrote results to: {outdir.resolve()}')

if __name__ == '__main__':
    main()
