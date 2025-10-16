from typing import Tuple, List
import numpy as np
import matplotlib.pyplot as plt
import os

def confusion_from_labels(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int, int, int, int]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, tn, fp, fn

def precision_recall_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    tp, tn, fp, fn = confusion_from_labels(y_true, y_pred)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    return precision, recall, acc

def plot_trajectories(trajs: List[np.ndarray], labels: np.ndarray, path: str):
    plt.figure()
    for t, lab in zip(trajs, labels):
        lw = 1.0 if lab == 0 else 2.0
        alpha = 0.7 if lab == 0 else 1.0
        plt.plot(t[:,0], t[:,1], linewidth=lw, alpha=alpha)
    plt.title('Trajectories (bold = predicted anomalies)')
    plt.xlabel('x'); plt.ylabel('y'); plt.axis('equal')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()

def lineplot(xs: List[float], ys: List[float], title: str, xlabel: str, ylabel: str, path: str):
    plt.figure()
    plt.plot(xs, ys, marker='o')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()
