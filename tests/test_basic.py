import numpy as np
from db_trad.distances import hausdorff_distance
from db_trad.db_trad import db_trad_labels

def test_hausdorff_basic():
    A = np.array([[0.0,0.0],[1.0,0.0]])
    B = np.array([[0.0,0.0],[1.0,0.0]])
    assert hausdorff_distance(A,B) == 0.0

def test_db_trad_small():
    A = [np.array([[0,0],[1,0]]),
         np.array([[0,0.05],[1,0.05]]),
         np.array([[0,-0.05],[1,-0.05]]),
         np.array([[10,10],[11,10]])]
    y = db_trad_labels(A, eps=0.2, min_trs=1)
    assert y[-1] == 1
