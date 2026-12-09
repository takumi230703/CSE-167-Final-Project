import numpy as np


def bolt_points():
    
    P0 = [0.0, 2.0, -6.0]     
    P1 = [-0.15, 1.2, -6.0]   
    P2 = [0.1, 1.0, -6.0]
    P3 = [-0.1, 0.1, -6.0]   
    P4 = [0.12, -0.1, -6.0]
    P5 = [-0.05, -1.05, -6.0]


    B1 = [-0.4, 0.7, -6.0]
    B2 = [-0.35, 0.4, -6.0]
    B3 = [0.35, -0.5, -6.0]


    points = np.array([
        P0, P1,
        P1, P2,
        P2, P3,
        P3, P4,
        P4, P5,
        P1, B1,
        B1, B2,
        P3, B3,
    ], dtype=np.float32)

    offset = np.array([2.0, 0.0, 0.0], dtype=np.float32)  # move the bolt right
    return points + offset

def progress(t):
    local = t % 4
    if local < 0.15: return local / 0.15
    if local < 0.35: return 1.0
    return 0.0

