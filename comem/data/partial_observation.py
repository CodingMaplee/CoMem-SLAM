"""Controlled local-visibility masks, independent of poses and registration outcomes."""

import numpy as np


def azimuth_sector_mask(xyz,width_degrees,heading_degrees):
    xyz=np.asarray(xyz)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all():
        raise ValueError('Finite XYZ points are required')
    if not 0<width_degrees<=360 or not np.isfinite(heading_degrees):
        raise ValueError('Invalid sector angle')
    angle=np.arctan2(xyz[:,1],xyz[:,0])-np.radians(heading_degrees)
    wrapped=np.arctan2(np.sin(angle),np.cos(angle))
    return np.abs(wrapped)<=np.radians(width_degrees/2)
