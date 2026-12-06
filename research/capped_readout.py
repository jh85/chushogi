"""Export signed NNUEs with the 642 material prior and a higher-precision bounded readout."""
import struct

import numpy as np
from train import FEATURES

ROW_SCALE = 256
OUTPUT_SCALE = 2048
# The original 364/128-pawn correction is exactly representable at both scales.
RESIDUAL_BUDGET = 364 * (OUTPUT_SCALE // 128)


def residual_weights(head):
    """Round the learned readout to the nearest feasible int16 head inside the L1 budget."""
    head = np.asarray(head, dtype=np.float64)
    if head.ndim != 1 or not head.size or not np.isfinite(head).all():
        raise ValueError('expected a finite residual vector')
    units = np.abs(head) * OUTPUT_SCALE
    # The existing float32 projection permits a few ulps at the boundary.
    if units.sum() > RESIDUAL_BUDGET + .001 * (OUTPUT_SCALE // 128):
        raise ValueError('float readout exceeds the material correction cap')
    rounded = np.rint(units).astype(np.int64)
    excess = int(rounded.sum()) - RESIDUAL_BUDGET
    if excess > 0:
        # Each decrement costs least on a coefficient rounded furthest upwards.
        order = np.argsort(-(rounded - units), kind='stable')
        rounded[order[:excess]] -= 1
    if rounded.min() < 0 or rounded.sum() > RESIDUAL_BUDGET:
        raise ValueError('quantized head violates the cap')
    return (np.sign(head) * rounded).astype('<i2')


def export(path, table, material_q128, residual):
    """Keep the integer feature rows and material value, requantize the float residual."""
    table = np.asarray(table)
    if table.ndim != 2 or table.dtype.kind != 'i' or table.dtype.itemsize != 2:
        raise ValueError('expected signed int16 feature rows')
    rows, width = table.shape
    if rows != FEATURES or width not in (16,64,256,1024,2048) or np.shape(residual) != (width-1,):
        raise ValueError('unsupported signed playing layout')
    material = int(material_q128) * (OUTPUT_SCALE // 128)
    if not -32768 <= material <= 32767:
        raise ValueError('material readout cannot be represented at the new scale')
    head = np.empty(width, dtype='<i2')
    head[0] = material
    head[1:] = residual_weights(residual)
    header = b'CHUNN005' + struct.pack('<5H', 1, width, rows, ROW_SCALE, OUTPUT_SCALE)
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(header + table.astype('<i2', copy=False).tobytes() + head.tobytes())
    tmp.replace(path)
    return head
