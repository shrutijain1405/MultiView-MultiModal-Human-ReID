import numpy as np


def transform_matrix(registration, names):
    for name in names:
        if name in registration:
            matrix = np.asarray(registration[name], dtype=np.float64)
            if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                    or np.linalg.matrix_rank(matrix) != 3):
                raise ValueError(f'Invalid homography in {name}.')
            return matrix
    raise ValueError(f'Registration lacks {names[0]}.')


def project(points, matrix):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    if not np.isfinite(homogeneous).all() or np.any(homogeneous[:, 2] == 0):
        raise ValueError('The homography cannot project all group points to finite map positions.')
    with np.errstate(over='raise', invalid='raise'):
        return homogeneous[:, :2] / homogeneous[:, 2, None]
