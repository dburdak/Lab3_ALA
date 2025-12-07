import numpy as np
import matplotlib.pyplot as plt

def task1(matrixA):
    '''searching vectors for matrix U'''
    C = matrixA @ matrixA.T
    ueigValues, ueigVectors = np.linalg.eigh(C)
    ueigVectors = np.real(ueigVectors)
    ueigValues = np.real(ueigValues)
    idx = ueigValues.argsort()[::-1]
    ueigVectors = ueigVectors[:, idx]
    ueigValues = ueigValues[idx]

    '''how to fing the singular values'''
    '''how to construct matrix from vectors'''
    C = matrixA.T @ matrixA
    veigValues, veigVectors = np.linalg.eigh(C)
    veigVectors = np.real(veigVectors)
    veigValues = np.real(veigValues)
    idx = veigValues.argsort()[::-1]
    veigVectors = veigVectors[:, idx]
    veigValues = veigValues[idx]
    V = np.column_stack(veigVectors)

    m, n = matrixA.shape
    for_sign = veigValues

    signs = []
    for i in range(len(for_sign)):
        if for_sign[i] >= 1e-9:# перевірка на позитивну напіввизначеність
            signs.append(np.sqrt(for_sign[i]))
    print(signs)
    for i in range(len(signs)):
        ueigVectors[i] = (1/signs[i]) * (matrixA @ veigVectors[i])

    U = np.column_stack(ueigVectors)
    D = np.diag(np.array(signs))

    zeroM = np.zeros((m,n))
    s = len(signs)
    zeroM[:s, :s] = D
    is_equal = False
    recon = U @ zeroM @ V.T


    if np.allclose(recon, matrixA):
        is_equal = True
    return U, zeroM, V.T, is_equal


A = np.array([
    [6, 2,4],
    [0, 1, 3],
    [1, 0, 1]
])

U, M, V, is_e = task1(A)
print(is_e)


U_n, M_n, V_n = np.linalg.svd(A)





