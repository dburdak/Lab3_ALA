import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.sparse.linalg import svds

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
'''
U, M, V, is_e = task1(A)
print(is_e)


U_n, M_n, V_n = np.linalg.svd(A)

'''
def task2():

    file_path = 'ratings.csv'
    df = pd.read_csv(file_path)
    ratings_matrix = df.pivot(index='userId', columns='movieId', values='rating')

    #research of data
    user_ratings_count = ratings_matrix.count(axis=1)
    count_stats_u = user_ratings_count.describe()
    print(user_ratings_count)
    print(count_stats_u)

    movies_ratings_count = ratings_matrix.count(axis=1)
    count_stats_m = movies_ratings_count.describe()
    print(movies_ratings_count)
    print(count_stats_m)
    #removing some data
    ratings_matrix = ratings_matrix.dropna(thresh=50, axis=0)
    ratings_matrix = ratings_matrix.dropna(thresh=3, axis=1)
    has_nan = ratings_matrix.isnull().sum().sum()

    #rates_ratings_count = ratings_matrix.count(axis=2)
    means = ratings_matrix.mean(axis=0)
    ratings_matrix_filled = ratings_matrix.fillna(means)

    print(ratings_matrix_filled)
    R = ratings_matrix_filled.values
    print(R)
    #normalizing
    user_ratings_mean = np.mean(R, axis=1)
    R_demeaned = R - user_ratings_mean.reshape(-1, 1)
    print(R_demeaned)
    U, sigma, Vt = svds(R_demeaned, k=3)

    U_subset = U[:30]
    X = U_subset[:, 0]
    Y = U_subset[:, 1]
    Z = U_subset[:, 2]

    fig = plt.figure(figsize=(10, 8))
    # Додаємо 3D-проекцію
    ax = fig.add_subplot(111, projection='3d')

    # Будуємо точки
    ax.scatter(X, Y, Z, c='blue', marker='o', s=50)
    plt.show()
    V_subset = Vt.T[:30]
    X = V_subset[:, 0]
    Y = V_subset[:, 1]
    Z = V_subset[:, 2]

    fig = plt.figure(figsize=(10, 8))
    # Додаємо 3D-проекцію
    ax = fig.add_subplot(111, projection='3d')

    # Будуємо точки
    ax.scatter(X, Y, Z, c='blue', marker='o', s=50)
    plt.show()




task2()

