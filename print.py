import operators.differentiation.diff_operators as op
import numpy as np
Q_plus, Q_minus = op.create_Q_plus_minus(9, 2)
H = op.create_H_matrix(9, 2)
B_N = op.B_N(9)
SAT = op.create_SAT_matrix(9)
H_inv = op.create_H_inv_matrix(H)
D_plus_tilda = H_inv @ (Q_plus + B_N / 2 + SAT)

matrices = {
    "Q_plus (матрица Q+)": Q_plus,
    "Q_minus (матрица Q-)": Q_minus,
    "H (матрица нормы)": H,
    "B_N (граничная матрица)": B_N,
    "SAT (матрица SAT)": SAT,
    "H_inv (обратная матрица нормы)": H_inv,
    "D_plus_tilda": D_plus_tilda,
    # "2central_diff": op.create_central_diff2_matrix(9,1)
}

for name, matrix in matrices.items():
    print(name)
    print(matrix.toarray())
    print()