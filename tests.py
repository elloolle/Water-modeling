import operators.differentiation.diff_operators as op
import numpy as np
Q_plus, Q_minus = op.create_Q_plus_minus(9, 2)
H = op.create_H_matrix(9, 2)
B_N = op.B_N(9)
SAT = op.create_SAT_matrix(9)
H_inv = op.create_H_inv_matrix(H)
D_plus_tilda = H_inv @ (Q_plus + B_N / 2 + SAT)
#
# matrices = {
#     "Q_plus (матрица Q+)": Q_plus,
#     # "Q_minus (матрица Q-)": Q_minus,
#     # "H (матрица нормы)": H,
#     "B_N (граничная матрица)": B_N,
#     "SAT (матрица SAT)": SAT,
#     # "H_inv (обратная матрица нормы)": H_inv,
#     "D_plus_tilda": D_plus_tilda,
#     "2central_diff": op.create_central_diff2_matrix(9,1)
# }
#
# for name, matrix in matrices.items():
#     print(name)
#     print(matrix.toarray())
#     print()
D_plus, D_minus = op.get_sbp_operators(10, 2)
# D = (D_p + D_m) / 2
# g = np.array([[1], [10], [1]])
# H = op.create_H_matrix(2, 2)
# x = D_plus @ f
# y = D_minus @ g
# def scalar(x,y):
#     return x.transpose() @ H @ y
# print(scalar(x,g) + scalar(f,y))
# print(f.shape)
# print(x.transpose() @ H @ f + f.transpose() @ H @ y)
n = 120
D_plus, D_minus = op.get_sbp_operators(n-1, 6)
a = np.linspace(1,n,n)
# a = np.ones(n)
print(D_plus@(a**4).transpose()-4*a**3)
# print(D_plus.toarray())