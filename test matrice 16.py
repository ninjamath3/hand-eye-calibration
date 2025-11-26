import numpy as np
from scipy.optimize import least_squares
import sympy as sp
import random

pts_robot=np.array([
    [160,301],
    [1550,130],
    [1550,1300],
    [160,1300]
    ])

pts_camera=np.array([
    [687.2,1790.8],
    [2465.9,1783.4],
    [2459.5,284.7],
    [677.3,291.0]
    ])

erreur=np.array([
    [47,-0.2],
    [14,80],
    [-21.5,-0.3],
    [3.7,13]
    ])

pts_camera_erreur=pts_camera+erreur

def system2(x):
    eqs=[]
    pts_vision_sp=sp.Matrix([
        [x[0]+x[1],x[8]+x[9]],
        [x[2]+x[3],x[10]+x[11]],
        [x[4]+x[5],x[12]+x[13]],
        [x[6]+x[7],x[14]+x[15]],
    ])
    pts_robot_sp=sp.Matrix([
        [pts_robot[0][0],pts_robot[0][1]],
        [pts_robot[1][0],pts_robot[1][1]],
        [pts_robot[2][0],pts_robot[2][1]],
        [pts_robot[3][0],pts_robot[3][1]]
    ])
    
     # Estimation de la transformation affine (u,v) → (x,y)
    A = []
    B = []
    for i in range(4):
        A.append([pts_vision_sp[i,0], pts_vision_sp[i,1], 0, 0, 1, 0])
        A.append([0, 0,pts_vision_sp[i,0], pts_vision_sp[i,1], 0,1])
        B.append(pts_robot_sp[i,0])
        B.append(pts_robot_sp[i,1])
    A = sp.Matrix(A)
    B = sp.Matrix(B)
    
    params = (A.T * A).inv() * A.T * B
    H=sp.Matrix([
        [params[0],params[1],params[4]],
        [params[2],params[3],params[5]],
        [0,0,1],
    ])
    
    H_inv=H.inv()
    
    params_inv=sp.Matrix([
        [H_inv[0,0]],
        [H_inv[0,1]],
        [H_inv[0,2]],
        [H_inv[1,0]],
        [H_inv[1,1]],
        [H_inv[1,2]]
    ])
    
    # Appliquer la transformation estimée aux (u,v)
    for i in range(4):
        u_i, v_i = pts_vision_sp[i,0], pts_vision_sp[i,1]
        x_pred = params[0]*u_i + params[1]*v_i + params[4]
        y_pred = params[2]*u_i + params[3]*v_i + params[5]

        eqs.append(x_pred - pts_robot_sp[i,0])  
        eqs.append(y_pred - pts_robot_sp[i,1])
        
        x_i,y_i=pts_robot_sp[i,0],pts_robot_sp[i,1]
        u_pred=params_inv[0]*x_i+params_inv[1]*y_i+params_inv[2]
        v_pred=params_inv[3]*x_i+params_inv[4]*y_i+params_inv[5]

        eqs.append(u_pred - pts_vision_sp[i,0])  
        eqs.append(v_pred - pts_vision_sp[i,1])
    
    return eqs

def get_vecteur_init(pts_vision,pts_robot):
    A = []
    B = []
    for i in range(4):
        A.append([pts_vision[i,0], pts_vision[i,1], 0, 0, 1, 0])
        A.append([0, 0,pts_vision[i,0], pts_vision[i,1], 0,1])
        B.append(pts_robot[i,0])
        B.append(pts_robot[i,1])
    A = np.array(A)
    B = np.array(B)
    
    h=np.linalg.inv((A.T @ A)) @ A.T @ B

    H=np.array([
        [h[0],h[1],h[4]],
        [h[2],h[3],h[5]],
        [0,0,1]
    ])
    
    H_inv=np.linalg.inv(H)
    
    L_u_est=[]
    L_v_est=[]
    V=[]
    for i in range(4):
        xi,yi=pts_robot[i,0], pts_robot[i,1]
        u_est=H_inv[0,0]*xi+H_inv[0,1]*yi+H_inv[0,2]
        v_est=H_inv[1,0]*xi+H_inv[1,1]*yi+H_inv[1,2]
        
        L_u_est.append(u_est)
        L_v_est.append(v_est)

    V.append(L_u_est[0])
    V.append(L_u_est[0]-pts_vision[0,0])
    V.append(L_u_est[1])
    V.append(L_u_est[1]-pts_vision[1,0])
    V.append(L_u_est[2])
    V.append(L_u_est[2]-pts_vision[2,0])
    V.append(L_u_est[3])
    V.append(L_u_est[3]-pts_vision[3,0])
    
    V.append(L_v_est[0])
    V.append(L_v_est[0]-pts_vision[0,1])
    V.append(L_v_est[1])
    V.append(L_v_est[1]-pts_vision[1,1])
    V.append(L_v_est[2])
    V.append(L_v_est[2]-pts_vision[2,1])
    V.append(L_v_est[3])
    V.append(L_v_est[3]-pts_vision[3,1])
    
    return V

# Point de départ
x0 = np.ones(16)

# On prend les estimés et les erreurs visions entre ces estimes et les points visions faux 
x0=np.array(get_vecteur_init(pts_camera_erreur,pts_robot))

# On estime l'intervalle dans lequel se trouve les solutions 
margin = 100
lower = []
upper = []

for i in range(4):
    u = pts_camera_erreur[i, 0]
    lower.append(u - margin)  # u_i min
    lower.append(-margin)     # deltax_i min
    upper.append(u + margin)  # u_i max
    upper.append(+margin)     # deltax_i max

for i in range(4):
    v = pts_camera_erreur[i, 1]
    lower.append(v - margin)  # v_i min
    lower.append(-margin)     # deltay_i min
    upper.append(v + margin)  # v_i max
    upper.append(+margin)     # deltay_i max

x = sp.symbols('x0:16')  # x0 à x15

# Résolution
f_numeric = sp.lambdify(x, system2(x), modules="numpy")
print(x0)
def wrapped_system2(x_val):
    return np.array(f_numeric(*x_val), dtype=np.float64)

solution = least_squares(wrapped_system2, x0, method='trf',bounds=(lower, upper))


# Affichage
print("Solution :")
for i, val in enumerate(solution.x):
    print(f"x{i} = {val}")

