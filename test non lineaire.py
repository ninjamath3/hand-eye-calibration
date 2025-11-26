import sympy as sp
from sympy import symbols, Eq, nsolve
import numpy as np
from sympy import lambdify

# Convertir les équations symboliques en fonctions numériques
from scipy.optimize import fsolve


pts_robot=sp.Matrix([
    [160,301],
    [1550,130],
    [1550,1300],
    [160,1300]
    ])

pts_camera=sp.Matrix([
    [687.2,1790.8],
    [2465.9,1783.4],
    [2459.5,284.7],
    [677.3,291.0]
    ])

erreur=sp.Matrix([
    [47,-0.2],
    [14,80],
    [-21.5,-0.3],
    [3.7,13]
    ])

pts_camera_erreur=pts_camera+erreur

def get_vect(matrix):
    result={}
    P1P2=sp.Matrix([
        [matrix[1,0]-matrix[0,0]],
        [matrix[1,1]-matrix[0,1]]
    ])
    
    P1P4=sp.Matrix([
        [matrix[3,0]-matrix[0,0]],
        [matrix[3,1]-matrix[0,1]]
    ])
    
    P2P1=sp.Matrix([
        [matrix[0,0]-matrix[1,0]],
        [matrix[0,1]-matrix[1,1]]
    ])
    
    P2P3=sp.Matrix([
        [matrix[2,0]-matrix[1,0]],
        [matrix[2,1]-matrix[1,1]]
    ])
    
    P3P2=sp.Matrix([
        [matrix[1,0]-matrix[2,0]],
        [matrix[1,1]-matrix[2,1]]
    ])
    
    P3P4=sp.Matrix([
        [matrix[3,0]-matrix[2,0]],
        [matrix[3,1]-matrix[2,1]]
    ])
    
    P4P3=sp.Matrix([
        [matrix[2,0]-matrix[3,0]],
        [matrix[2,1]-matrix[3,1]]
    ])
    
    P4P1=sp.Matrix([
        [matrix[0,0]-matrix[3,0]],
        [matrix[0,1]-matrix[3,1]]
    ])
    
    result["P1P2"]=P1P2
    result["P2P3"]=P2P3
    result["P3P4"]=P3P4
    result["P4P1"]=P4P1
    
    result["P2P1"]=P2P1
    result["P3P2"]=P3P2
    result["P4P3"]=P4P3
    result["P1P4"]=P1P4
    
    return result
    
def norme(v):
    return sp.sqrt(v[0]**2+v[1]**2)

def systeme(x):
    eqs=[0]*16
    
    # ecriture des 8 équations triviales
    eqs[0]=pts_camera_erreur[0,0]-x[0]-x[1]
    eqs[1]=pts_camera_erreur[1,0]-x[2]-x[3]
    eqs[2]=pts_camera_erreur[2,0]-x[4]-x[5]
    eqs[3]=pts_camera_erreur[3,0]-x[6]-x[7]
    eqs[4]=pts_camera_erreur[0,1]-x[8]-x[9]
    eqs[5]=pts_camera_erreur[1,1]-x[10]-x[11]
    eqs[6]=pts_camera_erreur[2,1]-x[12]-x[13]
    eqs[7]=pts_camera_erreur[3,1]-x[14]-x[15]
    
    # on obtient les vecteurs
    dic_rob=get_vect(pts_robot)
    
    # on ecrit les vecteurs en litteral
    v12=sp.Matrix([
        [x[2]-x[0]],
        [x[10]-x[8]]
    ])
    
    v21=sp.Matrix([
        [x[0]-x[2]],
        [x[8]-x[10]]
    ])
    
    v34=sp.Matrix([
        [x[6]-x[4]],
        [x[14]-x[12]]
    ])
    
    v43=sp.Matrix([
        [x[4]-x[6]],
        [x[12]-x[14]]
    ])
    
    v14=sp.Matrix([
        [x[6]-x[0]],
        [x[14]-x[0]]
    ])
    
    v41=sp.Matrix([
        [x[0]-x[6]],
        [x[0]-x[14]]
    ])
    
    v23=sp.Matrix([
        [x[4]-x[2]],
        [x[12]-x[10]]
    ])
    
    v32=sp.Matrix([
        [x[2]-x[4]],
        [x[10]-x[12]]
    ])
    
    # on ecrit les 4 egalités angulaires (conservation des angles)
    eqs[8]=(v14.dot(v12)/(norme(v14)*norme(v12))) - (dic_rob["P1P4"].dot(dic_rob["P1P2"])/(norme(dic_rob["P1P4"])*norme(dic_rob["P1P2"])))
    eqs[9]=(v21.dot(v23)/(norme(v21)*norme(v23))) - (dic_rob["P2P1"].dot(dic_rob["P2P3"])/(norme(dic_rob["P2P1"])*norme(dic_rob["P2P3"])))
    eqs[10]=(v32.dot(v34)/(norme(v32)*norme(v34))) - (dic_rob["P3P2"].dot(dic_rob["P3P4"])/(norme(dic_rob["P3P2"])*norme(dic_rob["P3P4"])))
    eqs[11]=(v43.dot(v41)/(norme(v43)*norme(v41))) - (dic_rob["P4P3"].dot(dic_rob["P4P1"])/(norme(dic_rob["P4P3"])*norme(dic_rob["P4P1"])))
    
    dic_cam=get_vect(pts_camera_erreur)
    # on obtient les vecteurs en litteral 
    
    v12_e=sp.Matrix([
        [x[3]-x[1]],
        [x[11]-x[9]]
    ])
    
    v21_e=sp.Matrix([
        [x[1]-x[3]],
        [x[9]-x[11]]
    ])
    
    v34_e=sp.Matrix([
        [x[7]-x[5]],
        [x[15]-x[13]]
    ])
    
    v43_e=sp.Matrix([
        [x[4]-x[7]],
        [x[12]-x[15]]
    ])
    
    v14_e=sp.Matrix([
        [x[7]-x[1]],
        [x[15]-x[9]]
    ])
    
    v41_e=sp.Matrix([
        [x[1]-x[7]],
        [x[9]-x[15]]
    ])
    
    v23_e=sp.Matrix([
        [x[5]-x[3]],
        [x[13]-x[11]]
    ])
    
    v32_e=sp.Matrix([
        [x[3]-x[5]],
        [x[11]-x[13]]
    ])
    
    # on ecrit les 4 dernieres equations (angles faux)
    eqs[12]=(v14_e.dot(v12_e)/(norme(v14_e)*norme(v12_e))) - (dic_cam["P1P4"].dot(dic_cam["P1P2"])/(norme(dic_cam["P1P4"])*norme(dic_cam["P1P2"]))) + (dic_rob["P1P4"].dot(dic_rob["P1P2"])/(norme(dic_rob["P1P4"])*norme(dic_rob["P1P2"])))
    eqs[13]=(v21_e.dot(v23)/(norme(v21_e)*norme(v23_e))) - (dic_cam["P2P1"].dot(dic_cam["P2P3"])/(norme(dic_cam["P2P1"])*norme(dic_cam["P2P3"]))) + (dic_rob["P2P1"].dot(dic_rob["P2P3"])/(norme(dic_rob["P2P1"])*norme(dic_rob["P2P3"])))
    eqs[14]=(v32_e.dot(v34)/(norme(v32_e)*norme(v34_e))) - (dic_cam["P3P2"].dot(dic_cam["P3P4"])/(norme(dic_cam["P3P2"])*norme(dic_cam["P3P4"]))) + (dic_rob["P3P2"].dot(dic_rob["P3P4"])/(norme(dic_rob["P3P2"])*norme(dic_rob["P3P4"])))
    eqs[15]=(v43_e.dot(v41)/(norme(v43_e)*norme(v41_e))) - (dic_cam["P4P3"].dot(dic_cam["P4P1"])/(norme(dic_cam["P4P3"])*norme(dic_cam["P4P1"]))) +(dic_rob["P4P3"].dot(dic_rob["P4P1"])/(norme(dic_rob["P4P3"])*norme(dic_rob["P4P1"])))
    
    return eqs

def get_vecteur_init(pts_vision,pts_robot):
    A = []
    B = []
    for i in range(4):
        A.append([pts_vision[i,0], pts_vision[i,1], 0, 0, 1, 0])
        A.append([0, 0,pts_vision[i,0], pts_vision[i,1], 0,1])
        B.append(pts_robot[i,0])
        B.append(pts_robot[i,1])
    A = sp.Matrix(A)
    B = sp.Matrix(B)
    
    h=(A.T * A).inv() *A.T * B

    H=sp.Matrix([
        [h[0],h[1],h[4]],
        [h[2],h[3],h[5]],
        [0,0,1]
    ])
    
    H_inv=H.inv()
    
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

x = symbols('x0:16')

x_init=get_vecteur_init(pts_camera_erreur,pts_robot)

sol = nsolve(systeme(x),x , x_init)

print({str(var): float(val) for var, val in zip(x, sol)})