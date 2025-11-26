import numpy as np
import matplotlib.pyplot as plt

def calculate_H(rob,cam,i1,i2):
    bary_rob=np.mean(rob, axis=0)
    bary_cam=np.mean(cam, axis=0)
    A=np.array([
        [cam[i1][0], cam[i1][1], 1 , 0 , 0, 0],
        [0 , 0, 0,cam[i1][0], cam[i1][1], 1 ],
        [cam[i2][0], cam[i2][1], 1 , 0 , 0, 0],
        [0 , 0, 0,cam[i2][0], cam[i2][1], 1 ],
        [bary_cam[0], bary_cam[1], 1 , 0 , 0, 0],
        [0 , 0, 0,bary_cam[0], bary_cam[1], 1 ],
    ])
    
    B=np.array([
        [rob[i1][0]],
        [rob[i1][1]],
        [rob[i2][0]],
        [rob[i2][1]],
        [bary_rob[0]],
        [bary_rob[1]],
    ])
    
    h = (np.linalg.inv(A) @ B).flatten()
    return h

def get_deform(cam, h1, h2, i):
    # On applique h1 et h2 au point caméra
    x_cam, y_cam = cam[i]
    xh1 = h1[0]*x_cam + h1[1]*y_cam + h1[2]
    yh1 = h1[3]*x_cam + h1[4]*y_cam + h1[5]

    xh2 = h2[0]*x_cam + h2[1]*y_cam + h2[2]
    yh2 = h2[3]*x_cam + h2[4]*y_cam + h2[5]

    # La différence des deux reprojections donne une estimation du gradient de déformation
    delta_x = xh2 - xh1
    delta_y = yh2 - yh1

    return np.array([delta_x, delta_y])


# Quadrilatère de référence
rob = np.array([
    [189, 107],
    [666, 315.6],
    [-198, 403.3],
    [201.1, 222]
])

# Quadrilatère déformé
theta = np.radians(85)
R = np.array([
    [np.cos(theta), -np.sin(theta)],
    [np.sin(theta),  np.cos(theta)]
])
deform = np.array([
    [100.5, 32.5],
    [28, 144],
    [103, -9],
    [475, 847]
])

T = np.array([48, -85])
cam = (rob + deform) @ R.T + T

hAB=calculate_H(rob,cam,0,1)
hBC=calculate_H(rob,cam,1,2)
hCD=calculate_H(rob,cam,2,3)
hDA=calculate_H(rob,cam,3,0)

epsA=get_deform(rob,hAB,hDA,0)
epsB=get_deform(rob,hBC,hAB,1)
epsC=get_deform(rob,hCD,hBC,2)
epsD=get_deform(rob,hDA,hCD,3)

print(f" Voici les déformations :\n  epsA : {epsA}\nepsB : {epsB}\nepsC : {epsC}\nepsD : {epsD}\n")


delta = [np.zeros(2)]
delta.append(delta[-1] + epsB)
delta.append(delta[-1] + epsC)
delta.append(delta[-1] + epsD)
delta.append(delta[-1] + epsA)  # retour au début, boucle fermée
delta=np.array(delta)
print(delta)

# Plot forme reconstruite
plt.figure()
plt.plot(*delta.T, 'o-', label="Déformation reconstruite")
plt.axis('equal')
plt.grid(True)
plt.title("Déformation relative reconstituée")
plt.legend()
plt.show()