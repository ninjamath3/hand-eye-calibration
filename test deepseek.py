import numpy as np
import math
import matplotlib.pyplot as plt


def get_third_distance(L1,L2,theta):
    square_L3=L1**2+L2**2-2*L1*L2*np.cos(theta)
    L3=np.sqrt(square_L3)
    return L3
    
def get_second_angle(L1,L2,L3):
    cosinus=(-L3**2 + L2**2 +L1**2)/(2*L1*L2)
    cosinus = np.clip(cosinus, -1.0, 1.0)
    theta=np.arccos(cosinus)
    return theta

def calculate_bary(l1,l2,l3,theta1,theta2):
    #-------------------Etape 1------------------------
    # Triangle 1 formé par la seconde moitié de l1, la premiere moitié de l2 et l'angle theta 1 entre les deux 
    
    # si l'angle est superieur à 180, il faut prendre 360-angle
    if theta1>np.pi:
        c1=get_third_distance(l1/2,l2/2,2*np.pi-theta1)
    else:
        c1=get_third_distance(l1/2,l2/2,theta1)
        
    alpha1=get_second_angle(l2/2,c1,l1/2)
    
    
    #--------------------Etape 2------------------------
    # Triangle 2 formé par la seconde moitié de l2, la premiere moitié de l3 et l'angle theta 2 entre les deux 
    
    # si l'angle est superieur à 180, il faut prendre 360-angle
    if theta2>np.pi:
        c2=get_third_distance(l2/2,l3/2,2*np.pi-theta2)
    else:
        c2=get_third_distance(l2/2,l3/2,theta2)
        
    alpha2=get_second_angle(l2/2,c2,l3/2)
    
    #---------------Etape 3---------------------------
    # Calcul de l'angle interne du parallélogramme
    
    beta=np.pi-alpha1-alpha2
    
    #--------------Etape 4---------------------------
    # Calcul de la diagonale du parallelogramme 
    d=get_third_distance(c1,c2,beta)
    
    #-------------Etape 5--------------------------
    # Calcul de l'angle interne au milieu de l1
    gamma=get_second_angle(d,c1,c2)
    
    if theta1>np.pi:
        theta1=2*np.pi-theta1
        angle=gamma+(np.pi-theta1-alpha1)
    else:
        angle=gamma+(np.pi-theta1-alpha1)
    
    return d/2, angle
    
def get_distance(P1,P2):
    V=P2-P1
    return np.sqrt(V[0]**2+V[1]**2)

def get_angle(P1,P2,P3):
    V1=P2-P1
    V2=P3-P2
    
    D1=get_distance(P1,P2)
    D2=get_distance(P2,P3)
    
    cosinus=np.dot(V1,V2)/(D1*D2)
    
    return np.arccos(cosinus)

def convert_into_param(points):
    l1=get_distance(points[0],points[1])
    l2=get_distance(points[1],points[2])
    l3=get_distance(points[2],points[3])
    theta1=get_angle(points[0],points[1],points[2])
    theta2=get_angle(points[1],points[2],points[3])
    
    return l1,l2,l3,theta1,theta2

def plot_quadrilateral(robot, cam):
    """
    Affiche un quadrilatère et un segment orienté.

    Parameters:
    - points : numpy array de forme (4, 2), chaque ligne est (x, y)
    - angle_rad : angle du segment orienté (en radians)
    - length : longueur du segment orienté
    """

    l1,l2,l3,theta1,theta2=convert_into_param(robot)
    length_rob,angle_rad_rob=calculate_bary(l1,l2,l3,theta1,theta2)
    l1,l2,l3,theta1,theta2=convert_into_param(cam)
    length_cam,angle_rad_cam=calculate_bary(l1,l2,l3,theta1,theta2)
    
    print("robot:", angle_rad_rob * 180 / np.pi)
    print("camera:", angle_rad_cam * 180 / np.pi)

    
    # Calcul de l'extrémité du segment orienté
    end_x_rob= length_rob * np.cos(np.pi/2-angle_rad_rob)
    end_y_rob = length_rob * np.sin(np.pi/2-angle_rad_rob)
    oriented_end_rob = np.array([end_x_rob, end_y_rob])
    
    # Calcul de l'extrémité du segment orienté
    end_x_cam = length_cam * np.cos(np.pi/2-angle_rad_cam)
    end_y_cam = length_cam * np.sin(np.pi/2-angle_rad_cam)
    oriented_end_cam = np.array([end_x_cam, end_y_cam])

    # Tracé
    plt.figure()
    plt.plot([0, oriented_end_rob[0]], [0, oriented_end_rob[1]], 'g--', linewidth=2)  # segment orienté

    plt.plot([0, oriented_end_cam[0]], [0, oriented_end_cam[1]], 'g--', linewidth=2)  # segment orienté

    plt.axis('equal')
    plt.grid(True)
    plt.title("Quadrilatère avec segment orienté")
    plt.show()
    

# Quadrilatère de référence
robot = np.array([
    [3, 0],
    [0, 0],
    [0, 3],
    [3, 3]
])

# Quadrilatère déformé
theta = np.radians(95)
R = np.array([
    [np.cos(theta), -np.sin(theta)],
    [np.sin(theta),  np.cos(theta)]
])
deform = np.array([
    [0, 2],
    [0, 0],
    [0, 0],
    [0, 0]
])

T = np.array([10, -4])
camera = (robot + deform) @ R.T + T


def get_bary(l1,l2,l3,theta1,theta2):
    
    c1=np.sqrt( (l1/2)**2 + (l2/2)**2 - 2*(l1/2)*(l2/2)*np.cos(theta1))
    
    c2=np.sqrt( (l2/2)**2 + (l3/2)**2 - 2*(l2/2)*(l3/2)*np.cos(theta2))
    
    alpha1=np.arccos( (-(l1/2)**2 + (l2/2)**2 + c1**2)/(2*(l2/2)*c1) )
    alpha2=np.arccos( (-(l3/2)**2 + (l2/2)**2 + c2**2)/(2*(l2/2)*c2) )
    
    gamma=np.pi-alpha1-alpha2

    d=np.sqrt( (c1**2) + (c2**2) -2*c1*c2*np.cos(gamma) )
    
    sigma=np.arccos( (-(c2**2) + c1**2 + d**2)/(2*c1*d) )
    
    x_bary=(l1/2) + np.cos(np.pi/2-sigma)*d/2
    y_bary=np.sin(np.pi/2-sigma)*d/2
    
    return x_bary, y_bary


l1,l2,l3,theta1,theta2=convert_into_param(robot)
x_robot,y_robot=get_bary(l1,l2,l3,theta1,theta2)
l1,l2,l3,theta1,theta2=convert_into_param(camera)
x_cam, y_cam=get_bary(l1,l2,l3,theta1,theta2)

delta=(x_cam-x_robot,y_cam-y_robot)

plot_quadrilateral(robot, camera)

print (delta)
