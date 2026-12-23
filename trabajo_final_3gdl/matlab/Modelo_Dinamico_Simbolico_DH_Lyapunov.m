clc
clear

syms theta1(t) theta2(t) theta3(t)
syms d1 l1 l2
syms m1 m2 m3 g
syms I1 I2 I3

%%% Vector_gravedad %%%%%%
gr = [ 0
       0
      -g];

%%% Matrices Denavit-Hartenberg (Tabla DH de nuestro brazo 3GDL) %%%
M01 = DHL(theta1(t),d1,0,90);
M12 = DHL(theta2(t),0,l1,0);
M23 = DHL(theta3(t),0,l2,0);

M02 = simplify(M01*M12)
M03 = simplify(M01*M12*M23)

%%% Eslabón_1 %%%
rcm1 = M01(1:3,4);
vcm1 = diff(rcm1,t);

w1 = [0
      0
      diff(theta1(t),t)];

cI1 = [0 0 0
       0 0 0
       0 0 I1];

Ec1 = simplify(0.5*m1*(vcm1.')*vcm1 + 0.5*(w1.')*cI1*w1);
Ep1 = simplify(-m1*(gr.')*rcm1);

%%% Eslabón_2 %%%
rcm2 = M02(1:3,4);
vcm2 = diff(rcm2,t);

w2 = [0
      0
      diff(theta2(t),t)];

cI2 = [0 0 0
       0 0 0
       0 0 I2];

Ec2 = simplify(0.5*m2*(vcm2.')*vcm2 + 0.5*(w2.')*cI2*w2);
Ep2 = simplify(-m2*(gr.')*rcm2);

%%% Eslabón_3 %%%
rcm3 = M03(1:3,4);
vcm3 = diff(rcm3,t);

w3 = [0
      0
      diff(theta2(t),t) + diff(theta3(t),t)];

cI3 = [0 0 0
       0 0 0
       0 0 I3];

Ec3 = simplify(0.5*m3*(vcm3.')*vcm3 + 0.5*(w3.')*cI3*w3);
Ep3 = simplify(-m3*(gr.')*rcm3);

%%% Lagrangiano y Ecuaciones de Euler-Lagrange %%%
Ec = simplify(Ec1 + Ec2 + Ec3);
Ep = simplify(Ep1 + Ep2 + Ep3);

L = simplify(Ec - Ep);

theta = [theta1(t) theta2(t) theta3(t)];
theta_p = diff(theta,t)
theta_pp = diff(theta_p,t);

N = length(theta);

for i = 1 : N
    tao(i,1) = simplify(diff(diff(L,theta_p(1,i)),t) - diff(L,theta(1,i)));
end

tao

%%% Vector_Gravedad %%%
for i = 1 : 3
    g_vec(i,1) = diff(Ep,theta(1,i));
end
g_vec = simplify(g_vec)

%%% Cálculo de Kgg = dg(q)/dq (3 GDL) %%%%%%%%%%%%%%%%%%%%%%%%%%%
theta_col = [theta1(t)
             theta2(t)
             theta3(t)];
n = 3;
m = length(theta_col);
for i = 1 : m
    for j = 1 : m
        Kgg(i,j) = simplify(diff(g_vec(i,1),theta_col(j,1)));
    end
end
Kgg

%%% Se escoge theta2(t) = pi/2 y theta3(t) = 0 para que Kg sea máximo
Kg_g = subs(Kgg,[theta1(t) theta2(t) theta3(t)],[0 pi/2 0])

%%% Parámetros de nuestro brazo robótico 3GDL
d1 = 0.079;
l1 = 0.113;
l2 = 0.140;
m1 = 0.147;
m2 = 0.116;
m3 = 0.080;
I1 = 2.0e-4;
I2 = 0.0;
I3 = 0.0;
g  = 9.81;

%%% Valor de Kg multiplicado por n = 3 grados de libertad
Kg = 3*((m3*l1 + m3*l2) + l1*m2)*g

%%%% Matriz_de_Inercia_Numérico %%%%%%
t = 0 : 0.2 : 2*pi;
tt = length(t);
idx = 0;

for ii = 1 : tt
    for jj = 1 : tt
        c2  = cos(t(ii));
        c3  = cos(t(jj));
        c23 = cos(t(ii) + t(jj));
        r3  = l1*c2 + l2*c23;

        M11 = I1 + (m2*l1^2 + I2)*c2^2 + m3*r3^2 + I3*c23^2;
        M22 = m2*l1^2 + I2 + m3*(l1^2 + l2^2 + 2*l1*l2*c3) + I3;
        M23 = m3*(l2^2 + l1*l2*c3) + I3;
        M33 = m3*l2^2 + I3;

        M = [M11  0    0
             0    M22  M23
             0    M23  M33];
        MM = eig(M);
        idx = idx + 1;
        Mi_a(idx,1) = min(MM);
        Ma_a(idx,1) = max(MM);
    end
end
Mi = min(Mi_a)
Ma = max(Ma_a)

%%% Selección de Kp > Kg y cota mínima de Kv
Kp = 5
Ki = 2
Kv_min = (Ma^2)*(Ki)/((Kp - Kg)*Mi)

%%% Función Denavit-Hartenberg del profesor (DHL) %%%
function M=DHL(theta,d,a,alpha)

Mrot_z = [cos(theta) -sin(theta) 0 0
          sin(theta)  cos(theta) 0 0
          0           0          1 0
          0           0          0 1];

transl = [1 0 0 a
          0 1 0 0
          0 0 1 d
          0 0 0 1];
Mrot_x = [rotx(alpha) [0;0;0]
          0 0 0        1];

M=Mrot_z*transl*Mrot_x;
end
