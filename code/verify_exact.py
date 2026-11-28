#!/usr/bin/env python3
"""Exact algebraic checks; not a proof of topology or novelty."""
from pathlib import Path
import sympy as S
R=S.Rational

# Arbitrary-dimension parabolic simplex; inherited metric in nonorthonormal coordinates.
for n in range(2,10):
    m=n-1
    B=S.zeros(m,m-1)
    for j in range(m-1):
        B[j,j]=1; B[m-1,j]=-1
    metric=S.diag(1,B.T*B,1) if m>1 else S.eye(2)
    Mi=metric.inv()
    bs=[2*m*S.eye(m)[:,i]-2*S.ones(m,1) for i in range(m)]
    A=S.Matrix.vstack(*[S.Matrix([[2]+list(B.T*b)+[R(2,3)]]) for b in bs])
    p=S.zeros(n,1); p[0]=3;p[-1]=1
    mu=S.ones(m,1)*R(3,22*m)
    assert A.rank()==m and Mi*A.T*mu==p/11
    P=Mi*A.T*(A*Mi*A.T).inv()*A
    Dv=-S.eye(n)/11+2*p*p.T*metric/121
    H=S.diag(2,*([0]*(n-1)))
    J=(S.eye(n)-P)*(Dv+Mi*H*sum(mu))-P
    assert J.charpoly().as_expr().factor()==((J.charpoly().gen+1)**m*(J.charpoly().gen+R(7,110))).factor()
    for j in range(1,m):
        bsj=bs[:j];mean=sum(bsj,S.zeros(m,1))/j
        assert mean[m-1]==-2 and mean.dot(mean)>=4
    print(f'Parabolic simplex n={n}: independent active normals, stationarity, tangent eigenvalue -7/110, {m} normal eigenvalues -1.')

# Saturation witness, compact parabolic example.
x,y,z=S.symbols('x y z',real=True);p=S.Matrix([x,y,z]);F=(x-2)**2+R(2,3)*z-R(5,3)
h=S.Matrix([F+2*y,F-2*y]); A=h.jacobian(p); point={x:R(31,10),y:-R(1,10),z:1}
As=A.subs(point); hs=h.subs(point);v=(-p/(1+x*x+100*y*y+z*z)).subs(point)
assert hs==S.Matrix([R(1,100),R(41,100)])
mu=(As*As.T).inv()*(-hs-As*v); uncon=v+As.T*mu
assert all(i>0 for i in mu) and uncon[1]>R(1,16)
N=S.Matrix.vstack(As[0,:],S.Matrix([[0,-1,0]])); b=S.Matrix([-hs[0],-R(1,16)])
mult=(N*N.T).inv()*(b-N*v); sat=v+N.T*mult
assert all(i>0 for i in mult) and (As*sat+hs)[1]>0
assert sat[1]==R(1,16) and sat[0]**2+sat[2]**2<1
assert (p.subs(point)).dot(p.subs(point))/2==R(531,100)<R(49,9)
print('Parabolic saturation: nominal=',list(v),'unbounded=',list(uncon),'bounded=',list(sat),'multipliers=',list(mult))
g=R(5,2)-R(3,2)*(x-2)**2
assert S.factor(S.diff(x*x+g*g,x))==(x-3)*(3*x-7)*(3*x-2) or S.expand(S.diff(x*x+g*g,x)-(x-3)*(3*x-7)*(3*x-2))==0
assert (x*x+g*g).subs(x,R(7,3))==R(98,9)
print('Parabolic energy barrier 4/9; compact graph norm^2 max 98/9 on g>0.')

# Spherical support classification.
cs=[S.Matrix([3,1,0]),S.Matrix([3,-R(1,2),S.sqrt(3)/2]),S.Matrix([3,-R(1,2),-S.sqrt(3)/2])]
for j in range(1,4):
    o=sum(cs[:j],S.zeros(3,1))/j; rr=S.sqrt(2-(cs[0]-o).dot(cs[0]-o)); pe=(1+rr/S.sqrt(o.dot(o)))*o
    grads=S.Matrix.vstack(*[2*(pe-ci).T for ci in cs[:j]])
    mu=(grads*grads.T).inv()*grads*pe
    assert grads.rank()==j and (grads.T*mu-pe).applyfunc(S.simplify)==S.zeros(3,1)
    assert all(S.simplify(k)>0 for k in mu)
    assert all(S.simplify((pe-ci).dot(pe-ci)-2)==0 for ci in cs[:j])
    assert all(S.simplify((pe-ci).dot(pe-ci)-2)>0 for ci in cs[j:])
    print('Sphere face size',j,'tangential eigenvalue',S.simplify(S.sqrt(o.dot(o))/rr) if j<3 else 'none (full rank)','multipliers',list(mu.applyfunc(S.simplify)))

# Counterexample to W monotonicity for the DIRECT fourth-order controller.
p=S.Matrix([R(401,100),0,0]); v=S.Matrix([0,0,1]); a=S.zeros(3,1); j=S.Matrix([-R(347,100),-R(1,2),-3]); q=p-cs[0]
h0=q.dot(q)-2; h1=2*q.dot(v); h2=2*q.dot(a)+2*v.dot(v); h3=2*q.dot(j)+6*v.dot(a)
psi=[h0,h1+h0,h2+2*h1+h0,h3+3*h2+3*h1+h0]
assert psi==[R(i,10000) for i in (201,201,20201,107)]
D=(p.dot(p)-8-8*v.dot(j)-6*a.dot(a)-24*v.dot(a)-12*v.dot(v))/2
nom=-p-4*v-6*a-4*j; u=nom+max(0,D)*q/q.dot(q)
w=j+3*a+3*v+p; wd=u+3*j+3*a+v
assert w.dot(wd)==R(940178211,202010000)
print('Direct order-4 witness: psi=',psi,' Wdot=',w.dot(wd))

# Check stopping polynomial endpoint jets.
t=S.symbols('t'); Bs=[t*(1-t)**4*(1+4*t+10*t*t),t*t*(1-t)**4*(1+4*t)/2,t**3*(1-t)**4/6]
for j,b in enumerate(Bs,1):
    assert all(S.diff(b,t,k).subs(t,0)==int(j==k) for k in range(4))
    assert all(S.diff(b,t,k).subs(t,1)==0 for k in range(4))
print('Order-4 stopping polynomial endpoint jets verified.')

# Exact sharp margin halfspace certificates on representative rational b.
for b in (R(1,4),R(1,2),R(3,4),R(9,10)):
    a=b*b if b<=R(1,2) else (1+b-S.sqrt(2*(1-b)))/2
    t=b*S.sqrt(1-b*b) if b<=R(1,2) else S.sqrt(1-b*b)/2
    q=S.Matrix([1,0]); z=S.Matrix([b,S.sqrt(1-b*b)]); w=S.Matrix([a,t]); n=q-w; d=S.simplify(n.dot(w))
    assert S.simplify(n.dot(z)-d)==0 and d>=0
    coeff=S.Matrix.hstack(n,z).inv()*q
    assert all(S.simplify(k)>=0 for k in coeff)
    print('Margin b=',b,' exact projection descent=',a)
print('ALL EXACT CHECKS PASSED')
