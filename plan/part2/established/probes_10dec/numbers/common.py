import numpy as np, neural_mi as nmi, warnings
warnings.filterwarnings('ignore')
KW = dict(seed=0, show_progress=False, device='cpu')
KSG = nmi.Estimator('ksg')
GAU = nmi.Estimator('gaussian')
def mi_gauss(S, ia, ib):
    ld = lambda idx: np.linalg.slogdet(S[np.ix_(idx, idx)])[1]
    return 0.5*(ld(ia)+ld(ib)-ld(list(ia)+list(ib)))/np.log(2)
def cmi_gauss(S, ia, ib, ic):
    # I(A;B|C) = I(AC;B) - I(C;B)
    return mi_gauss(S, list(ia)+list(ic), ib) - mi_gauss(S, ic, ib) if len(ic) else mi_gauss(S, ia, ib)
def corr_pair(n, rho, d=1, rng=None):
    rng = rng or np.random.default_rng(0)
    x = rng.standard_normal((n, d)); e = rng.standard_normal((n, d))
    y = rho*x + np.sqrt(1-rho**2)*e
    return x, y
def est(r):
    return float(r.estimate)

def ksg_ref(x, y, k=4):
    from scipy.spatial import cKDTree
    from scipy.special import digamma
    x=np.asarray(x,float); y=np.asarray(y,float)
    n=len(x); z=np.hstack([x,y])
    d,_=cKDTree(z).query(z,k=k+1,p=np.inf); eps=d[:,-1]
    tx=cKDTree(x); ty=cKDTree(y)
    nx=np.array([len(tx.query_ball_point(x[i],eps[i]-1e-12,p=np.inf))-1 for i in range(n)])
    ny=np.array([len(ty.query_ball_point(y[i],eps[i]-1e-12,p=np.inf))-1 for i in range(n)])
    return (digamma(k)+digamma(n)-np.mean(digamma(nx+1)+digamma(ny+1)))/np.log(2)

from scipy.linalg import solve_discrete_lyapunov
class VAR1:
    """z_t = A z_{t-1} + e_t, e ~ N(0, Sig). Each process one channel."""
    def __init__(self, A, Sig):
        self.A=np.array(A,float); self.Sig=np.array(Sig,float)
        self.G0=solve_discrete_lyapunov(self.A,self.Sig)
        self.p=len(self.A)
    def gamma(self,h):  # Cov(z_{t+h}, z_t)
        if h>=0: return np.linalg.matrix_power(self.A,h)@self.G0
        return (np.linalg.matrix_power(self.A,-h)@self.G0).T
    def cov(self, items):  # items: list of (proc, offset)
        n=len(items); S=np.zeros((n,n))
        for a,(i,s) in enumerate(items):
            for b,(j,u) in enumerate(items):
                S[a,b]=self.gamma(s-u)[i,j]
        return S
    def mi(self, A_, B_):
        S=self.cov(list(A_)+list(B_)); na=len(A_)
        return mi_gauss(S, list(range(na)), list(range(na,na+len(B_))))
    def cmi(self, A_, B_, C_):
        if not C_: return self.mi(A_,B_)
        return self.mi(list(A_)+list(C_), B_) - self.mi(C_, B_)
    def simulate(self, n, seed, burn=500):
        rng=np.random.default_rng(seed)
        L=np.linalg.cholesky(self.Sig)
        e=rng.standard_normal((n+burn,self.p))@L.T
        z=np.zeros((n+burn,self.p))
        for t in range(1,n+burn): z[t]=self.A@z[t-1]+e[t]
        return z[burn:]
