"""Independent numerical checks for the explicitly adapted GDAP algorithms."""
import numpy as np
import pytest

from gdap_comparison.algorithms import (
    amplitude_objective, amplitude_objective_gradient, sign_complex,
    hankel_lift, hankel_average, project_hankel, tangent_projection,
    _fast_truncation, fit_gdap,
)


def problem(seed=42, batch=3, n=12, k=2, p=9):
    rng = np.random.default_rng(seed)
    def cn(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)
    s = cn((batch, k, p))
    b = np.full((batch, n, p), 1.4 + 0.2j)
    truth = cn((batch, n, k))
    z = np.abs(truth @ s + b + 0.1 * cn(b.shape))
    return z, s, b, cn(truth.shape)


def independent_hankel_projection(g, rank):
    n, k = g.shape
    q = (n + 1) // 2
    m = n - q + 1
    result = np.empty_like(g)
    if rank == q:
        return g.copy()
    for user in range(k):
        h = np.array([[g[i+j, user] for j in range(q)] for i in range(m)])
        u, singular, vh = np.linalg.svd(h, full_matrices=False)
        low = u[:, :rank] @ np.diag(singular[:rank]) @ vh[:rank]
        result[:, user] = [np.mean([low[i,j] for i in range(m) for j in range(q) if i+j == t]) for t in range(n)]
    return result


def independent_gdap(z, s, b, g, rank, steps):
    """Direct, scalar-block translation with explicit Kronecker sensing."""
    n, k = g.shape
    p = s.shape[-1]
    a = np.kron(s.T, np.eye(n))
    y = z.reshape(-1, order="F")
    reference = b.reshape(-1, order="F")
    x = g.reshape(-1, order="F").copy()
    beta0 = len(y) / np.linalg.norm(s, 2)**2
    for _ in range(steps):
        field = a @ x + reference
        phase = np.array([f/abs(f) if abs(f)>0 else 0j for f in field])
        grad = a.conj().T @ (field-y*phase) / len(y)
        old = np.linalg.norm(np.abs(field)-y)**2/(2*len(y))
        step = beta0
        for attempt in range(31):
            candidate = x - step*grad
            score = np.linalg.norm(np.abs(a@candidate+reference)-y)**2/(2*len(y))
            if score <= old:
                break
            step *= 0.5
        if score > old:
            continue
        x = independent_hankel_projection(candidate.reshape((n,k),order="F"),rank).reshape(-1,order="F")
    return x.reshape((n,k),order="F")


def test_affine_adjoint_and_directional_gradient():
    z,s,b,g = problem()
    rng=np.random.default_rng(3)
    direction=rng.normal(size=g.shape)+1j*rng.normal(size=g.shape)
    residual=rng.normal(size=z.shape)+1j*rng.normal(size=z.shape)
    left=np.vdot(direction@s,residual)
    right=np.vdot(direction,residual@np.swapaxes(s.conj(),-2,-1))
    np.testing.assert_allclose(left,right,rtol=2e-14,atol=2e-14)
    _,gradient=amplitude_objective_gradient(z,s,b,g)
    for direction in (direction,direction.real,1j*direction.imag):
        eps=1e-6
        finite=(amplitude_objective(z,s,b,g+eps*direction)-amplitude_objective(z,s,b,g-eps*direction))/(2*eps)
        analytic=np.sum((gradient.conj()*direction).real,axis=(-2,-1))
        np.testing.assert_allclose(finite,analytic,rtol=2e-7,atol=2e-9)


def test_zero_phase_and_reference_are_correct():
    np.testing.assert_array_equal(sign_complex(np.array([0,1j,-3])),[0,1j,-1])
    z,s,b,g=problem(batch=1)
    g[:]=0;b[:]=0
    objective,gradient=amplitude_objective_gradient(z,s,b,g)
    assert np.isfinite(objective).all()
    np.testing.assert_array_equal(gradient,0)
    b[:]=1.4+0.2j
    _,gradient=amplitude_objective_gradient(z,s,b,g)
    assert np.linalg.norm(gradient)>0


def test_hankel_inverse_and_projector_match_independent_and_existing():
    _,_,_,g=problem(n=13)
    np.testing.assert_allclose(hankel_average(hankel_lift(g)),g,atol=3e-16)
    ranks=np.array([1,3,7])
    got=project_hankel(g,ranks)
    for i,r in enumerate(ranks):
        np.testing.assert_allclose(got[i],independent_hankel_projection(g[i],r),atol=3e-14)
    np.testing.assert_array_equal(got[2],g[2])
    from codex_verification.solver import project
    np.testing.assert_allclose(got,project(g,ranks,sweeps=1),atol=3e-14)


@pytest.mark.parametrize("with_reference",[False,True])
def test_gdap_matches_independent_explicit_operator(with_reference):
    z,s,b,g=problem(batch=2,n=10)
    if not with_reference:b[:]=0
    got,diag=fit_gdap(z,s,b,g,[2,3],steps=6,snapshots=(0,1,6))
    for i,r in enumerate([2,3]):
        expected=independent_gdap(z[i],s[i],b[i],g[i],r,6)
        np.testing.assert_allclose(got[i],expected,rtol=3e-12,atol=3e-12)
    assert set(diag['snapshots'])=={0,1,6}
    np.testing.assert_array_equal(diag['snapshots'][0],g)
    np.testing.assert_array_equal(diag['snapshots'][6],got)
    assert not diag['unprojected_decrease_violations'].any()
    assert not diag['line_search_failures'].any()


@pytest.mark.parametrize("rank",[2,4,5])
def test_fast_core_matches_explicit_tangent_projection(rank):
    _,_,_,g=problem(batch=2,n=12)
    h=hankel_lift(g)
    rng=np.random.default_rng(8)
    previous=rng.normal(size=h.shape)+1j*rng.normal(size=h.shape)
    u,_,vh=np.linalg.svd(previous,full_matrices=False)
    u=u[...,:rank];v=np.swapaxes(vh[...,:rank,:].conj(),-2,-1)
    low,unew,vnew,fallback=_fast_truncation(h,u,v,rank)
    projected=tangent_projection(h,u,v)
    up,sp,vhp=np.linalg.svd(projected,full_matrices=False)
    expected=(up[...,:rank]*sp[...,None,:rank])@vhp[...,:rank,:]
    np.testing.assert_allclose(low,expected,rtol=3e-12,atol=3e-12)
    np.testing.assert_allclose(np.swapaxes(unew.conj(),-2,-1)@unew,np.broadcast_to(np.eye(rank),(*h.shape[:-2],rank,rank)),atol=2e-12)
    np.testing.assert_allclose(np.swapaxes(vnew.conj(),-2,-1)@vnew,np.broadcast_to(np.eye(rank),(*h.shape[:-2],rank,rank)),atol=2e-12)
    if 2*rank>min(h.shape[-2:]):assert fallback.all()


@pytest.mark.parametrize("fast",[False,True])
def test_batched_serial_and_full_rank_agree(fast):
    z,s,b,g=problem(batch=3,n=12)
    ranks=np.array([2,5,6])
    got,diag=fit_gdap(z,s,b,g,ranks,steps=9,fast=fast,snapshots=(5,))
    for i,r in enumerate(ranks):
        serial,sd=fit_gdap(z[i:i+1],s[i:i+1],b[i:i+1],g[i:i+1],r,steps=9,fast=fast)
        np.testing.assert_allclose(got[i],serial[0],atol=2e-12,rtol=2e-12)
    basic,_=fit_gdap(z[2:],s[2:],b[2:],g[2:],6,steps=9,fast=False)
    np.testing.assert_array_equal(got[2:],basic)
    assert diag['finite'].all()
    np.testing.assert_array_equal(diag['iterations'],9)


def test_first_fast_step_is_ordinary_gdap_and_zero_budget():
    z,s,b,g=problem()
    ordinary,_=fit_gdap(z,s,b,g,[1,2,6],steps=1)
    fast,_=fit_gdap(z,s,b,g,[1,2,6],steps=1,fast=True)
    np.testing.assert_allclose(fast,ordinary,atol=3e-14)
    zero,diag=fit_gdap(z,s,b,g,2,steps=0,snapshots=(0,))
    np.testing.assert_array_equal(zero,g)
    np.testing.assert_array_equal(diag['initial_objective'],diag['final_objective'])


def test_fast_degenerate_basis_falls_back_safely():
    _,_,_,g=problem(batch=1,n=12)
    h=hankel_lift(g)
    u,s,vh=np.linalg.svd(h,full_matrices=False)
    u=u[...,:2];v=np.swapaxes(vh[...,:2,:].conj(),-2,-1)
    lowrank=(u*s[...,None,:2])@np.swapaxes(v.conj(),-2,-1)
    got,_,_,_= _fast_truncation(lowrank,u,v,2)
    np.testing.assert_allclose(got,lowrank,atol=1e-12)


def test_rejects_invalid_rank_and_shape():
    z,s,b,g=problem()
    for rank in (0,7,1.5):
        with pytest.raises(ValueError):fit_gdap(z,s,b,g,rank,steps=1)
    with pytest.raises(ValueError):fit_gdap(z,s,b,g,2,steps=-1)
