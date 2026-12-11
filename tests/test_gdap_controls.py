"""Independent parity and information-access checks for matched controls."""
import numpy as np
import pytest
from codex_verification import solver
from gdap_comparison import controls


def observations(seed=27, batch=3, n=8, k=2, p=10):
    rng = np.random.default_rng(seed)
    complex_normal = lambda shape: (rng.normal(size=shape) + 1j*rng.normal(size=shape))/np.sqrt(2)
    s = complex_normal((batch,k,p))
    b = complex_normal((batch,n,p)) + 2
    g = complex_normal((batch,n,k))
    var = np.linspace(.1,.8,batch)
    z = np.abs(g@s+b+np.sqrt(var)[:,None,None]*complex_normal((batch,n,p)))
    return z,s,b,var


def test_batched_spectral_matches_canonical_rows():
    z,s,b,var = observations()
    actual = controls.spectral_initial(z,s,b)
    expected = np.stack([solver.initial(si,zi,bi) for zi,si,bi in zip(z,s,b)])
    np.testing.assert_allclose(actual,expected,rtol=3e-13,atol=3e-13)


@pytest.mark.parametrize('sweeps',[0,1,4])
def test_batched_rician_matches_canonical_fit(sweeps):
    z,s,b,var = observations()
    ranks = np.array([1,2,4])
    initial = controls.spectral_initial(z,s,b)
    actual,diags = controls.fit_rician(z,s,b,var,initial,ranks,steps=5,sweeps=sweeps,snapshots=(2,))
    expected = np.stack([solver.fit(si,zi,bi,float(vi),iterations=5,
                        ranks=[int(ri)],sweeps=sweeps)[0]
                         for zi,si,bi,vi,ri in zip(z,s,b,var,ranks)])
    np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)
    assert set(diags['snapshots']) == {2,5}


def test_rank_selection_scores_each_world_and_each_candidate_independently():
    z,s,b,var = observations()
    rank,diag = controls.select_rank(z,s,b,var,'hs1',selection_steps=3)
    for i in range(len(z)):
        fitted=solver.fit(s[i,:,:7],z[i,:,:7],b[i,:,:7],var[i],iterations=3,
                          ranks=np.arange(1,5),sweeps=1)
        zr=np.broadcast_to(z[i:i+1,:,7:],(4,8,3))
        sr=np.broadcast_to(s[i:i+1,:,7:],(4,2,3))
        br=np.broadcast_to(b[i:i+1,:,7:],(4,8,3))
        expected_r,expected_a=controls.heldout_scores(zr,sr,br,np.full(4,var[i]),fitted)
        np.testing.assert_allclose(diag['scores'][i],expected_r,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(diag['amplitude_scores'][i],expected_a,rtol=1e-12,atol=1e-12)
        assert rank[i] == 1+np.argmin(expected_r)
        assert diag['amp_rank'][i] == 1+np.argmin(expected_a)


def test_heldout_never_enters_candidate_initialization_or_updates(monkeypatch):
    z,s,b,var=observations()
    original_initial=controls.spectral_initial
    calls=[]
    def recorded(zz,ss,bb):
        calls.append((zz.copy(),ss.copy(),bb.copy()))
        return original_initial(zz,ss,bb)
    monkeypatch.setattr(controls,'spectral_initial',recorded)
    _, first=controls.select_rank(z,s,b,var,'hs1',selection_steps=3)
    changed=z.copy(); changed[...,7:]+=20
    _, second=controls.select_rank(changed,s,b,var,'hs1',selection_steps=3)
    assert len(calls)==2
    for left,right in zip(calls[0],calls[1]):
        np.testing.assert_array_equal(left,right)
    assert calls[0][0].shape[-1]==7
    assert not np.allclose(first['scores'],second['scores'])


@pytest.mark.parametrize('method',['em','hs1','hs4','gdap','fast_gdap'])
def test_main_budget_snapshot_and_serial_batch_agreement(method):
    z,s,b,var=observations()
    actual,diag=controls.estimate(z,s,b,var,method,selection_steps=3,final_steps=4,snapshots=(7,))
    assert set(diag['snapshots'])=={4,7}
    np.testing.assert_array_equal(actual,diag['snapshots'][4])
    for i in range(len(z)):
        alone,other=controls.estimate(z[i:i+1],s[i:i+1],b[i:i+1],var[i:i+1],method,
                                      selection_steps=3,final_steps=4,snapshots=(7,))
        np.testing.assert_allclose(actual[i:i+1],alone,rtol=1e-11,atol=1e-11)
        np.testing.assert_array_equal(diag['rank'][i:i+1],other['rank'])
    assert np.all(diag['total_update_count']==(7 if method=='em' else 4*3+7))


def test_zero_field_continuous_rician_update():
    z=np.ones((2,8,10));s=np.zeros((2,2,10),complex)
    s[:,0,0]=1;s[:,1,1]=1
    b=np.zeros_like(z,complex); g=np.zeros((2,8,2),complex)
    out,diag=controls.fit_rician(z,s,b,np.ones(2),g,np.full(2,4),steps=1,sweeps=0)
    np.testing.assert_array_equal(out,g)


def test_truth_cannot_be_supplied_and_bad_shapes_rejected():
    z,s,b,var=observations()
    with pytest.raises(TypeError):
        controls.estimate(z,s,b,var,'hs1',truth=np.ones((3,8,2)))
    with pytest.raises(ValueError):
        controls.estimate(z[0],s,b,var,'hs1')
