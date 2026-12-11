"""Scale-system solver regression, including the exact T4 failure family."""
import os
import warnings

import pytest
import torch

from memory_native.donor.asym import asym_target_weights
from memory_native.donor.ptq import (
    _solve_cholesky_triangular, _solve_spd_batch, align_scales_output,
)

# The full decoder and Qwen4 expert shapes (row count, number of scale groups).
SHAPES = [(896, 7), (4864, 7), (896, 38), (512, 16), (2048, 4)]


def fixture(rows, groups):
    g = torch.Generator().manual_seed(1000 + rows + groups)
    x = torch.randn(rows, groups, groups, generator=g)
    A = x @ x.transpose(-1, -2) + .25 * torch.eye(groups)[None]
    b = torch.randn(rows, groups, generator=g)
    return A, b


def check_solution(A, b, got, ref):
    assert torch.isfinite(got).all()
    got = got.cpu().double()
    rhs = b.cpu().double()
    mat = A.cpu().double()
    residual = (mat @ got.unsqueeze(-1)).squeeze(-1) - rhs
    relative = residual.norm(dim=-1) / rhs.norm(dim=-1).clamp_min(1e-12)
    assert float(relative.max()) < 2e-4
    torch.testing.assert_close(got, ref, rtol=3e-4, atol=3e-5)
    return float(relative.max())


def reference(A, b):
    L = torch.linalg.cholesky(A.double())
    return torch.cholesky_solve(b.double().unsqueeze(-1), L).squeeze(-1)


@pytest.mark.parametrize("rows,groups", SHAPES)
def test_triangular_cpu_matches_double_reference(rows, groups):
    A, b = fixture(rows, groups)
    got = _solve_cholesky_triangular(torch.linalg.cholesky(A), b)
    check_solution(A, b, got, reference(A, b))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_triangular_matrix_rhs_for_asymmetric_targets(device):
    A, _ = fixture(1, 16)
    A = A[0]
    rhs = torch.randn(16, 9, generator=torch.Generator().manual_seed(12))
    expected = torch.linalg.solve(A.double(), rhs.double()).float()
    L = torch.linalg.cholesky(A.to(device))
    torch.testing.assert_close(_solve_cholesky_triangular(L, rhs.to(device)).cpu(), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_asymmetric_cuda_targets_do_not_use_potrs(monkeypatch):
    rng = torch.Generator().manual_seed(14)
    student = torch.randn(128, 16, generator=rng)
    teacher = student + 0.1 * torch.randn(128, 16, generator=rng)
    weight = torch.randn(9, 16, generator=rng)
    gram, cross = student.T @ student, student.T @ teacher
    expected = asym_target_weights(weight, gram, cross, strength=0.15)

    def forbid_potrs(*args, **kwargs):
        raise AssertionError("asymmetric CUDA calibration must avoid potrs")

    monkeypatch.setattr(torch, "cholesky_solve", forbid_potrs)
    result = asym_target_weights(weight.cuda(), gram.cuda(), cross.cuda(), strength=0.15)
    torch.testing.assert_close(result.cpu(), expected)


@pytest.mark.parametrize("backend", ["triangular", "cpu"])
@pytest.mark.parametrize("rows,groups", SHAPES)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_scale_systems(rows, groups, backend, monkeypatch):
    monkeypatch.setenv("MEMORY_NATIVE_CUDA_SPD", backend)
    A, b = fixture(rows, groups)
    ref = reference(A, b)
    original = torch.cholesky_solve
    def forbid_cuda_potrs(rhs, factor, *args, **kwargs):
        assert not factor.is_cuda, "CUDA potrs regression"
        return original(rhs, factor, *args, **kwargs)
    monkeypatch.setattr(torch, "cholesky_solve", forbid_cuda_potrs)
    got = _solve_spd_batch(A.cuda(), b.cuda())
    torch.cuda.synchronize()
    assert got.is_cuda
    check_solution(A, b, got, ref)


def test_mixed_failed_row_is_not_passed_to_cholesky_solve(monkeypatch):
    A = torch.tensor([[[4.,1.],[1.,2.]],[[0.,1.],[1.,0.]]])
    b = torch.tensor([[2.,3.],[4.,5.]])
    old = torch.cholesky_solve
    def valid_only(rhs,L,*args,**kwargs):
        assert L.shape[0] == 1
        assert (L.diagonal(dim1=-1,dim2=-2)>0).all()
        return old(rhs,L,*args,**kwargs)
    monkeypatch.setattr(torch,"cholesky_solve",valid_only)
    with pytest.warns(RuntimeWarning,match="falling back per row"):
        got=_solve_spd_batch(A,b)
    torch.testing.assert_close((A@got.unsqueeze(-1)).squeeze(-1),b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("backend", ["triangular", "cpu"])
def test_actual_align_cuda(backend, monkeypatch):
    monkeypatch.setenv("MEMORY_NATIVE_CUDA_SPD", backend)
    g = torch.Generator().manual_seed(302)
    w = torch.randn(128, 896, generator=g)*.1
    X = torch.randn(1024,896,generator=g)
    H = X.T@X / len(X)
    T = torch.randint(-1,2,w.shape,generator=g).float()
    ref, _ = align_scales_output(w,T,H,group=128)
    got, Q = align_scales_output(w.cuda(),T.cuda(),H.cuda(),group=128)
    torch.cuda.synchronize()
    torch.testing.assert_close(got.cpu(),ref,rtol=5e-4,atol=1e-6)
    assert torch.isfinite(Q).all()


if __name__=="__main__":
    # Standalone preflight; isolate different CUDA backends in separate
    # processes so a failure cannot poison the full conversion context.
    import argparse, json
    p=argparse.ArgumentParser()
    p.add_argument("--backend",choices=("triangular","cpu"),required=True)
    p.add_argument("--allow-other-cuda",action="store_true")
    a=p.parse_args()
    assert torch.cuda.is_available()
    if not a.allow_other_cuda:
        assert torch.cuda.get_device_capability(0)==(7,5)
        assert "T4" in torch.cuda.get_device_name(0)
    print("GPU",torch.cuda.get_device_name(0),torch.cuda.get_device_capability(0),flush=True)
    os.environ["MEMORY_NATIVE_CUDA_SPD"]=a.backend
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    for rows,groups in SHAPES:
        A,b=fixture(rows,groups)
        ref=reference(A,b)
        got=_solve_spd_batch(A.cuda(),b.cuda())
        torch.cuda.synchronize()
        error=check_solution(A,b,got,ref)
        print(json.dumps({"backend":a.backend,"rows":rows,"groups":groups,
                          "max_relative_residual":error}),flush=True)
    # Exercise the real alignment path too, not just synthetic SPD matrices.
    from _pytest.monkeypatch import MonkeyPatch
    with MonkeyPatch.context() as mp:
        test_actual_align_cuda(a.backend,mp)
    print("SPD_T4_PREFLIGHT_PASS "+a.backend,flush=True)
