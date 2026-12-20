import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.LameOperatorIdentities
import tev.L01_Continuum.Calderon.LameSystemReduction

/-!
# Шаг 4D-2c: векторная калибровка Накамуры -- Ульмана `u = μ^{-1/2} v`

Этот файл завершает вторую половину алгебраической редукции Накамуры -- Ульмана:
калибровку векторной части `u = μ^{-1/2} v` в операторе Ламэ
`divStress λ μ u = μ Δu + (λ+μ) ∇(div u) + (div u) ∇λ + 2 ε(u)∇μ`.

## Содержание

* `muInvSqrt μ = μ^{-1/2}` и её производные (`contDiff_muInvSqrt`,
  `fderiv_muInvSqrt_coord`);
* тождества для степеней `μ`: `mu_mul_muInvSqrt`, `mu_mul_rpow_neg_three_halves`;
* разложение сдвиговой части `2 ε(μ^{-1/2} v)∇μ` (`two_strainGradMul_smul`);
* сокращение первой производной `∑ⱼ (∂ⱼμ)(∂ⱼvᵢ)` в сумме
  `μ • Δ(μ^{-1/2} v) + 2 ε(μ^{-1/2} v)∇μ` (`mu_dirGradVec_add_strain`) и полное
  тождество `nakamura_uhlmann_vector_gauge_cancellation`;
* градиентное разложение остатка первого порядка (`grad_dotGrad_decomposition`):
  `∑ⱼ (∂ⱼ ln μ)(∂ᵢ vⱼ) = ∂ᵢ(v · ∇ln μ) - ∑ⱼ vⱼ ∂ᵢ∂ⱼ ln μ`.

Обозначения: `X = ℝ³` (`EuclideanSpace ℝ (Fin 3)`), `V = X`,
`coordDeriv u i x = ∂ᵢu(x)`, `divV u = ∑ᵢ ∂ᵢuᵢ`, `laplaceV u = Δu`,
`gradS γ = ∇γ`, `laplaceS γ = Δγ`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.style.setOption false
set_option maxHeartbeats 4000000

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter
open Tev.L01.ElasticityBoundary
open scoped BigOperators Topology

/-! ### 1. Функция `μ^{-1/2}` и её производные -/

/-- Калибровочный множитель Накамуры -- Ульмана `μ^{-1/2}`. -/
def muInvSqrt (mu : X → ℝ) (x : X) : ℝ := (mu x) ^ (-(1 / 2 : ℝ))

lemma contDiff_muInvSqrt (mu : X → ℝ) (hm : ContDiff ℝ 2 mu) (hmu : ∀ x, 0 < mu x) :
    ContDiff ℝ 2 (muInvSqrt mu) := by
  have h : ContDiff ℝ 2 (fun x => (mu x) ^ (-(1 / 2 : ℝ))) :=
    hm.rpow_const_of_ne (fun x => ne_of_gt (hmu x))
  exact h

lemma fderiv_muInvSqrt_coord (mu : X → ℝ) (hm : ContDiff ℝ 2 mu) (hmu : ∀ x, 0 < mu x)
    (x : X) (j : Fin 3) :
    fderiv ℝ (muInvSqrt mu) x (coordVector j)
      = -(1 / 2 : ℝ) * (mu x) ^ (-(3 / 2 : ℝ)) * fderiv ℝ mu x (coordVector j) := by
  have hpos : mu x ≠ 0 := ne_of_gt (hmu x)
  have hdiff : DifferentiableAt ℝ mu x := (hm.differentiable (by norm_num)).differentiableAt
  have h : HasFDerivAt (muInvSqrt mu)
      ((-(1 / 2 : ℝ) * (mu x) ^ (-(1 / 2 : ℝ) - 1)) • fderiv ℝ mu x) x :=
    hdiff.hasFDerivAt.rpow_const (Or.inl hpos)
  have h2 := congrArg (fun L : X →L[ℝ] ℝ => L (coordVector j)) h.fderiv
  simp only [smul_apply, smul_eq_mul] at h2
  rw [show (-(1 / 2 : ℝ)) - 1 = -(3 / 2 : ℝ) by norm_num] at h2
  exact h2

/-- `μ · μ^{-1/2} = μ^{1/2}` при `μ > 0`. -/
lemma mu_mul_muInvSqrt (mu : X → ℝ) (x : X) (h : 0 < mu x) :
    mu x * muInvSqrt mu x = mu x ^ (1 / 2 : ℝ) := by
  have h1 : mu x * muInvSqrt mu x = mu x ^ (1 : ℝ) * mu x ^ (-(1 / 2 : ℝ)) := by
    rw [Real.rpow_one]
    rfl
  rw [h1, ← Real.rpow_add h]
  congr 1
  norm_num

/-- `μ · μ^{-3/2} = μ^{-1/2}` при `μ > 0`. -/
lemma mu_mul_rpow_neg_three_halves (mu : X → ℝ) (x : X) (h : 0 < mu x) :
    mu x * (mu x) ^ (-(3 / 2 : ℝ)) = muInvSqrt mu x := by
  have h1 : mu x * (mu x) ^ (-(3 / 2 : ℝ)) = mu x ^ (1 : ℝ) * mu x ^ (-(3 / 2 : ℝ)) := by
    rw [Real.rpow_one]
  rw [h1, ← Real.rpow_add h, muInvSqrt]
  congr 1
  norm_num

/-! ### 2. Покоординатные формулы -/

/-- Покоординатная формула направленного градиента:
`dirGradVec γ w x k = ∑ⱼ (∂ⱼγ) (∂ⱼwₖ)`. -/
lemma dirGradVec_apply_coord (γ : X → ℝ) (w : X → V) (x : X) (k : Fin 3) :
    dirGradVec γ w x k = ∑ j, fderiv ℝ γ x (coordVector j) * coordDeriv w j x k := by
  rw [dirGradVec]
  simp only [WithLp.ofLp_sum, Finset.sum_apply, PiLp.smul_apply, smul_eq_mul]

/-- Компонента линейной комбинации координатных векторов. -/
lemma sum_smul_coordVector_apply (c : Fin 3 → ℝ) (k : Fin 3) :
    (∑ i, c i • coordVector i : V) k = c k := by
  rw [WithLp.ofLp_sum, Finset.sum_apply, Finset.sum_eq_single k]
  · rw [PiLp.smul_apply, smul_eq_mul, coordVector_apply, ite_eq_left rfl, mul_one]
  · intro j _ hjk
    rw [PiLp.smul_apply, smul_eq_mul, coordVector_apply, ite_eq_right (Ne.symm hjk), mul_zero]
  · intro hk
    exact absurd (Finset.mem_univ k) hk

/-! ### 3. Градиентное разложение остатка первого порядка -/

/-- Градиентное разложение остатка первого порядка:
`∂ᵢ(v · ∇ln μ) = ∑ⱼ (∂ⱼ ln μ)(∂ᵢ vⱼ) + ∑ⱼ vⱼ ∂ᵢ∂ⱼ ln μ`. -/
lemma grad_dotGrad_decomposition (lnMu : X → ℝ) (v : X → V) (x : X) (i : Fin 3)
    (hl : ContDiff ℝ 2 lnMu) (hv : ContDiff ℝ 1 v) :
    fderiv ℝ (fun y => dotGrad lnMu v y) x (coordVector i)
      = (∑ j, fderiv ℝ lnMu x (coordVector j) * coordDeriv v i x j)
        + (∑ j, fderiv ℝ (fun y => fderiv ℝ lnMu y (coordVector j)) x (coordVector i)
            * v x j) := by
  have hfun : (fun y => dotGrad lnMu v y)
      = fun y => ∑ j, fderiv ℝ lnMu y (coordVector j) * v y j := by
    funext y
    simp only [dotGrad]
  have hdj : ∀ j : Fin 3, DifferentiableAt ℝ (fun y => v y j) x := fun j =>
    (projX j).differentiableAt.comp x ((hv.differentiable one_ne_zero).differentiableAt)
  have hd : ∀ j : Fin 3, DifferentiableAt ℝ
      (fun y => fderiv ℝ lnMu y (coordVector j) * v y j) x := fun j =>
    (differentiableAt_fderiv_coord lnMu hl j x).mul (hdj j)
  rw [hfun, fderiv_fun_sum (fun j _ => hd j), sum_apply]
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  rw [fderiv_fun_mul (differentiableAt_fderiv_coord lnMu hl j x) (hdj j)]
  simp only [add_apply, smul_apply, smul_eq_mul]
  have hvj : fderiv ℝ (fun y => v y j) x (coordVector i) = coordDeriv v i x j := by
    rw [fderiv_coord v (fun y => (hv.differentiable one_ne_zero).differentiableAt) j x]
    simp only [ContinuousLinearMap.comp_apply, PiLp.proj_apply]
    rfl
  rw [hvj]
  ring

/-! ### 4. Разложение сдвиговой части `2 ε(μ^{-1/2} v)∇μ` -/

/-- Разложение сдвиговой части при калибровке `u = μ^{-1/2} v`:
`2 ε(μ^{-1/2} v)∇μ = 2 μ^{-1/2} ε(v)∇μ + (∇μ·∇μ^{-1/2}) v + (∇μ·v) ∇μ^{-1/2}`. -/
lemma two_strainGradMul_smul (mu : X → ℝ) (v : X → V) (x : X)
    (hm : ContDiff ℝ 2 mu) (hmu : ∀ x, 0 < mu x) (hv : ContDiff ℝ 2 v) :
    (2 : ℝ) • strainGradMul (fun y => muInvSqrt mu y • v y) mu x
      = (2 * muInvSqrt mu x) • strainGradMul v mu x
        + dotGrad mu (gradS (muInvSqrt mu)) x • v x
        + dotGrad mu v x • gradS (muInvSqrt mu) x := by
  have hγ : ContDiff ℝ 2 (muInvSqrt mu) := contDiff_muInvSqrt mu hm hmu
  apply withLp_ext_coord
  intro k
  change 2 * strainGradMul (fun y => muInvSqrt mu y • v y) mu x k
    = 2 * muInvSqrt mu x * strainGradMul v mu x k
      + dotGrad mu (gradS (muInvSqrt mu)) x * v x k
      + dotGrad mu v x * gradS (muInvSqrt mu) x k
  rw [strainGradMul_apply, strainGradMul_apply]
  rw [Finset.sum_congr rfl (fun j _ => by
    rw [coordDeriv_smul_apply (muInvSqrt mu) v hγ hv j k x,
      coordDeriv_smul_apply (muInvSqrt mu) v hγ hv k j x])]
  rw [dotGrad, dotGrad, gradS_apply]
  rw [Finset.mul_sum, Finset.mul_sum, Finset.sum_mul, Finset.sum_mul]
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  rw [gradS_apply]
  ring

/-! ### 5. Сокращение сдвиговой первой производной -/

/-- Сокращение первой производной: `μ (2 dirGrad(μ^{-1/2}, v)) + 2 μ^{-1/2} ε(v)∇μ`
сводится к `μ^{-1/2} ∑ᵢ (∑ⱼ (∂ⱼμ)(∂ᵢvⱼ)) eᵢ`, так как
`2μ ∂ⱼμ^{-1/2} + μ^{-1/2} ∂ⱼμ = 0`. -/
lemma mu_dirGradVec_add_strain (mu : X → ℝ) (v : X → V) (x : X)
    (hm : ContDiff ℝ 2 mu) (hmu : ∀ x, 0 < mu x) :
    mu x • ((2 : ℝ) • dirGradVec (muInvSqrt mu) v x)
        + (2 * muInvSqrt mu x) • strainGradMul v mu x
      = muInvSqrt mu x
        • (∑ i, (∑ j, fderiv ℝ mu x (coordVector j) * coordDeriv v i x j) • coordVector i) := by
  have hterm : ∀ j : Fin 3, 2 * mu x * fderiv ℝ (muInvSqrt mu) x (coordVector j)
      = - muInvSqrt mu x * fderiv ℝ mu x (coordVector j) := by
    intro j
    rw [fderiv_muInvSqrt_coord mu hm hmu x j]
    have hgc := mu_mul_rpow_neg_three_halves mu x (hmu x)
    linear_combination (- fderiv ℝ mu x (coordVector j)) * hgc
  apply withLp_ext_coord
  intro i
  change mu x * (2 * dirGradVec (muInvSqrt mu) v x i)
      + 2 * muInvSqrt mu x * strainGradMul v mu x i
    = muInvSqrt mu x
      * ((∑ i, (∑ j, fderiv ℝ mu x (coordVector j) * coordDeriv v i x j) • coordVector i : V) i)
  rw [sum_smul_coordVector_apply, dirGradVec_apply_coord, strainGradMul_apply]
  have h1 : mu x * (2 * ∑ j, fderiv ℝ (muInvSqrt mu) x (coordVector j) * coordDeriv v j x i)
      = ∑ j, (2 * mu x * fderiv ℝ (muInvSqrt mu) x (coordVector j)) * coordDeriv v j x i := by
    rw [show mu x * (2 * ∑ j, fderiv ℝ (muInvSqrt mu) x (coordVector j) * coordDeriv v j x i)
        = 2 * mu x * ∑ j, fderiv ℝ (muInvSqrt mu) x (coordVector j) * coordDeriv v j x i
        from by ring, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    ring
  have h2 : 2 * muInvSqrt mu x * ∑ j, fderiv ℝ mu x (coordVector j)
        * ((coordDeriv v j x i + coordDeriv v i x j) / 2)
      = ∑ j, ((muInvSqrt mu x * fderiv ℝ mu x (coordVector j)) * coordDeriv v j x i
          + (muInvSqrt mu x * fderiv ℝ mu x (coordVector j)) * coordDeriv v i x j) := by
    rw [show 2 * muInvSqrt mu x * ∑ j, fderiv ℝ mu x (coordVector j)
          * ((coordDeriv v j x i + coordDeriv v i x j) / 2)
        = ∑ j, 2 * muInvSqrt mu x * (fderiv ℝ mu x (coordVector j)
          * ((coordDeriv v j x i + coordDeriv v i x j) / 2)) from by
      rw [Finset.mul_sum]]
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [h1, h2, ← Finset.sum_add_distrib]
  rw [show (∑ j, ((2 * mu x * fderiv ℝ (muInvSqrt mu) x (coordVector j)) * coordDeriv v j x i
        + ((muInvSqrt mu x * fderiv ℝ mu x (coordVector j)) * coordDeriv v j x i
          + (muInvSqrt mu x * fderiv ℝ mu x (coordVector j)) * coordDeriv v i x j)))
      = ∑ j, muInvSqrt mu x * (fderiv ℝ mu x (coordVector j) * coordDeriv v i x j) from by
    apply Finset.sum_congr rfl
    intro j _
    rw [hterm j]
    ring]
  rw [← Finset.mul_sum]

/-! ### 6. Полная векторная калибровка -/

/-- Остаток 0-го порядка по `v` в векторной калибровке `u = μ^{-1/2} v`:
содержит сам `v` (без производных) и производные `μ` до второго порядка. -/
def Q0 (mu : X → ℝ) (v : X → V) (x : X) : V :=
  (mu x * laplaceS (muInvSqrt mu) x) • v x
    + (dotGrad mu (gradS (muInvSqrt mu)) x) • v x
    + (dotGrad mu v x) • gradS (muInvSqrt mu) x

/-- Векторная калибровка Накамуры -- Ульмана `u = μ^{-1/2} v`:
в `μ • Δu + 2 ε(u)∇μ` первая производная `v` сокращается до градиентного члена
`μ^{-1/2} ∑ᵢ (∑ⱼ (∂ⱼμ)(∂ᵢvⱼ)) eᵢ`, остаются `μ^{1/2} • Δv` и остаток `Q₀`
0-го порядка по `v`. -/
theorem nakamura_uhlmann_vector_gauge_cancellation
    (mu : X → ℝ) (v : X → V) (x : X)
    (hm : ContDiff ℝ 2 mu) (hmu : ∀ x, 0 < mu x) (hv : ContDiff ℝ 2 v) :
    mu x • laplaceV (fun y => muInvSqrt mu y • v y) x
      + (2 : ℝ) • strainGradMul (fun y => muInvSqrt mu y • v y) mu x
    = mu x ^ (1 / 2 : ℝ) • laplaceV v x
      + muInvSqrt mu x
        • (∑ i, (∑ j, fderiv ℝ mu x (coordVector j) * coordDeriv v i x j) • coordVector i)
      + Q0 mu v x := by
  have hγ : ContDiff ℝ 2 (muInvSqrt mu) := contDiff_muInvSqrt mu hm hmu
  have hlap := lame_gauge_mul_scalar (muInvSqrt mu) v x hγ hv
  have hS := two_strainGradMul_smul mu v x hm hmu hv
  have hT := mu_dirGradVec_add_strain mu v x hm hmu
  have hgb : mu x * muInvSqrt mu x = mu x ^ (1 / 2 : ℝ) := mu_mul_muInvSqrt mu x (hmu x)
  calc
    mu x • laplaceV (fun y => muInvSqrt mu y • v y) x
        + (2 : ℝ) • strainGradMul (fun y => muInvSqrt mu y • v y) mu x
      = mu x • (muInvSqrt mu x • laplaceV v x + (2 : ℝ) • dirGradVec (muInvSqrt mu) v x
            + laplaceS (muInvSqrt mu) x • v x)
          + (2 : ℝ) • strainGradMul (fun y => muInvSqrt mu y • v y) mu x := by
        rw [hlap]
        module
    _ = (mu x * muInvSqrt mu x) • laplaceV v x
          + (mu x • ((2 : ℝ) • dirGradVec (muInvSqrt mu) v x)
            + (2 * muInvSqrt mu x) • strainGradMul v mu x)
          + (mu x * laplaceS (muInvSqrt mu) x) • v x
          + (dotGrad mu (gradS (muInvSqrt mu)) x) • v x
          + (dotGrad mu v x) • gradS (muInvSqrt mu) x := by
        rw [hS]
        simp only [smul_add]
        module
    _ = mu x ^ (1 / 2 : ℝ) • laplaceV v x
          + muInvSqrt mu x
            • (∑ i, (∑ j, fderiv ℝ mu x (coordVector j) * coordDeriv v i x j) • coordVector i)
          + Q0 mu v x := by
        rw [hgb, hT, Q0]
        module

end

end Tev.L01.Continuum.Calderon
