import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.VariationalEllipticity
import tev.L01_Continuum.Calderon.DivergenceKorn
import tev.L01_Continuum.Calderon.LameOperatorIdentities

/-!
# Шаг 4D-2b: редукция системы Ламэ к диагональной 4×4 системе

Этот файл реализует точную редукцию системы Ламэ `divStress λ μ u = 0`
к системе второго порядка с главной частью `Δ·I₄` на `C³`-полях, вводя
скалярное поле `θ = (λ + 2μ) div u`.

Обозначения: `X = ℝ³` (`EuclideanSpace ℝ (Fin 3)`), `V = X`,
`coordDeriv u i x = ∂ᵢu(x)`, `divV u = ∑ᵢ ∂ᵢuᵢ`, `laplaceV u = Δu`,
`gradDiv u = ∇(div u)`, `laplaceS γ = Δγ`, `gradS γ = ∇γ`.

## Доказано в этом файле

* `theta` — поле `θ = (λ + 2μ) div u` и элементарные леммы о нём
  (`divV_eq_theta_div`);
* `gradS_theta`, `gradDiv_eq_theta` — связь `∇θ` с `∇(div u)`;
* `laplaceV_eq_of_divStress_eq_zero` — уравнение для `u`
  `Δu = -((λ+μ)/μ)∇(div u) - (div u/μ)∇λ - (2/μ)ε(u)∇μ`;
* `laplaceV_eq_of_divStress_eq_zero_theta` — то же с `∇θ` вместо `∇(div u)`;
* `sum_coordDeriv_laplaceV` / `divV_laplaceV` — коммутация `div` и `Δ`;
* правила произведения для скалярных операторов `laplaceS`, `dotGrad`;
* `divV_strainGradMul` — разложение `divV(ε(u)∇μ)`;
* `divV_divStress_eq_raw`, `divV_divStress_eq` — точное тождество
  `div(div σ) = Δθ - 2∇μ·∇(div u) - 2(Δμ)div u + 2∇μ·Δu + 2∑(∂ᵢ∂ⱼμ)∂ⱼuᵢ`;
* `laplaceS_theta_of_divStress_eq_zero` — при `divStress = 0` скалярное
  уравнение с главным членом `Δθ`;
* `laplaceS_theta_closed` — замкнутое уравнение для `θ`:
  `Δθ = (2/μ) ∇μ·∇θ + c₀(x) θ + B₁(x, u)`, где `c₀` зависит только от
  `λ, μ` и их производных, а `B₁` содержит только сам `u` и его первые
  производные (`Δu` и `∇(div u)` исключены);
* `thetaTilde` (`θ̃ = θ/μ = (λ/μ + 2) div u`) и калибровочное сокращение
  Накамуры--Ульмана `nakamura_uhlmann_theta_tilde_cancellation`: при `θ = μ θ̃`
  все члены с `∇θ̃` в `Δθ - (2/μ) ∇μ·∇θ` тождественно исчезают.

## Замыкание уравнения для `θ`

Подстановка уравнения для `u` в `Δθ` даёт замкнутое уравнение из
`laplaceS_theta_closed`: коэффициент при `∇μ·∇θ` равен `2/μ` в силу
тождества `2/(λ+2μ) + 2(λ+μ)/(μ(λ+2μ)) = 2/μ`, а после калибровки
`θ = μ θ̃` остаётся только `μ Δθ̃ + q₀ θ̃ + B₁(∇u) = 0`.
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

/-! ### 1. Поле `θ = (λ + 2μ) div u` -/

/-- `θ = (λ + 2μ) div u` — скалярная «продольная» компонента деформации. -/
def theta (lam mu : X → ℝ) (u : X → V) (x : X) : ℝ :=
  (lam x + 2 * mu x) * divV u x

/-- Коэффициент `λ + 2μ` (модуль продольной волны). -/
abbrev lamTwoMu (lam mu : X → ℝ) (x : X) : ℝ := lam x + 2 * mu x

@[simp] lemma theta_apply (lam mu : X → ℝ) (u : X → V) (x : X) :
    theta lam mu u x = (lam x + 2 * mu x) * divV u x := rfl

@[simp] lemma lamTwoMu_apply (lam mu : X → ℝ) (x : X) :
    lamTwoMu lam mu x = lam x + 2 * mu x := rfl

lemma theta_eq_lamTwoMu_mul (lam mu : X → ℝ) (u : X → V) :
    theta lam mu u = fun x => lamTwoMu lam mu x * divV u x := rfl

/-- Если `λ + 2μ ≠ 0`, то `div u = θ / (λ + 2μ)`. -/
lemma divV_eq_theta_div (lam mu : X → ℝ) (u : X → V) (x : X)
    (ha : lam x + 2 * mu x ≠ 0) :
    divV u x = theta lam mu u x / (lam x + 2 * mu x) := by
  rw [theta_apply]
  field_simp

/-! ### 2. Производные `θ` -/

/-- `∇θ = (div u) ∇(λ+2μ) + (λ+2μ) ∇(div u)`. -/
lemma gradS_theta (lam mu : X → ℝ) (u : X → V) (x : X)
    (hl : ContDiff ℝ 1 lam) (hm : ContDiff ℝ 1 mu) (hu : ContDiff ℝ 2 u) :
    gradS (theta lam mu u) x
      = divV u x • gradS (lamTwoMu lam mu) x + lamTwoMu lam mu x • gradDiv u x := by
  have htheta : theta lam mu u = fun y => (lam y + 2 * mu y) * divV u y := rfl
  rw [htheta]
  apply withLp_ext_coord
  intro k
  simp only [WithLp.ofLp_add, WithLp.ofLp_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  rw [gradS_apply, gradS_apply, gradDiv_apply]
  have hdl : DifferentiableAt ℝ (fun y => lam y + 2 * mu y) x :=
    (hl.differentiable one_ne_zero).differentiableAt.add
      (((hm.differentiable one_ne_zero).differentiableAt).const_mul 2)
  have hdu : DifferentiableAt ℝ (divV u) x := differentiableAt_divV u hu x
  rw [fderiv_fun_mul hdl hdu]
  simp only [add_apply, smul_apply, smul_eq_mul]
  have hlm : fderiv ℝ (fun y => lam y + 2 * mu y) x (coordVector k)
      = fderiv ℝ lam x (coordVector k) + 2 * fderiv ℝ mu x (coordVector k) := by
    rw [fderiv_fun_add (hl.differentiable one_ne_zero).differentiableAt
      (((hm.differentiable one_ne_zero).differentiableAt).const_mul 2),
      fderiv_const_mul ((hm.differentiable one_ne_zero).differentiableAt) 2]
    simp only [add_apply, smul_apply, smul_eq_mul]
  rw [hlm]
  ring

/-- Если `λ + 2μ ≠ 0`, то `∇(div u) = ∇θ/(λ+2μ) - (θ/(λ+2μ)²) ∇(λ+2μ)`. -/
lemma gradDiv_eq_theta (lam mu : X → ℝ) (u : X → V) (x : X)
    (hl : ContDiff ℝ 1 lam) (hm : ContDiff ℝ 1 mu) (hu : ContDiff ℝ 2 u)
    (ha : lamTwoMu lam mu x ≠ 0) :
    gradDiv u x
      = (lamTwoMu lam mu x)⁻¹ • gradS (theta lam mu u) x
        - (theta lam mu u x / (lamTwoMu lam mu x) ^ 2) • gradS (lamTwoMu lam mu) x := by
  have ha' : lam x + 2 * mu x ≠ 0 := ha
  have h := gradS_theta lam mu u x hl hm hu
  have h' : lamTwoMu lam mu x • gradDiv u x
      = gradS (theta lam mu u) x - divV u x • gradS (lamTwoMu lam mu) x := by
    rw [h, add_sub_cancel_left]
  have h2 : (lamTwoMu lam mu x)⁻¹ • (lamTwoMu lam mu x • gradDiv u x) = gradDiv u x := by
    rw [smul_smul, inv_mul_cancel₀ ha, one_smul]
  have hcoef : (lamTwoMu lam mu x)⁻¹ * divV u x
      = theta lam mu u x / (lamTwoMu lam mu x) ^ 2 := by
    rw [divV_eq_theta_div lam mu u x ha']
    field_simp
  rw [← h2, h', smul_sub, smul_smul, hcoef]

/-! ### 3. Уравнение для `u` при `divStress λ μ u = 0` -/

/-- При `divStress λ μ u = 0` и `μ ≠ 0`:
`Δu = -((λ+μ)/μ) • ∇(div u) - (div u/μ) • ∇λ - (2/μ) • (ε(u)∇μ)`. -/
theorem laplaceV_eq_of_divStress_eq_zero (lam mu : X → ℝ) (u : X → V) (x : X)
    (hu : ContDiff ℝ 2 u) (hl : ContDiff ℝ 1 lam) (hm : ContDiff ℝ 1 mu)
    (hmu : mu x ≠ 0) (h : divStress lam mu u x = 0) :
    laplaceV u x
      = -((lam x + mu x) / mu x) • gradDiv u x
        - (divV u x / mu x) • gradS lam x
        - (2 / mu x) • strainGradMul u mu x := by
  have hx : mu x • laplaceV u x + (lam x + mu x) • gradDiv u x
      + divV u x • gradS lam x + 2 • strainGradMul u mu x = 0 := by
    have h0 := lame_divStress_expansion lam mu u x hu hl hm
    rw [h] at h0
    exact h0.symm
  have hmul : mu x • laplaceV u x
      = -((lam x + mu x) • gradDiv u x + divV u x • gradS lam x
          + 2 • strainGradMul u mu x) := by
    have hx' : mu x • laplaceV u x + ((lam x + mu x) • gradDiv u x
        + divV u x • gradS lam x + 2 • strainGradMul u mu x) = 0 := by
      rw [← hx]
      abel
    exact eq_neg_of_add_eq_zero_left hx'
  calc laplaceV u x = (mu x)⁻¹ • (mu x • laplaceV u x) := by
        rw [smul_smul, inv_mul_cancel₀ hmu, one_smul]
    _ = (mu x)⁻¹ • -((lam x + mu x) • gradDiv u x + divV u x • gradS lam x
          + 2 • strainGradMul u mu x) := by rw [hmul]
    _ = -((lam x + mu x) / mu x) • gradDiv u x - (divV u x / mu x) • gradS lam x
          - (2 / mu x) • strainGradMul u mu x := by
        rw [smul_neg, smul_add, smul_add]
        simp only [smul_smul]
        rw [div_eq_inv_mul, div_eq_inv_mul, div_eq_inv_mul]
        module

/-! ### 4. Коммутация дивергенции и лапласиана -/

/-- `∂ᵢuₖ` как `C²`-функция при `u ∈ C³`. -/
lemma contDiff_coordDeriv (u : X → V) (hu : ContDiff ℝ 3 u) (i k : Fin 3) :
    ContDiff ℝ 2 (fun z => coordDeriv u i z k) := by
  have hfd : ContDiff ℝ 2 (fderiv ℝ u) := hu.fderiv_right (m := 2) (by norm_num)
  have h1 : ContDiff ℝ 2 (fun z => fderiv ℝ u z (coordVector i)) :=
    hfd.clm_apply contDiff_const
  have h2 : ContDiff ℝ 2 (fun z => (fderiv ℝ u z (coordVector i)) k) := by fun_prop
  exact h2

/-- `∑ₖ ∂ₖ(Δu)ₖ = Δ(div u)`: дивергенция и лапласиан коммутируют. -/
theorem sum_coordDeriv_laplaceV (u : X → V) (hu : ContDiff ℝ 3 u) (x : X) :
    ∑ k, fderiv ℝ (fun y => laplaceV u y k) x (coordVector k) = laplaceS (divV u) x := by
  have hu2 : ContDiff ℝ 2 u := hu.of_le (by norm_num)
  have hcd : ∀ i k : Fin 3, ContDiff ℝ 2 (fun z => coordDeriv u i z k) :=
    fun i k => contDiff_coordDeriv u hu i k
  have hstep1 : ∑ k, fderiv ℝ (fun y => laplaceV u y k) x (coordVector k)
      = ∑ k, ∑ i, fderiv ℝ (fun y => fderiv ℝ (fun z => coordDeriv u i z k) y
          (coordVector i)) x (coordVector k) := by
    apply Finset.sum_congr rfl
    intro k _
    rw [show (fun y => laplaceV u y k)
        = fun y => ∑ i, fderiv ℝ (fun z => coordDeriv u i z k) y (coordVector i)
        from funext (fun y => laplaceV_apply u y k)]
    rw [fderiv_fun_sum (fun i _ => differentiableAt_fderiv_coord _ (hcd i k) i x)]
    exact sum_apply Finset.univ _ _
  have hsymm : ∀ i k : Fin 3, fderiv ℝ (fun y =>
        fderiv ℝ (fun z => coordDeriv u i z k) y (coordVector i)) x (coordVector k)
      = fderiv ℝ (fun y => fderiv ℝ (fun z => coordDeriv u i z k) y (coordVector k))
        x (coordVector i) := by
    intro i k
    rw [fderiv_fderiv_scalar_apply _ (hcd i k) i x (coordVector k),
      fderiv_fderiv_scalar_apply _ (hcd i k) k x (coordVector i)]
    exact (hcd i k).contDiffAt.isSymmSndFDerivAt (𝕜 := ℝ) (n := 2) (by simp)
      (coordVector k) (coordVector i)
  have hstep2 : ∀ i : Fin 3, ∑ k, fderiv ℝ (fun y =>
        fderiv ℝ (fun z => coordDeriv u i z k) y (coordVector k)) x (coordVector i)
      = fderiv ℝ (fun y => fderiv ℝ (divV u) y (coordVector i)) x (coordVector i) := by
    intro i
    have hfs : fderiv ℝ (fun y => ∑ k, fderiv ℝ (fun z => coordDeriv u i z k) y
          (coordVector k)) x
        = ∑ k, fderiv ℝ (fun y => fderiv ℝ (fun z => coordDeriv u i z k) y
            (coordVector k)) x :=
      fderiv_fun_sum (fun k _ => differentiableAt_fderiv_coord _ (hcd i k) k x)
    have hfun : (fun y => ∑ k, fderiv ℝ (fun z => coordDeriv u i z k) y (coordVector k))
        = fun y => fderiv ℝ (divV u) y (coordVector i) :=
      funext (fun y => sum_mixed_coordDeriv u hu2 i y)
    calc ∑ k, fderiv ℝ (fun y => fderiv ℝ (fun z => coordDeriv u i z k) y (coordVector k))
          x (coordVector i)
        = (∑ k, fderiv ℝ (fun y => fderiv ℝ (fun z => coordDeriv u i z k) y
            (coordVector k)) x) (coordVector i) := (sum_apply Finset.univ _ _).symm
      _ = fderiv ℝ (fun y => ∑ k, fderiv ℝ (fun z => coordDeriv u i z k) y
            (coordVector k)) x (coordVector i) := by rw [hfs]
      _ = fderiv ℝ (fun y => fderiv ℝ (divV u) y (coordVector i)) x (coordVector i) := by
            rw [hfun]
  rw [hstep1, Finset.sum_comm,
    Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun k _ => hsymm i k)),
    Finset.sum_congr rfl (fun i _ => hstep2 i)]
  rfl

/-! ### 5. Общие правила дифференцирования -/

/-- Производная координаты: `(fderiv F x v)ₖ = fderiv (y ↦ F y k) x v`. -/
lemma fderiv_coord_apply' (F : X → V) (hF : DifferentiableAt ℝ F x) (k : Fin 3) (v : X) :
    (fderiv ℝ F x v) k = fderiv ℝ (fun y => F y k) x v := by
  have hfun : (fun y => F y k) = (PiLp.proj 2 (fun _ : Fin 3 => ℝ) (𝕜 := ℝ) k) ∘ F := by
    funext y
    exact (PiLp.proj_apply 2 _ k (F y)).symm
  rw [hfun, fderiv_comp x (PiLp.proj 2 (fun _ : Fin 3 => ℝ) (𝕜 := ℝ) k).differentiableAt hF,
    (PiLp.proj 2 (fun _ : Fin 3 => ℝ) (𝕜 := ℝ) k).fderiv]
  simp only [ContinuousLinearMap.comp_apply, PiLp.proj_apply]

lemma differentiableAt_gradS (s : X → ℝ) (hs : ContDiff ℝ 2 s) (x : X) :
    DifferentiableAt ℝ (gradS s) x := by
  have h : gradS s = fun y => ∑ i, (fderiv ℝ s y (coordVector i)) • coordVector i := rfl
  rw [h]
  exact DifferentiableAt.fun_sum
    (fun i _ => (differentiableAt_fderiv_coord s hs i x).smul_const _)

lemma contDiff_divV (u : X → V) (hu : ContDiff ℝ 3 u) : ContDiff ℝ 2 (divV u) := by
  have h1 : ContDiff ℝ 2 (fderiv ℝ u) := hu.fderiv_right (m := 2) (by norm_num)
  have h2 : ContDiff ℝ 2 (fun y => ∑ i, (fderiv ℝ u y (coordVector i)) i) := by
    apply ContDiff.sum
    intro i _
    have h3 : ContDiff ℝ 2 (fun y => fderiv ℝ u y (coordVector i)) :=
      h1.clm_apply contDiff_const
    have h4 : ContDiff ℝ 2 ((PiLp.proj 2 (fun _ : Fin 3 => ℝ) (𝕜 := ℝ) i) ∘
        fun y => fderiv ℝ u y (coordVector i)) :=
      (PiLp.proj 2 (fun _ : Fin 3 => ℝ) (𝕜 := ℝ) i).contDiff.comp h3
    rwa [show ((PiLp.proj 2 (fun _ : Fin 3 => ℝ) (𝕜 := ℝ) i) ∘
          fun y => fderiv ℝ u y (coordVector i))
        = fun y => (fderiv ℝ u y (coordVector i)) i from
      funext (fun y => PiLp.proj_apply 2 _ i (fderiv ℝ u y (coordVector i)))] at h4
  exact h2

lemma differentiableAt_gradDiv (u : X → V) (hu : ContDiff ℝ 3 u) (x : X) :
    DifferentiableAt ℝ (gradDiv u) x :=
  differentiableAt_gradS (divV u) (contDiff_divV u hu) x

/-- `divV (∇s) = Δs`. -/
lemma divV_gradS (s : X → ℝ) (x : X) (hs : ContDiff ℝ 2 s) :
    divV (gradS s) x = laplaceS s x := by
  simp only [divV, laplaceS]
  apply Finset.sum_congr rfl
  intro k _
  rw [fderiv_coord_apply' (gradS s) (differentiableAt_gradS s hs x) k (coordVector k)]
  rw [show (fun y => gradS s y k) = fun y => fderiv ℝ s y (coordVector k)
    from funext (fun y => gradS_apply s y k)]

/-- `divV (∇(div u)) = Δ(div u)`. -/
lemma divV_gradDiv (u : X → V) (x : X) (hu : ContDiff ℝ 3 u) :
    divV (gradDiv u) x = laplaceS (divV u) x := by
  have h : gradDiv u = gradS (divV u) := rfl
  rw [h]
  exact divV_gradS (divV u) x (contDiff_divV u hu)

/-- `divV (F + G) = divV F + divV G`. -/
lemma divV_add (F G : X → V) (x : X) (hF : DifferentiableAt ℝ F x)
    (hG : DifferentiableAt ℝ G x) :
    divV (F + G) x = divV F x + divV G x := by
  simp only [divV]
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro k _
  rw [fderiv_add hF hG]
  simp only [add_apply, WithLp.ofLp_add, Pi.add_apply]

/-- `divV (f • F) = f divV F + ∇f · F`. -/
lemma divV_smul (f : X → ℝ) (F : X → V) (x : X)
    (hf : DifferentiableAt ℝ f x) (hF : DifferentiableAt ℝ F x) :
    divV (fun y => f y • F y) x
      = f x * divV F x + ∑ k, fderiv ℝ f x (coordVector k) * F x k := by
  simp only [divV]
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro k _
  rw [fderiv_fun_smul hf hF]
  simp only [add_apply, smul_apply, ContinuousLinearMap.smulRight_apply]
  simp only [WithLp.ofLp_add, WithLp.ofLp_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul]

/-- Скалярное произведение градиента и поля: `∇γ · F`. -/
def dotGrad (γ : X → ℝ) (F : X → V) (x : X) : ℝ :=
  ∑ k, fderiv ℝ γ x (coordVector k) * F x k

/-- `Δ` аддитивен. -/
lemma laplaceS_add (γ s : X → ℝ) (x : X) (hγ : ContDiff ℝ 2 γ) (hs : ContDiff ℝ 2 s) :
    laplaceS (fun y => γ y + s y) x = laplaceS γ x + laplaceS s x := by
  simp only [laplaceS, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  have hfun : (fun y => fderiv ℝ (fun z => γ z + s z) y (coordVector i))
      = fun y => fderiv ℝ γ y (coordVector i) + fderiv ℝ s y (coordVector i) := by
    funext y
    rw [fderiv_fun_add ((hγ.differentiable (by norm_num)).differentiableAt)
      ((hs.differentiable (by norm_num)).differentiableAt)]
    rfl
  rw [hfun, fderiv_fun_add (differentiableAt_fderiv_coord γ hγ i x)
    (differentiableAt_fderiv_coord s hs i x)]
  simp only [add_apply]

/-- `Δ(c γ) = c Δγ`. -/
lemma laplaceS_const_mul (c : ℝ) (γ : X → ℝ) (x : X) (hγ : ContDiff ℝ 2 γ) :
    laplaceS (fun y => c * γ y) x = c * laplaceS γ x := by
  simp only [laplaceS]
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  have hfun : (fun y => fderiv ℝ (fun z => c * γ z) y (coordVector i))
      = fun y => c * fderiv ℝ γ y (coordVector i) := by
    funext y
    rw [fderiv_const_mul ((hγ.differentiable (by norm_num)).differentiableAt) c]
    simp only [smul_apply, smul_eq_mul]
  rw [hfun, fderiv_const_mul (differentiableAt_fderiv_coord γ hγ i x) c]
  simp only [smul_apply, smul_eq_mul]

/-- Правило произведения для скалярного лапласиана:
`Δ(γs) = γ Δs + 2 ∇γ·∇s + (Δγ) s`. -/
lemma laplaceS_mul (γ s : X → ℝ) (x : X) (hγ : ContDiff ℝ 2 γ) (hs : ContDiff ℝ 2 s) :
    laplaceS (fun y => γ y * s y) x
      = γ x * laplaceS s x
        + 2 * (∑ i, fderiv ℝ γ x (coordVector i) * fderiv ℝ s x (coordVector i))
        + laplaceS γ x * s x := by
  have hdγ : DifferentiableAt ℝ γ x := (hγ.differentiable (by norm_num)).differentiableAt
  have hds : DifferentiableAt ℝ s x := (hs.differentiable (by norm_num)).differentiableAt
  have hterm : ∀ i : Fin 3,
      fderiv ℝ (fun y => fderiv ℝ (fun z => γ z * s z) y (coordVector i)) x (coordVector i)
        = γ x * fderiv ℝ (fun y => fderiv ℝ s y (coordVector i)) x (coordVector i)
          + 2 * (fderiv ℝ γ x (coordVector i) * fderiv ℝ s x (coordVector i))
          + s x * fderiv ℝ (fun y => fderiv ℝ γ y (coordVector i)) x (coordVector i) := by
    intro i
    have hγi : DifferentiableAt ℝ (fun y => fderiv ℝ γ y (coordVector i)) x :=
      differentiableAt_fderiv_coord γ hγ i x
    have hsi : DifferentiableAt ℝ (fun y => fderiv ℝ s y (coordVector i)) x :=
      differentiableAt_fderiv_coord s hs i x
    have hfun : (fun y => fderiv ℝ (fun z => γ z * s z) y (coordVector i))
        = fun y => γ y * fderiv ℝ s y (coordVector i) + s y * fderiv ℝ γ y (coordVector i) := by
      funext y
      rw [fderiv_fun_mul ((hγ.differentiable (by norm_num)).differentiableAt)
        ((hs.differentiable (by norm_num)).differentiableAt)]
      simp only [add_apply, smul_apply, smul_eq_mul]
    rw [hfun, fderiv_fun_add (f := fun y => γ y * fderiv ℝ s y (coordVector i))
      (g := fun y => s y * fderiv ℝ γ y (coordVector i)) (hdγ.mul hsi) (hds.mul hγi)]
    simp only [add_apply]
    rw [show fderiv ℝ (fun y => γ y * fderiv ℝ s y (coordVector i)) x (coordVector i)
          = γ x * fderiv ℝ (fun y => fderiv ℝ s y (coordVector i)) x (coordVector i)
            + fderiv ℝ s x (coordVector i) * fderiv ℝ γ x (coordVector i) from ?_,
        show fderiv ℝ (fun y => s y * fderiv ℝ γ y (coordVector i)) x (coordVector i)
          = s x * fderiv ℝ (fun y => fderiv ℝ γ y (coordVector i)) x (coordVector i)
            + fderiv ℝ γ x (coordVector i) * fderiv ℝ s x (coordVector i) from ?_]
    · ring
    · have := congrArg (fun L : X →L[ℝ] ℝ => L (coordVector i)) (fderiv_fun_mul hds hγi)
      simpa [smul_eq_mul] using this
    · have := congrArg (fun L : X →L[ℝ] ℝ => L (coordVector i)) (fderiv_fun_mul hdγ hsi)
      simpa [smul_eq_mul] using this
  simp only [laplaceS]
  rw [Finset.sum_congr rfl (fun i _ => hterm i)]
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum]
  ring



/-! ### 6. Дивергенция `ε(u)∇μ` -/

lemma differentiableAt_strainGradMul (u : X → V) (mu : X → ℝ) (x : X)
    (hu : ContDiff ℝ 2 u) (hm : ContDiff ℝ 2 mu) :
    DifferentiableAt ℝ (strainGradMul u mu) x := by
  refine (differentiableAt_piLp (𝕜 := ℝ) (p := 2) (E := fun _ : Fin 3 => ℝ)
    (f := strainGradMul u mu) (y := x)).mpr ?_
  intro k
  rw [show (fun y => strainGradMul u mu y k)
      = fun y => ∑ j, fderiv ℝ mu y (coordVector j)
          * ((coordDeriv u j y k + coordDeriv u k y j) / 2) from
    funext (fun y => strainGradMul_apply u mu y k)]
  apply DifferentiableAt.fun_sum
  intro j _
  have hd2 : DifferentiableAt ℝ
      (fun y => (coordDeriv u j y k + coordDeriv u k y j) / 2) x := by
    have h : (fun y => (coordDeriv u j y k + coordDeriv u k y j) / 2)
        = fun y => (1 / 2 : ℝ) * (coordDeriv u j y k + coordDeriv u k y j) := by
      funext y; ring
    rw [h]
    exact (differentiableAt_const (c := (1 / 2 : ℝ))).mul
      ((differentiableAt_coordDeriv u hu j k x).add (differentiableAt_coordDeriv u hu k j x))
  exact (differentiableAt_fderiv_coord mu hm j x).mul hd2

/-- Разложение `divV (ε(u)∇μ)` на члены первого порядка. -/
lemma divV_strainGradMul (u : X → V) (mu : X → ℝ) (x : X)
    (hu : ContDiff ℝ 3 u) (hm : ContDiff ℝ 2 mu) :
    divV (strainGradMul u mu) x
      = (∑ k, ∑ j, fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x (coordVector k)
          * coordDeriv u j x k)
        + (1 / 2) * dotGrad mu (gradDiv u) x + (1 / 2) * dotGrad mu (laplaceV u) x := by
  have hu2 : ContDiff ℝ 2 u := hu.of_le (by norm_num)
  have hdiff : DifferentiableAt ℝ (strainGradMul u mu) x :=
    differentiableAt_strainGradMul u mu x hu2 hm
  have hk : ∀ k : Fin 3,
      (fderiv ℝ (strainGradMul u mu) x (coordVector k)) k
        = ∑ j, ((fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x (coordVector k))
              * ((coordDeriv u j x k + coordDeriv u k x j) / 2)
            + fderiv ℝ mu x (coordVector j)
              * ((fderiv ℝ (fun y => coordDeriv u j y k) x (coordVector k)
                + fderiv ℝ (fun y => coordDeriv u k y j) x (coordVector k)) / 2)) := by
    intro k
    rw [fderiv_coord_apply' (strainGradMul u mu) hdiff k (coordVector k)]
    rw [show (fun y => strainGradMul u mu y k)
        = fun y => ∑ j, fderiv ℝ mu y (coordVector j)
            * ((coordDeriv u j y k + coordDeriv u k y j) / 2) from
      funext (fun y => strainGradMul_apply u mu y k)]
    have hA : ∀ j : Fin 3, DifferentiableAt ℝ
        (fun y => (coordDeriv u j y k + coordDeriv u k y j) / 2) x := by
      intro j
      have h : (fun y => (coordDeriv u j y k + coordDeriv u k y j) / 2)
          = fun y => (1 / 2 : ℝ) * (coordDeriv u j y k + coordDeriv u k y j) := by
        funext y; ring
      rw [h]
      exact (differentiableAt_const (c := (1 / 2 : ℝ))).mul
        ((differentiableAt_coordDeriv u hu2 j k x).add
          (differentiableAt_coordDeriv u hu2 k j x))
    rw [fderiv_fun_sum (A := fun j y => fderiv ℝ mu y (coordVector j)
        * ((coordDeriv u j y k + coordDeriv u k y j) / 2))
      (fun j _ => (differentiableAt_fderiv_coord mu hm j x).mul (hA j))]
    rw [sum_apply Finset.univ _ _]
    apply Finset.sum_congr rfl
    intro j _
    rw [fderiv_fun_mul (c := fun y => fderiv ℝ mu y (coordVector j))
      (d := fun y => (coordDeriv u j y k + coordDeriv u k y j) / 2)
      (differentiableAt_fderiv_coord mu hm j x) (hA j)]
    rw [show (fun y => (coordDeriv u j y k + coordDeriv u k y j) / 2)
        = fun y => (1 / 2 : ℝ) * (coordDeriv u j y k + coordDeriv u k y j) from by
      funext y; ring]
    rw [fderiv_const_mul (a := fun y => coordDeriv u j y k + coordDeriv u k y j)
        ((differentiableAt_coordDeriv u hu2 j k x).add
        (differentiableAt_coordDeriv u hu2 k j x)) (1 / 2 : ℝ),
      fderiv_fun_add (differentiableAt_coordDeriv u hu2 j k x)
        (differentiableAt_coordDeriv u hu2 k j x)]
    simp only [add_apply, smul_apply, smul_eq_mul]
    ring
  have hDsymm : ∀ a b : Fin 3, fderiv ℝ (fun y => fderiv ℝ mu y (coordVector b)) x (coordVector a)
      = fderiv ℝ (fun y => fderiv ℝ mu y (coordVector a)) x (coordVector b) := by
    intro a b
    rw [fderiv_fderiv_scalar_apply mu hm b x (coordVector a),
      fderiv_fderiv_scalar_apply mu hm a x (coordVector b)]
    exact hm.contDiffAt.isSymmSndFDerivAt (𝕜 := ℝ) (n := 2) (by simp)
      (coordVector a) (coordVector b)
  have hswap : ∑ k, ∑ j, fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x (coordVector k)
        * coordDeriv u k x j
      = ∑ k, ∑ j, fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x (coordVector k)
        * coordDeriv u j x k := by
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro j _
    apply Finset.sum_congr rfl
    intro k _
    rw [hDsymm k j]
  have hsym : ∑ k, ∑ j, fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x (coordVector k)
        * ((coordDeriv u j x k + coordDeriv u k x j) / 2)
      = ∑ k, ∑ j, fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x (coordVector k)
        * coordDeriv u j x k := by
    have h1 : ∑ k, ∑ j, fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x (coordVector k)
          * ((coordDeriv u j x k + coordDeriv u k x j) / 2)
        = (1 / 2) * (∑ k, ∑ j, fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x
            (coordVector k) * (coordDeriv u j x k + coordDeriv u k x j)) := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro k _
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j _
      ring
    have h2 : ∑ k, ∑ j, fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x
          (coordVector k) * (coordDeriv u j x k + coordDeriv u k x j)
        = (∑ k, ∑ j, fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x
            (coordVector k) * coordDeriv u j x k)
          + (∑ k, ∑ j, fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x
            (coordVector k) * coordDeriv u k x j) := by
      rw [show ∑ k, ∑ j, fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x
            (coordVector k) * (coordDeriv u j x k + coordDeriv u k x j)
          = ∑ k, ∑ j, (fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x
              (coordVector k) * coordDeriv u j x k
            + fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x
              (coordVector k) * coordDeriv u k x j) from by
        apply Finset.sum_congr rfl
        intro k _
        apply Finset.sum_congr rfl
        intro j _
        ring]
      simp only [Finset.sum_add_distrib]
    rw [h1, h2, hswap]
    ring
  have hA : ∑ k, ∑ j, fderiv ℝ mu x (coordVector j)
        * (fderiv ℝ (fun y => coordDeriv u j y k) x (coordVector k) / 2)
      = (1 / 2) * (∑ j, fderiv ℝ mu x (coordVector j) * (gradDiv u x) j) := by
    rw [Finset.mul_sum, Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro j _
    rw [show (∑ k, fderiv ℝ mu x (coordVector j)
          * (fderiv ℝ (fun y => coordDeriv u j y k) x (coordVector k) / 2))
        = (1 / 2) * (fderiv ℝ mu x (coordVector j)
          * ∑ k, fderiv ℝ (fun y => coordDeriv u j y k) x (coordVector k)) from by
      rw [Finset.mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro k _
      ring]
    rw [show ∑ k, fderiv ℝ (fun y => coordDeriv u j y k) x (coordVector k)
        = (gradDiv u x) j from by
      rw [sum_mixed_coordDeriv u hu2 j x, ← gradDiv_apply]]
  have hB : ∑ k, ∑ j, fderiv ℝ mu x (coordVector j)
        * (fderiv ℝ (fun y => coordDeriv u k y j) x (coordVector k) / 2)
      = (1 / 2) * (∑ j, fderiv ℝ mu x (coordVector j) * (laplaceV u x) j) := by
    rw [Finset.mul_sum, Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro j _
    rw [show (∑ k, fderiv ℝ mu x (coordVector j)
          * (fderiv ℝ (fun y => coordDeriv u k y j) x (coordVector k) / 2))
        = (1 / 2) * (fderiv ℝ mu x (coordVector j)
          * ∑ k, fderiv ℝ (fun y => coordDeriv u k y j) x (coordVector k)) from by
      rw [Finset.mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro k _
      ring]
    rw [show ∑ k, fderiv ℝ (fun y => coordDeriv u k y j) x (coordVector k)
        = (laplaceV u x) j from sum_coordDeriv_laplace u hu2 j x]
  have hY : ∑ k, ∑ j, fderiv ℝ mu x (coordVector j)
        * ((fderiv ℝ (fun y => coordDeriv u j y k) x (coordVector k)
          + fderiv ℝ (fun y => coordDeriv u k y j) x (coordVector k)) / 2)
      = (1 / 2) * (∑ j, fderiv ℝ mu x (coordVector j) * (gradDiv u x) j)
        + (1 / 2) * (∑ j, fderiv ℝ mu x (coordVector j) * (laplaceV u x) j) := by
    have hsplit : ∑ k, ∑ j, fderiv ℝ mu x (coordVector j)
          * ((fderiv ℝ (fun y => coordDeriv u j y k) x (coordVector k)
            + fderiv ℝ (fun y => coordDeriv u k y j) x (coordVector k)) / 2)
        = (∑ k, ∑ j, fderiv ℝ mu x (coordVector j)
            * (fderiv ℝ (fun y => coordDeriv u j y k) x (coordVector k) / 2))
          + (∑ k, ∑ j, fderiv ℝ mu x (coordVector j)
            * (fderiv ℝ (fun y => coordDeriv u k y j) x (coordVector k) / 2)) := by
      rw [← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro k _
      rw [← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro j _
      ring
    rw [hsplit, hA, hB]
  simp only [divV, dotGrad]
  rw [Finset.sum_congr rfl (fun k _ => hk k)]
  simp only [Finset.sum_add_distrib]
  rw [hsym, hY]
  abel

/-! ### 7. Разложения `θ` и `divV (divStress)` -/

lemma contDiff_two_mul (mu : X → ℝ) {n : WithTop ℕ∞} (hm : ContDiff ℝ n mu) :
    ContDiff ℝ n (fun y => 2 * mu y) := by
  simpa [smul_eq_mul] using hm.const_smul (2 : ℝ)

lemma dotGrad_add (f g : X → ℝ) (F : X → V) (x : X)
    (hf : ContDiff ℝ 1 f) (hg : ContDiff ℝ 1 g) :
    dotGrad (fun y => f y + g y) F x = dotGrad f F x + dotGrad g F x := by
  simp only [dotGrad, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro k _
  rw [fderiv_fun_add ((hf.differentiable one_ne_zero).differentiableAt)
    ((hg.differentiable one_ne_zero).differentiableAt)]
  simp only [add_apply]
  ring

lemma dotGrad_const_mul (c : ℝ) (f : X → ℝ) (F : X → V) (x : X)
    (hf : ContDiff ℝ 1 f) :
    dotGrad (fun y => c * f y) F x = c * dotGrad f F x := by
  simp only [dotGrad, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro k _
  rw [fderiv_const_mul ((hf.differentiable one_ne_zero).differentiableAt) c]
  simp only [smul_apply, smul_eq_mul]
  ring

lemma contDiff_lamTwoMu (lam mu : X → ℝ) (hl : ContDiff ℝ 2 lam) (hm : ContDiff ℝ 2 mu) :
    ContDiff ℝ 2 (fun y => lam y + 2 * mu y) :=
  hl.add (contDiff_two_mul mu hm)

/-- `Δθ = (λ+2μ) Δ(div u) + 2 ∇(λ+2μ)·∇(div u) + (Δ(λ+2μ)) div u`. -/
lemma laplaceS_theta (lam mu : X → ℝ) (u : X → V) (x : X)
    (hl : ContDiff ℝ 2 lam) (hm : ContDiff ℝ 2 mu) (hu : ContDiff ℝ 3 u) :
    laplaceS (theta lam mu u) x
      = (lam x + 2 * mu x) * laplaceS (divV u) x
        + 2 * dotGrad (fun y => lam y + 2 * mu y) (gradDiv u) x
        + laplaceS (fun y => lam y + 2 * mu y) x * divV u x := by
  have hl2 : ContDiff ℝ 2 (fun y => lam y + 2 * mu y) := contDiff_lamTwoMu lam mu hl hm
  have htheta : theta lam mu u = fun y => (lam y + 2 * mu y) * divV u y := rfl
  rw [htheta, laplaceS_mul (fun y => lam y + 2 * mu y) (divV u) x hl2 (contDiff_divV u hu)]
  simp only [dotGrad, gradDiv_apply]

lemma laplaceS_lamTwoMu (lam mu : X → ℝ) (x : X)
    (hl : ContDiff ℝ 2 lam) (hm : ContDiff ℝ 2 mu) :
    laplaceS (fun y => lam y + 2 * mu y) x = laplaceS lam x + 2 * laplaceS mu x := by
  rw [laplaceS_add lam (fun y => 2 * mu y) x hl (contDiff_two_mul mu hm),
    laplaceS_const_mul 2 mu x hm]

lemma dotGrad_lamTwoMu (lam mu : X → ℝ) (F : X → V) (x : X)
    (hl : ContDiff ℝ 1 lam) (hm : ContDiff ℝ 1 mu) :
    dotGrad (fun y => lam y + 2 * mu y) F x = dotGrad lam F x + 2 * dotGrad mu F x := by
  rw [dotGrad_add lam (fun y => 2 * mu y) F x hl (contDiff_two_mul mu hm),
    dotGrad_const_mul 2 mu F x hm]

lemma differentiableAt_laplaceV (u : X → V) (hu : ContDiff ℝ 3 u) (x : X) :
    DifferentiableAt ℝ (laplaceV u) x := by
  have h : laplaceV u = fun y => ∑ j, (∑ i,
      fderiv ℝ (fun z => coordDeriv u i z j) y (coordVector i)) • coordVector j := rfl
  rw [h]
  apply DifferentiableAt.fun_sum
  intro j _
  apply DifferentiableAt.smul_const
  apply DifferentiableAt.fun_sum
  intro i _
  exact differentiableAt_fderiv_coord _ (contDiff_coordDeriv u hu i j) i x

/-- `divV (Δu) = Δ(div u)`. -/
lemma divV_laplaceV (u : X → V) (hu : ContDiff ℝ 3 u) (x : X) :
    divV (laplaceV u) x = laplaceS (divV u) x := by
  simp only [divV]
  rw [Finset.sum_congr rfl (fun k _ =>
    fderiv_coord_apply' (laplaceV u) (differentiableAt_laplaceV u hu x) k (coordVector k))]
  exact sum_coordDeriv_laplaceV u hu x

lemma divV_four {A B C D : X → V} {x : X}
    (hA : DifferentiableAt ℝ A x) (hB : DifferentiableAt ℝ B x)
    (hC : DifferentiableAt ℝ C x) (hD : DifferentiableAt ℝ D x) :
    divV (A + B + C + D) x = divV A x + divV B x + divV C x + divV D x := by
  rw [show A + B + C + D = (A + B + C) + D from rfl]
  rw [divV_add _ _ _ ((hA.add hB).add hC) hD, divV_add _ _ _ (hA.add hB) hC,
    divV_add _ _ _ hA hB]

/-- Дивергенция `divStress` в развёрнутой форме. -/
theorem divV_divStress_eq_raw (lam mu : X → ℝ) (u : X → V) (x : X)
    (hu : ContDiff ℝ 3 u) (hl : ContDiff ℝ 2 lam) (hm : ContDiff ℝ 2 mu) :
    divV (divStress lam mu u) x
      = mu x * laplaceS (divV u) x + dotGrad mu (laplaceV u) x
        + ((lam x + mu x) * laplaceS (divV u) x
          + dotGrad (fun y => lam y + mu y) (gradDiv u) x)
        + (divV u x * laplaceS lam x + dotGrad (divV u) (gradS lam) x)
        + 2 * divV (strainGradMul u mu) x := by
  have hu2 : ContDiff ℝ 2 u := hu.of_le (by norm_num)
  have hl1 : ContDiff ℝ 1 lam := hl.of_le (by norm_num)
  have hm1 : ContDiff ℝ 1 mu := hm.of_le (by norm_num)
  have hfun : divStress lam mu u
      = (fun y => mu y • laplaceV u y) + (fun y => (lam y + mu y) • gradDiv u y)
        + (fun y => divV u y • gradS lam y) + (fun y => (2 : ℝ) • strainGradMul u mu y) := by
    funext y
    rw [lame_divStress_expansion lam mu u y hu2 hl1 hm1]
    simp only [Pi.add_apply]
    module
  have hA : DifferentiableAt ℝ (fun y => mu y • laplaceV u y) x :=
    (hm1.differentiable one_ne_zero).differentiableAt.smul (differentiableAt_laplaceV u hu x)
  have hB : DifferentiableAt ℝ (fun y => (lam y + mu y) • gradDiv u y) x :=
    ((hl1.differentiable one_ne_zero).differentiableAt.add
      (hm1.differentiable one_ne_zero).differentiableAt).smul (differentiableAt_gradDiv u hu x)
  have hC : DifferentiableAt ℝ (fun y => divV u y • gradS lam y) x :=
    (differentiableAt_divV u hu2 x).smul (differentiableAt_gradS lam hl x)
  have hD : DifferentiableAt ℝ (fun y => (2 : ℝ) • strainGradMul u mu y) x :=
    (differentiableAt_const (c := (2 : ℝ))).smul
      (differentiableAt_strainGradMul u mu x hu2 hm)
  rw [hfun, divV_four hA hB hC hD]
  rw [divV_smul mu (laplaceV u) x (hm1.differentiable one_ne_zero).differentiableAt
      (differentiableAt_laplaceV u hu x),
    divV_smul (fun y => lam y + mu y) (gradDiv u) x
      ((hl1.differentiable one_ne_zero).differentiableAt.add
        (hm1.differentiable one_ne_zero).differentiableAt) (differentiableAt_gradDiv u hu x),
    divV_smul (divV u) (gradS lam) x (differentiableAt_divV u hu2 x) (differentiableAt_gradS lam hl x),
    divV_smul (fun _ => (2 : ℝ)) (strainGradMul u mu) x (differentiableAt_const _)
      (differentiableAt_strainGradMul u mu x hu2 hm)]
  rw [divV_laplaceV u hu x, divV_gradDiv u x hu, divV_gradS lam x hl]
  simp only [dotGrad]
  rw [show (∑ k, fderiv ℝ (fun _ : X => (2 : ℝ)) x (coordVector k)
      * strainGradMul u mu x k) = 0 from by simp]
  ring

/-- Дивергенция `divStress` через `θ = (λ+2μ) div u`: главный член `Δθ`. -/
theorem divV_divStress_eq (lam mu : X → ℝ) (u : X → V) (x : X)
    (hu : ContDiff ℝ 3 u) (hl : ContDiff ℝ 2 lam) (hm : ContDiff ℝ 2 mu) :
    divV (divStress lam mu u) x
      = laplaceS (theta lam mu u) x
        - 2 * dotGrad mu (gradDiv u) x
        - 2 * laplaceS mu x * divV u x
        + 2 * dotGrad mu (laplaceV u) x
        + 2 * (∑ k, ∑ j, fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x (coordVector k)
            * coordDeriv u j x k) := by
  have hl1 : ContDiff ℝ 1 lam := hl.of_le (by norm_num)
  have hm1 : ContDiff ℝ 1 mu := hm.of_le (by norm_num)
  rw [divV_divStress_eq_raw lam mu u x hu hl hm]
  rw [divV_strainGradMul u mu x hu hm,
    laplaceS_theta lam mu u x hl hm hu, laplaceS_lamTwoMu lam mu x hl hm,
    dotGrad_add lam mu (gradDiv u) x hl1 hm1,
    dotGrad_lamTwoMu lam mu (gradDiv u) x hl1 hm1]
  rw [show dotGrad (divV u) (gradS lam) x = dotGrad lam (gradDiv u) x from by
    simp only [dotGrad, gradDiv_apply, gradS_apply]
    apply Finset.sum_congr rfl
    intro k _
    ring]
  ring

/-- Уравнение для `u` в терминах `θ`: `∇(div u)` выражен через `∇θ`. -/
theorem laplaceV_eq_of_divStress_eq_zero_theta (lam mu : X → ℝ) (u : X → V) (x : X)
    (hu: ContDiff ℝ 2 u) (hl : ContDiff ℝ 1 lam) (hm : ContDiff ℝ 1 mu)
    (hmu : mu x ≠ 0) (ha : lamTwoMu lam mu x ≠ 0) (h : divStress lam mu u x = 0) :
    laplaceV u x
      = -((lam x + mu x) / mu x) • ((lamTwoMu lam mu x)⁻¹ • gradS (theta lam mu u) x
          - (theta lam mu u x / (lamTwoMu lam mu x) ^ 2)
            • gradS (fun y => lam y + 2 * mu y) x)
        - (divV u x / mu x) • gradS lam x
        - (2 / mu x) • strainGradMul u mu x := by
  rw [laplaceV_eq_of_divStress_eq_zero lam mu u x hu hl hm hmu h,
    gradDiv_eq_theta lam mu u x hl hm hu ha]

/-- При `divStress λ μ u = 0` главный член `Δθ` выделен; в правой части стоят
`∇(div u)` и `Δu`, которые исключаются уравнением для `u`. -/
theorem laplaceS_theta_of_divStress_eq_zero (lam mu : X → ℝ) (u : X → V) (x : X)
    (hu : ContDiff ℝ 3 u) (hl : ContDiff ℝ 2 lam) (hm : ContDiff ℝ 2 mu)
    (h : divStress lam mu u = 0) :
    laplaceS (theta lam mu u) x
      = 2 * dotGrad mu (gradDiv u) x + 2 * laplaceS mu x * divV u x
        - 2 * dotGrad mu (laplaceV u) x
        - 2 * (∑ k, ∑ j, fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x (coordVector k)
            * coordDeriv u j x k) := by
  have h0 : divV (divStress lam mu u) x = 0 := by rw [h]; simp [divV]
  have h1 := divV_divStress_eq lam mu u x hu hl hm
  rw [h0] at h1
  linarith

/-! ### 8. Линейность `dotGrad` по второму аргументу -/

lemma dotGrad_vec_add (γ : X → ℝ) (F G : X → V) (x : X) :
    dotGrad γ (fun y => F y + G y) x = dotGrad γ F x + dotGrad γ G x := by
  simp only [dotGrad, WithLp.ofLp_add, Pi.add_apply]
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro k _
  ring

lemma dotGrad_smul (γ : X → ℝ) (a : ℝ) (F : X → V) (x : X) :
    dotGrad γ (fun y => a • F y) x = a * dotGrad γ F x := by
  simp only [dotGrad, WithLp.ofLp_smul, Pi.smul_apply, smul_eq_mul]
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro k _
  ring

lemma dotGrad_sub (γ : X → ℝ) (F G : X → V) (x : X) :
    dotGrad γ (fun y => F y - G y) x = dotGrad γ F x - dotGrad γ G x := by
  have h : (fun y => F y - G y) = fun y => F y + (-1 : ℝ) • G y := by
    funext y
    rw [sub_eq_add_neg, neg_smul, one_smul]
  rw [h, dotGrad_vec_add, dotGrad_smul]
  ring

/-- `dotGrad` зависит от второго аргумента только через его значение в точке. -/
lemma dotGrad_apply_eq (γ : X → ℝ) (F G : X → V) (x : X) (h : F x = G x) :
    dotGrad γ F x = dotGrad γ G x := by
  simp only [dotGrad, h]

/-- `dotGrad` от постоянной векторной функции `a • w - b • z`. -/
lemma dotGrad_const_sub_mul (γ : X → ℝ) (a b : ℝ) (W Z : V) (x : X) :
    dotGrad γ (fun _ => a • W - b • Z) x = a * dotGrad γ (fun _ => W) x
      - b * dotGrad γ (fun _ => Z) x := by
  simp only [dotGrad, WithLp.ofLp_sub, WithLp.ofLp_smul, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  have h : (∑ k, fderiv ℝ γ x (coordVector k) * (a * W.ofLp k - b * Z.ofLp k))
      = ∑ k, (a * (fderiv ℝ γ x (coordVector k) * W.ofLp k)
          - b * (fderiv ℝ γ x (coordVector k) * Z.ofLp k)) := by
    apply Finset.sum_congr rfl
    intro k _
    ring
  rw [h, Finset.sum_sub_distrib, Finset.mul_sum, Finset.mul_sum]

/-- `dotGrad` от постоянной векторной функции `a • w`. -/
lemma dotGrad_const_smul (γ : X → ℝ) (a : ℝ) (W : V) (x : X) :
    dotGrad γ (fun _ => a • W) x = a * dotGrad γ (fun _ => W) x := by
  have h : (fun _ => a • W : X → V) = fun y => a • (fun _ => W) y := rfl
  rw [h, dotGrad_smul]

/-! ### 9. Замыкание уравнения для `θ`: исключение `Δu` и `∇(div u)` -/

/-- Сокращение дробей: `2/(λ+2μ) + 2(λ+μ)/(μ(λ+2μ)) = 2/μ`. -/
lemma two_div_lamTwoMu_add (a b : ℝ) (hb : b ≠ 0) (ha : a + 2 * b ≠ 0) :
    2 / (a + 2 * b) + 2 * (a + b) / (b * (a + 2 * b)) = 2 / b := by
  field_simp
  ring

/-- Коэффициент `c₀(x)` замкнутого уравнения для `θ` (зависит только от `λ, μ`). -/
def c0 (lam mu : X → ℝ) (x : X) : ℝ :=
  2 * laplaceS mu x / lamTwoMu lam mu x
    - 2 * dotGrad mu (gradS (lamTwoMu lam mu)) x / (mu x * lamTwoMu lam mu x)

/-- Первый порядок `B₁(x, u)` замкнутого уравнения для `θ`. -/
def B1 (lam mu : X → ℝ) (u : X → V) (x : X) : ℝ :=
  (2 / mu x) * divV u x * dotGrad mu (gradS lam) x
    + (4 / mu x) * dotGrad mu (strainGradMul u mu) x
    - 2 * (∑ k, ∑ j, fderiv ℝ (fun y => fderiv ℝ mu y (coordVector j)) x (coordVector k)
        * coordDeriv u j x k)

/-- Калиброванная дивергенция `θ̃ = θ/μ = (λ/μ + 2) div u`. -/
def thetaTilde (lam mu : X → ℝ) (u : X → V) (x : X) : ℝ := theta lam mu u x / mu x

lemma thetaTilde_eq (lam mu : X → ℝ) (u : X → V) (x : X) (hmu : mu x ≠ 0) :
    thetaTilde lam mu u x = (lam x / mu x + 2) * divV u x := by
  rw [thetaTilde, theta_apply]
  field_simp

/-- Замкнутое уравнение для `θ`: после подстановки уравнения для `u` в `Δθ`
исчезают `Δu` и `∇(div u)`; остаются `(2/μ) ∇μ·∇θ`, коэффициент `c₀(x) θ`
и член `B₁(x, u)` только с первыми производными `u`. -/
theorem laplaceS_theta_closed (lam mu : X → ℝ) (u : X → V) (x : X)
    (hu : ContDiff ℝ 3 u) (hl : ContDiff ℝ 2 lam) (hm : ContDiff ℝ 2 mu)
    (hmu : mu x ≠ 0) (ha : lamTwoMu lam mu x ≠ 0) (h : divStress lam mu u = 0) :
    laplaceS (theta lam mu u) x
      = (2 / mu x) * dotGrad mu (gradS (theta lam mu u)) x
        + c0 lam mu x * theta lam mu u x
        + B1 lam mu u x := by
  have hu2 : ContDiff ℝ 2 u := hu.of_le (by norm_num)
  have hl1 : ContDiff ℝ 1 lam := hl.of_le (by norm_num)
  have hm1 : ContDiff ℝ 1 mu := hm.of_le (by norm_num)
  rw [laplaceS_theta_of_divStress_eq_zero lam mu u x hu hl hm h]
  have hG1 : dotGrad mu (gradDiv u) x
      = dotGrad mu (fun _ => (lamTwoMu lam mu x)⁻¹ • gradS (theta lam mu u) x
          - (theta lam mu u x / (lamTwoMu lam mu x) ^ 2)
            • gradS (fun y => lam y + 2 * mu y) x) x :=
    dotGrad_apply_eq mu _ _ x (gradDiv_eq_theta lam mu u x hl1 hm1 hu2 ha)
  have hV1 : dotGrad mu (laplaceV u) x
      = dotGrad mu (fun _ => -((lam x + mu x) / mu x)
          • ((lamTwoMu lam mu x)⁻¹ • gradS (theta lam mu u) x
            - (theta lam mu u x / (lamTwoMu lam mu x) ^ 2)
              • gradS (fun y => lam y + 2 * mu y) x)
          - (divV u x / mu x) • gradS lam x
          - (2 / mu x) • strainGradMul u mu x) x :=
    dotGrad_apply_eq mu _ _ x
      (laplaceV_eq_of_divStress_eq_zero_theta lam mu u x hu2 hl1 hm1 hmu ha
        (by simpa using congrFun h x))
  rw [hG1, dotGrad_const_sub_mul]
  rw [hV1, dotGrad_sub, dotGrad_sub, dotGrad_const_smul, dotGrad_const_sub_mul,
    dotGrad_const_smul, dotGrad_const_smul]
  rw [show dotGrad mu (fun _ => gradS (theta lam mu u) x) x
        = dotGrad mu (gradS (theta lam mu u)) x from dotGrad_apply_eq mu _ _ x rfl,
    show dotGrad mu (fun _ => gradS (fun y => lam y + 2 * mu y) x) x
        = dotGrad mu (gradS (fun y => lam y + 2 * mu y)) x from dotGrad_apply_eq mu _ _ x rfl,
    show dotGrad mu (fun _ => gradS lam x) x = dotGrad mu (gradS lam) x from
      dotGrad_apply_eq mu _ _ x rfl,
    show dotGrad mu (fun _ => strainGradMul u mu x) x
        = dotGrad mu (strainGradMul u mu) x from dotGrad_apply_eq mu _ _ x rfl]
  simp only [c0, B1]
  rw [divV_eq_theta_div lam mu u x (by simpa [lamTwoMu] using ha)]
  field_simp [hmu, ha]
  ring

/-- Скалярное калибровочное тождество второго порядка: для `θ = μ θ̃` слагаемые
с `∇θ̃` в `Δθ - (2/μ) ∇μ·∇θ` тождественно сокращаются. -/
theorem gauge_second_order_cancellation (mu f : X → ℝ) (x : X)
    (hf : ContDiff ℝ 2 f) (hm : ContDiff ℝ 2 mu) (hmu : mu x ≠ 0) :
    laplaceS (fun y => mu y * f y) x
      - (2 / mu x) * dotGrad mu (gradS (fun y => mu y * f y)) x
    = mu x * laplaceS f x
      + (laplaceS mu x - (2 / mu x) * dotGrad mu (gradS mu) x) * f x := by
  have hΔ : laplaceS (fun y => mu y * f y) x
      = mu x * laplaceS f x + 2 * dotGrad mu (gradS f) x + laplaceS mu x * f x := by
    rw [laplaceS_mul mu f x hm hf]
    simp only [dotGrad, gradS_apply]
  have hG : gradS (fun y => mu y * f y) x = f x • gradS mu x + mu x • gradS f x := by
    apply withLp_ext_coord
    intro k
    simp only [WithLp.ofLp_add, WithLp.ofLp_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    rw [gradS_apply, gradS_apply, gradS_apply]
    rw [fderiv_fun_mul (hm.differentiable (by norm_num : (2 : WithTop ℕ∞) ≠ 0)).differentiableAt
      (hf.differentiable (by norm_num : (2 : WithTop ℕ∞) ≠ 0)).differentiableAt]
    simp only [add_apply, smul_apply, smul_eq_mul]
    ring
  have hdot : dotGrad mu (gradS (fun y => mu y * f y)) x
      = f x * dotGrad mu (gradS mu) x + mu x * dotGrad mu (gradS f) x := by
    simp only [dotGrad]
    rw [hG]
    simp only [WithLp.ofLp_add, WithLp.ofLp_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    have h : (∑ k, fderiv ℝ mu x (coordVector k)
        * (f x * gradS mu x k + mu x * gradS f x k))
        = ∑ k, (f x * (fderiv ℝ mu x (coordVector k) * gradS mu x k)
            + mu x * (fderiv ℝ mu x (coordVector k) * gradS f x k)) := by
      apply Finset.sum_congr rfl
      intro k _
      ring
    rw [h, Finset.sum_add_distrib, Finset.mul_sum, Finset.mul_sum]
  rw [hΔ, hdot]
  field_simp [hmu]
  ring

/-- Калибровка Накамуры--Ульмана для `θ̃ = θ/μ`: все члены с `∇θ̃` исчезают. -/
theorem nakamura_uhlmann_theta_tilde_cancellation (lam mu : X → ℝ) (u : X → V) (x : X)
    (hf : ContDiff ℝ 2 (thetaTilde lam mu u)) (hm : ContDiff ℝ 2 mu) (hmu : mu x ≠ 0) :
    laplaceS (fun y => mu y * thetaTilde lam mu u y) x
      - (2 / mu x) * dotGrad mu (gradS (fun y => mu y * thetaTilde lam mu u y)) x
    = mu x * laplaceS (thetaTilde lam mu u) x
      + (laplaceS mu x - (2 / mu x) * dotGrad mu (gradS mu) x) * thetaTilde lam mu u x :=
  gauge_second_order_cancellation mu (thetaTilde lam mu u) x hf hm hmu

end

end Tev.L01.Continuum.Calderon
