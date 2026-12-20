import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.ComplexAlessandrini
import tev.L01_Continuum.Calderon.CGO_Estimates
import tev.L01_Continuum.Calderon.LameOperatorIdentities
import tev.L01_Continuum.Calderon.LameSystemReduction
import tev.L01_Continuum.Calderon.LameVectorGauge

/-!
# Шаг 4D-2c: замкнутая система `(v, θ̃)` и точные CGO-волны постоянного фона

Этот файл сшивает две калибровочные редукции Накамуры -- Ульмана:

* `LameSystemReduction.lean` — скалярную редукцию для `θ̃ = θ/μ`, где `θ = (λ+2μ) div u`;
* `LameVectorGauge.lean` — векторную калибровку `v = μ^{1/2} u`.

## Часть 1: Замкнутая система для `(v, θ̃)`

При `divStress λ μ u = 0`, `u = μ^{-1/2} v`, `μ > 0`:

* `lame_v_equation_coupled`:
  `Δv + ∇(v·∇ln μ) + ((λ+μ)/(μ^{1/2}(λ+2μ))) ∇(μ θ̃) + Q_v = 0`,
  где `Q_v` — остаток 0-го порядка по `(v, θ̃)` (без вторых производных
  от `v` и без производных от `θ̃`);
* `lame_thetaTilde_equation_coupled`:
  `μ Δθ̃ + q₀ θ̃ = B₁(λ, μ, μ^{-1/2} v)`, без `∇θ̃`.

## Часть 2: Точные комплексные CGO-волны постоянного фона

Для постоянных `K₀ G₀` (`λ₀ = K₀ - 2G₀/3`, `μ₀ = G₀`) и изотропного `ζ`
(`ζ·ζ = 0`):

* `expCGO ζ x = exp(∑ᵢ ζᵢ xᵢ)` — комплексная экспонента;
* `constant_lame_transverse_cgo`: поперечная волна `u = expCGO ζ · a` при
  `a·ζ = 0` удовлетворяет `divStress λ₀ μ₀ = 0` для вещественной и мнимой
  частей и даёт `WeakSolutionC Ω K₀ G₀`;
* `constant_lame_papkovich_cgo`: продольная волна Папковича -- Нейбера
  `u = (a + (b·x) ζ) expCGO ζ` при калибровке
  `2μ₀ (b·ζ) + (λ₀+μ₀)(a·ζ + b·ζ) = 0` удовлетворяет `divStress = 0`,
  даёт `WeakSolutionC` и имеет комплексную дивергенцию
  `(2μ₀/(λ₀+3μ₀)) (a·ζ) expCGO ζ`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.style.setOption false
set_option linter.style.multiGoal false
set_option maxHeartbeats 4000000

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter
open Tev.L01.ElasticityBoundary
open scoped BigOperators Topology

/-! ### Часть 1: Замкнутая система для `(v, θ̃)` -/

/-- `B₁` после подстановки `u = μ^{-1/2} v`: зависит только от `v`, `λ`, `μ`. -/
def B1Sub (lam mu : X → ℝ) (v : X → V) (x : X) : ℝ :=
  B1 lam mu (fun y => muInvSqrt mu y • v y) x

/-- Коэффициент `q₀(x)` замкнутого уравнения для `θ̃`: `q₀ = Δμ - (2/μ)∇μ·∇μ - μ c₀`. -/
def q0 (lam mu : X → ℝ) (x : X) : ℝ :=
  laplaceS mu x - (2 / mu x) * dotGrad mu (gradS mu) x - c0 lam mu x * mu x

/-- Остаток 0-го порядка `Q_v` уравнения для `v`: содержит `v` и `θ̃` без
производных, а также `μ`, `λ` и их производные до второго порядка. -/
def Qv (lam mu : X → ℝ) (v : X → V) (th : X → ℝ) (x : X) : V :=
  muInvSqrt mu x • Q0 mu v x
    - ∑ j, v x j • gradS (fun y => fderiv ℝ (fun z => Real.log (mu z)) y (coordVector j)) x
    - ((lam x + mu x) * mu x ^ (1 / 2 : ℝ) * th x / (lam x + 2 * mu x) ^ 2)
        • gradS (fun y => lam y + 2 * mu y) x
    + (mu x ^ (1 / 2 : ℝ) * th x / (lam x + 2 * mu x)) • gradS lam x

lemma gradS_const (c : ℝ) (x : X) : gradS (fun _ => c) x = 0 := by
  apply withLp_ext_coord
  intro k
  rw [gradS_apply]
  simp

lemma strainGradMul_const (u : X → V) (c : ℝ) (x : X) :
    strainGradMul u (fun _ => c) x = 0 := by
  rw [strainGradMul]
  simp

/-- При постоянных коэффициентах `divStress` сводится к `μ Δu + (λ+μ) ∇(div u)`. -/
theorem divStress_const_eq (lam mu : ℝ) (u : X → V) (x : X) (hu : ContDiff ℝ 2 u) :
    divStress (fun _ => lam) (fun _ => mu) u x
      = mu • laplaceV u x + (lam + mu) • gradDiv u x := by
  rw [lame_divStress_expansion (fun _ => lam) (fun _ => mu) u x hu contDiff_const contDiff_const,
    gradS_const, strainGradMul_const]
  simp

/-- `μ^{-1/2} · μ^{1/2} = 1` при `μ > 0`. -/
lemma muInvSqrt_mul_rpow_half (mu : X → ℝ) (x : X) (h : 0 < mu x) :
    muInvSqrt mu x * mu x ^ (1 / 2 : ℝ) = 1 := by
  rw [muInvSqrt, ← Real.rpow_add h]
  norm_num

/-- `θ = μ θ̃` поточечно при `μ ≠ 0`. -/
lemma theta_eq_mu_mul_thetaTilde (lam mu : X → ℝ) (u : X → V) (hmu : ∀ y, mu y ≠ 0) :
    theta lam mu u = fun y => mu y * thetaTilde lam mu u y := by
  funext y
  rw [thetaTilde, theta_apply]
  field_simp [hmu y]

/-- Производная `ln μ`: `∇(ln μ) = μ^{-1} ∇μ`. -/
lemma fderiv_log_mu_coord (mu : X → ℝ) (hm : ContDiff ℝ 1 mu) (hmu : ∀ y, 0 < mu y)
    (x : X) (j : Fin 3) :
    fderiv ℝ (fun z => Real.log (mu z)) x (coordVector j)
      = (mu x)⁻¹ * fderiv ℝ mu x (coordVector j) := by
  have hd : DifferentiableAt ℝ mu x := (hm.differentiable one_ne_zero).differentiableAt
  have h := (Real.hasDerivAt_log (ne_of_gt (hmu x))).hasFDerivAt.comp x hd.hasFDerivAt
  have h' : ((mu x)⁻¹ • fderiv ℝ mu x : X →L[ℝ] ℝ)
      = (ContinuousLinearMap.toSpanSingleton ℝ (mu x)⁻¹).comp (fderiv ℝ mu x) := by
    ext w
    simp [ContinuousLinearMap.toSpanSingleton_apply, smul_apply, smul_eq_mul]
    ring
  have h2 : HasFDerivAt (fun z => Real.log (mu z)) ((mu x)⁻¹ • fderiv ℝ mu x) x := by
    rw [h']
    exact h
  have := congrArg (fun L : X →L[ℝ] ℝ => L (coordVector j)) h2.fderiv
  simpa [smul_apply, smul_eq_mul] using this

/-- Разложение векторного поля `∑ᵢ (∑ⱼ ∂ⱼμ ∂ᵢvⱼ) eᵢ`:
`μ ∇(v·∇ln μ) - μ ∑ⱼ vⱼ ∇(∂ⱼ ln μ)`. -/
lemma sum_grad_mu_eq (mu : X → ℝ) (v : X → V) (x : X) (hm : ContDiff ℝ 2 mu)
    (hmu : ∀ y, 0 < mu y) (hv : ContDiff ℝ 1 v) :
    (∑ i, (∑ j, fderiv ℝ mu x (coordVector j) * coordDeriv v i x j) • coordVector i)
      = mu x • gradS (fun y => dotGrad (fun z => Real.log (mu z)) v y) x
        - mu x • ∑ j, v x j
            • gradS (fun y => fderiv ℝ (fun z => Real.log (mu z)) y (coordVector j)) x := by
  have hlog : ContDiff ℝ 2 (fun z => Real.log (mu z)) :=
    hm.log (fun y => ne_of_gt (hmu y))
  have hln : ∀ j : Fin 3, fderiv ℝ mu x (coordVector j)
      = mu x * fderiv ℝ (fun z => Real.log (mu z)) x (coordVector j) := by
    intro j
    rw [fderiv_log_mu_coord mu (hm.of_le (by norm_num)) hmu x j]
    field_simp [ne_of_gt (hmu x)]
  apply withLp_ext_coord
  intro i
  rw [sum_smul_coordVector_apply]
  simp only [WithLp.ofLp_sub, WithLp.ofLp_sum, Finset.sum_apply, Pi.sub_apply,
    PiLp.smul_apply, smul_eq_mul, gradS_apply]
  calc ∑ j, fderiv ℝ mu x (coordVector j) * (coordDeriv v i x).ofLp j
      = ∑ j, (mu x * fderiv ℝ (fun z => Real.log (mu z)) x (coordVector j))
          * (coordDeriv v i x).ofLp j := by
        apply Finset.sum_congr rfl
        intro j _
        rw [hln j]
    _ = mu x * ∑ j, fderiv ℝ (fun z => Real.log (mu z)) x (coordVector j)
          * (coordDeriv v i x).ofLp j := by
        rw [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro j _
        ring
    _ = mu x * fderiv ℝ (fun y => dotGrad (fun z => Real.log (mu z)) v y) x (coordVector i)
        - mu x * ∑ c, (v x).ofLp c
            * (fderiv ℝ (fun y => (fderiv ℝ (fun z => Real.log (mu z)) y) (coordVector c)) x)
              (coordVector i) := by
        rw [grad_dotGrad_decomposition (fun z => Real.log (mu z)) v x i hlog hv,
          Finset.mul_sum, mul_add, Finset.mul_sum, Finset.mul_sum]
        have hcomm : ∑ j, mu x * ((fderiv ℝ (fun y => (fderiv ℝ (fun z => Real.log (mu z)) y)
              (coordVector j)) x) (coordVector i) * (v x).ofLp j)
            = ∑ j, mu x * ((v x).ofLp j
              * (fderiv ℝ (fun y => (fderiv ℝ (fun z => Real.log (mu z)) y) (coordVector j)) x)
                (coordVector i)) := by
          apply Finset.sum_congr rfl
          intro j _
          ring
        rw [hcomm, Finset.mul_sum]
        ring

/-- Замкнутое уравнение для `θ̃`: без `∇θ̃`. -/
theorem lame_thetaTilde_equation_coupled (lam mu : X → ℝ) (v : X → V) (x : X)
    (hv : ContDiff ℝ 3 v) (hl : ContDiff ℝ 2 lam) (hm : ContDiff ℝ 3 mu)
    (hmu : ∀ x, 0 < mu x) (ha : lam x + 2 * mu x ≠ 0)
    (h : divStress lam mu (fun y => muInvSqrt mu y • v y) = 0) :
    mu x * laplaceS (thetaTilde lam mu (fun z => muInvSqrt mu z • v z)) x
      + q0 lam mu x * thetaTilde lam mu (fun z => muInvSqrt mu z • v z) x
      = B1Sub lam mu v x := by
  have hm2 : ContDiff ℝ 2 mu := hm.of_le (by norm_num)
  have hmv : ∀ y, mu y ≠ 0 := fun y => ne_of_gt (hmu y)
  have hmx : mu x ≠ 0 := hmv x
  have hu3 : ContDiff ℝ 3 (fun y => muInvSqrt mu y • v y) :=
    (hm.rpow_const_of_ne (fun y => hmv y)).smul hv
  have htheta2 : ContDiff ℝ 2 (theta lam mu (fun z => muInvSqrt mu z • v z)) :=
    (contDiff_lamTwoMu lam mu hl hm2).mul (contDiff_divV _ hu3)
  have hf : ContDiff ℝ 2 (thetaTilde lam mu (fun z => muInvSqrt mu z • v z)) :=
    htheta2.div hm2 hmv
  have hclosed := laplaceS_theta_closed lam mu (fun z => muInvSqrt mu z • v z) x
    hu3 hl hm2 hmx ha h
  have hcancel := nakamura_uhlmann_theta_tilde_cancellation lam mu
    (fun z => muInvSqrt mu z • v z) x hf hm2 hmx
  rw [theta_eq_mu_mul_thetaTilde lam mu (fun z => muInvSqrt mu z • v z) hmv] at hclosed
  rw [hclosed] at hcancel
  rw [B1Sub, q0]
  linear_combination -hcancel

/-- Уравнение для `v` в замкнутой системе `(v, θ̃)`: главная часть
`Δv + ∇(v·∇ln μ)`, связь с `θ̃` через `∇(μ θ̃)` и остаток `Q_v` 0-го порядка. -/
theorem lame_v_equation_coupled (lam mu : X → ℝ) (v : X → V) (x : X)
    (hv : ContDiff ℝ 3 v) (hl : ContDiff ℝ 2 lam) (hm : ContDiff ℝ 3 mu)
    (hmu : ∀ x, 0 < mu x) (ha : lam x + 2 * mu x ≠ 0)
    (h : divStress lam mu (fun y => muInvSqrt mu y • v y) = 0) :
    laplaceV v x
      + gradS (fun y => dotGrad (fun z => Real.log (mu z)) v y) x
      + ((lam x + mu x) / (mu x ^ (1 / 2 : ℝ) * (lam x + 2 * mu x)))
        • gradS (fun y => mu y * thetaTilde lam mu (fun z => muInvSqrt mu z • v z) y) x
      + Qv lam mu v (thetaTilde lam mu (fun z => muInvSqrt mu z • v z)) x = 0 := by
  have hm2 : ContDiff ℝ 2 mu := hm.of_le (by norm_num)
  have hm1 : ContDiff ℝ 1 mu := hm.of_le (by norm_num)
  have hl1 : ContDiff ℝ 1 lam := hl.of_le (by norm_num)
  have hv2 : ContDiff ℝ 2 v := hv.of_le (by norm_num)
  have hmv : ∀ y, mu y ≠ 0 := fun y => ne_of_gt (hmu y)
  have hmx : mu x ≠ 0 := hmv x
  have hu2 : ContDiff ℝ 2 (fun y => muInvSqrt mu y • v y) :=
    ((hm.rpow_const_of_ne (fun y => hmv y)).of_le (by norm_num)).smul hv2
  -- разложение Ламэ в точке x
  have h0 : mu x • laplaceV (fun y => muInvSqrt mu y • v y) x
      + (lam x + mu x) • gradDiv (fun y => muInvSqrt mu y • v y) x
      + divV (fun y => muInvSqrt mu y • v y) x • gradS lam x
      + (2 : ℝ) • strainGradMul (fun y => muInvSqrt mu y • v y) mu x = 0 := by
    have hh := lame_divStress_expansion lam mu (fun y => muInvSqrt mu y • v y) x hu2 hl1 hm1
    rw [show divStress lam mu (fun y => muInvSqrt mu y • v y) x = 0 from congrFun h x] at hh
    have h2 : (2 : ℝ) • strainGradMul (fun y => muInvSqrt mu y • v y) mu x
        = 2 • strainGradMul (fun y => muInvSqrt mu y • v y) mu x := by
      rw [show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, Nat.cast_smul_eq_nsmul]
    rw [h2]
    exact hh.symm
  -- векторная калибровка Накамуры -- Ульмана
  have hg := nakamura_uhlmann_vector_gauge_cancellation mu v x hm2 hmu hv2
  -- совместное уравнение
  have hcomb : (mu x ^ (1 / 2 : ℝ) • laplaceV v x
      + muInvSqrt mu x
        • (∑ i, (∑ j, fderiv ℝ mu x (coordVector j) * coordDeriv v i x j) • coordVector i)
      + Q0 mu v x)
      + ((lam x + mu x) • gradDiv (fun y => muInvSqrt mu y • v y) x
        + divV (fun y => muInvSqrt mu y • v y) x • gradS lam x) = 0 := by
    have h0' : (mu x • laplaceV (fun y => muInvSqrt mu y • v y) x
        + (2 : ℝ) • strainGradMul (fun y => muInvSqrt mu y • v y) mu x)
        + ((lam x + mu x) • gradDiv (fun y => muInvSqrt mu y • v y) x
          + divV (fun y => muInvSqrt mu y • v y) x • gradS lam x) = 0 := by
      have hgoal : (mu x • laplaceV (fun y => muInvSqrt mu y • v y) x
          + (2 : ℝ) • strainGradMul (fun y => muInvSqrt mu y • v y) mu x)
          + ((lam x + mu x) • gradDiv (fun y => muInvSqrt mu y • v y) x
            + divV (fun y => muInvSqrt mu y • v y) x • gradS lam x)
          = mu x • laplaceV (fun y => muInvSqrt mu y • v y) x
            + (lam x + mu x) • gradDiv (fun y => muInvSqrt mu y • v y) x
            + divV (fun y => muInvSqrt mu y • v y) x • gradS lam x
            + (2 : ℝ) • strainGradMul (fun y => muInvSqrt mu y • v y) mu x := by abel
      rw [hgoal]
      exact h0
    have hstep := congrArg (fun w : V => w + ((lam x + mu x)
      • gradDiv (fun y => muInvSqrt mu y • v y) x
      + divV (fun y => muInvSqrt mu y • v y) x • gradS lam x)) hg
    exact hstep.symm.trans h0'
  have hthetafun : (fun y => mu y
      * thetaTilde lam mu (fun z => muInvSqrt mu z • v z) y)
      = theta lam mu (fun z => muInvSqrt mu z • v z) :=
    (theta_eq_mu_mul_thetaTilde lam mu (fun z => muInvSqrt mu z • v z) hmv).symm
  -- ключевое алгебраическое тождество
  have hkey : mu x ^ (1 / 2 : ℝ) • (laplaceV v x
      + gradS (fun y => dotGrad (fun z => Real.log (mu z)) v y) x
      + ((lam x + mu x) / (mu x ^ (1 / 2 : ℝ) * (lam x + 2 * mu x)))
        • gradS (fun y => mu y * thetaTilde lam mu (fun z => muInvSqrt mu z • v z) y) x
      + Qv lam mu v (thetaTilde lam mu (fun z => muInvSqrt mu z • v z)) x)
      = (mu x ^ (1 / 2 : ℝ) • laplaceV v x
        + muInvSqrt mu x
          • (∑ i, (∑ j, fderiv ℝ mu x (coordVector j) * coordDeriv v i x j) • coordVector i)
        + Q0 mu v x)
        + ((lam x + mu x) • gradDiv (fun y => muInvSqrt mu y • v y) x
          + divV (fun y => muInvSqrt mu y • v y) x • gradS lam x) := by
    rw [Qv,
      sum_grad_mu_eq mu v x hm2 hmu (hv.of_le (by norm_num)),
      gradDiv_eq_theta lam mu (fun y => muInvSqrt mu y • v y) x hl1 hm1 hu2 ha,
      divV_eq_theta_div lam mu (fun y => muInvSqrt mu y • v y) x ha,
      ← hthetafun]
    have ht_eq : muInvSqrt mu x = (mu x ^ (1 / 2 : ℝ))⁻¹ := by
      rw [muInvSqrt]
      exact Real.rpow_neg (le_of_lt (hmu x)) (1 / 2)
    have hsq : mu x ^ (1 / 2 : ℝ) * mu x ^ (1 / 2 : ℝ) = mu x := by
      rw [← Real.rpow_add (hmu x)]
      norm_num
    have hs : mu x ^ (1 / 2 : ℝ) ≠ 0 := ne_of_gt (Real.rpow_pos_of_pos (hmu x) _)
    rw [ht_eq]
    apply withLp_ext_coord
    intro k
    simp only [WithLp.ofLp_add, WithLp.ofLp_sub, WithLp.ofLp_sum, Finset.sum_apply,
      Pi.add_apply, Pi.sub_apply, PiLp.smul_apply, smul_eq_mul, gradS_apply]
    have ha1 : lam x + mu x * 2 ≠ 0 := by
      rw [show lam x + mu x * 2 = lam x + 2 * mu x by ring]
      exact ha
    have ha2 : mu x * 4 * (lam x + mu x) + lam x ^ 2 ≠ 0 := by
      have hsq2 : mu x * 4 * (lam x + mu x) + lam x ^ 2 = (lam x + 2 * mu x) ^ 2 := by
        ring
      rw [hsq2]
      exact pow_ne_zero 2 ha
    have hs3 : (mu x ^ (1 / 2 : ℝ)) ^ 3 = mu x * mu x ^ (1 / 2 : ℝ) := by
      rw [show (3 : ℕ) = 2 + 1 by norm_num, pow_add, pow_one, sq, hsq]
    field_simp [hmx, ha1, ha2, hs]
    ring_nf
    rw [show (mu x ^ (1 / 2 : ℝ)) ^ 2 = mu x by rw [sq]; exact hsq, hs3]
    field_simp [hmx]
    ring
  have hmain : mu x ^ (1 / 2 : ℝ) • (laplaceV v x
      + gradS (fun y => dotGrad (fun z => Real.log (mu z)) v y) x
      + ((lam x + mu x) / (mu x ^ (1 / 2 : ℝ) * (lam x + 2 * mu x)))
        • gradS (fun y => mu y * thetaTilde lam mu (fun z => muInvSqrt mu z • v z) y) x
      + Qv lam mu v (thetaTilde lam mu (fun z => muInvSqrt mu z • v z)) x) = 0 := by
    rw [hkey, hcomb]
  have h := congrArg (fun w : V => (mu x ^ (1 / 2 : ℝ))⁻¹ • w) hmain
  rw [smul_smul, inv_mul_cancel₀ (ne_of_gt (Real.rpow_pos_of_pos (hmu x) _)), one_smul,
    smul_zero] at h
  exact h

/-! ### Часть 2: Точные комплексные CGO-волны постоянного фона -/

/-- Комплексная скалярная CGO-экспонента `exp(ζ·x)` на вещественных координатах. -/
def expCGO (ζ : C3) (x : X) : ℂ :=
  Complex.exp (∑ i : Fin 3, ζ i * (x i : ℂ))

/-- Линейная форма `x ↦ ζ·x` как непрерывное `ℝ`-линейное отображение в `ℂ`. -/
def cgoCLM (ζ : C3) : X →L[ℝ] ℂ :=
  ∑ i, ζ i • (Complex.ofRealCLM.comp (projX i))

lemma cgoCLM_apply (ζ : C3) (x : X) :
    cgoCLM ζ x = ∑ i : Fin 3, ζ i * (x i : ℂ) := by
  simp only [cgoCLM, sum_apply, smul_apply, ContinuousLinearMap.comp_apply,
    Complex.ofRealCLM_apply, projX, PiLp.proj_apply, smul_eq_mul]

lemma cgoCLM_coord (ζ : C3) (j : Fin 3) : cgoCLM ζ (coordVector j) = ζ j := by
  rw [cgoCLM_apply, Finset.sum_eq_single j]
  · norm_num [coordVector_apply]
  · intro b _ hb
    norm_num [coordVector_apply, hb, Ne.symm hb]
  · intro hj
    exact absurd (Finset.mem_univ j) hj

lemma hasFDerivAt_cgoCLM (ζ : C3) (x : X) : HasFDerivAt (cgoCLM ζ) (cgoCLM ζ) x :=
  (cgoCLM ζ).hasFDerivAt

lemma hasFDerivAt_expCGO (ζ : C3) (x : X) :
    HasFDerivAt (expCGO ζ) ((expCGO ζ x) • cgoCLM ζ) x := by
  have h1 : HasFDerivAt (fun y => ∑ i : Fin 3, ζ i * (y i : ℂ)) (cgoCLM ζ) x := by
    have h2 := hasFDerivAt_cgoCLM ζ x
    convert h2 using 1
    funext y
    exact (cgoCLM_apply ζ y).symm
  have hExp : HasFDerivAt Complex.exp
      ((Complex.exp (cgoCLM ζ x)) • (1 : ℂ →L[ℝ] ℂ)) (cgoCLM ζ x) :=
    (Complex.hasStrictFDerivAt_exp_real (cgoCLM ζ x)).hasFDerivAt
  have h3 := hExp.comp x h1
  have h4 : ((Complex.exp (cgoCLM ζ x)) • (1 : ℂ →L[ℝ] ℂ)).comp (cgoCLM ζ)
      = (expCGO ζ x) • cgoCLM ζ := by
    ext w
    simp [expCGO, cgoCLM_apply, ContinuousLinearMap.comp_apply]
  rwa [h4] at h3

lemma fderiv_expCGO (ζ : C3) (x : X) :
    fderiv ℝ (expCGO ζ) x = (expCGO ζ x) • cgoCLM ζ :=
  (hasFDerivAt_expCGO ζ x).fderiv

lemma fderiv_expCGO_coord (ζ : C3) (x : X) (j : Fin 3) :
    fderiv ℝ (expCGO ζ) x (coordVector j) = expCGO ζ x * ζ j := by
  rw [fderiv_expCGO]
  simp only [smul_apply, smul_eq_mul, cgoCLM_apply]
  rw [Finset.sum_eq_single j]
  · simp [coordVector_apply, mul_comm]
  · intro b _ hb
    simp [coordVector_apply, hb]
  · intro hj
    exact absurd (Finset.mem_univ j) hj

lemma fderiv_expCGO_coord2 (ζ : C3) (x : X) (j k : Fin 3) :
    fderiv ℝ (fun y => fderiv ℝ (expCGO ζ) y (coordVector j)) x (coordVector k)
      = expCGO ζ x * ζ j * ζ k := by
  have hfun : (fun y => fderiv ℝ (expCGO ζ) y (coordVector j))
      = fun y => expCGO ζ y * ζ j := by
    funext y
    rw [fderiv_expCGO_coord]
  rw [hfun, show (fun y => expCGO ζ y * ζ j) = fun y => ζ j * expCGO ζ y from by
    funext y; ring]
  rw [fderiv_const_mul ((hasFDerivAt_expCGO ζ x).differentiableAt)]
  simp only [smul_apply, smul_eq_mul, fderiv_expCGO_coord]
  ring

lemma contDiff_expCGO (ζ : C3) : ContDiff ℝ (⊤ : ℕ∞) (expCGO ζ) := by
  have hlin : ContDiff ℝ (⊤ : ℕ∞) (fun x : X => ∑ i : Fin 3, ζ i * (x i : ℂ)) := by
    apply ContDiff.sum
    intro i _
    exact contDiff_const.mul (Complex.ofRealCLM.contDiff.comp (projX i).contDiff)
  exact Complex.contDiff_exp.comp hlin

/-- Вещественная реализация комплексного векторного поля через `ℝ`-линейное
отображение `φ : ℂ → ℝ` (например, `re` или `im`). -/
def toField (φ : ℂ →L[ℝ] ℝ) (u : X → Fin 3 → ℂ) : X → V :=
  fun x => WithLp.toLp 2 (fun k => φ (u x k))

@[simp] lemma toField_apply (φ : ℂ →L[ℝ] ℝ) (u : X → Fin 3 → ℂ) (x : X) (k : Fin 3) :
    toField φ u x k = φ (u x k) := rfl

lemma contDiff_toField (φ : ℂ →L[ℝ] ℝ) (u : X → Fin 3 → ℂ) (hu : ContDiff ℝ (⊤ : ℕ∞) u) :
    ContDiff ℝ (⊤ : ℕ∞) (toField φ u) := by
  apply contDiff_piLp' (p := 2)
  intro k
  exact φ.contDiff.comp ((contDiff_pi.mp hu) k)

/-- Комплексная дивергенция векторного поля. -/
def divVC (u : X → Fin 3 → ℂ) (x : X) : ℂ :=
  ∑ i, fderiv ℝ u x (coordVector i) i

/-- Комплексный `∇(div)` векторного поля. -/
def gradDivC (u : X → Fin 3 → ℂ) (x : X) : Fin 3 → ℂ :=
  fun k => fderiv ℝ (divVC u) x (coordVector k)

/-- Комплексный лапласиан векторного поля. -/
def laplaceVC (u : X → Fin 3 → ℂ) (x : X) : Fin 3 → ℂ :=
  fun k => ∑ i, fderiv ℝ (fun y => fderiv ℝ u y (coordVector i) k) x (coordVector i)

lemma fderiv_coordC (g : X → Fin 3 → ℂ) (x : X) (hd : DifferentiableAt ℝ g x)
    (k : Fin 3) (w : X) :
    fderiv ℝ (fun y => g y k) x w = fderiv ℝ g x w k := by
  rw [fderiv_apply hd k]
  exact (ContinuousLinearMap.proj_apply (R := ℝ) k (fderiv ℝ g x w)).symm

lemma fderiv_coordV_apply (F : X → V) (hF : ∀ y, DifferentiableAt ℝ F y)
    (k : Fin 3) (x w : X) :
    (fderiv ℝ F x w) k = fderiv ℝ (fun y => F y k) x w := by
  rw [fderiv_coord F hF k x]
  exact (PiLp.proj_apply (𝕜 := ℝ) 2 (fun _ : Fin 3 => ℝ) k (fderiv ℝ F x w)).symm

lemma fderiv_clm_apply (φ : ℂ →L[ℝ] ℝ) (g : X → ℂ) (x : X)
    (hd : DifferentiableAt ℝ g x) (w : X) :
    fderiv ℝ (fun y => φ (g y)) x w = φ (fderiv ℝ g x w) := by
  have h : HasFDerivAt (fun y => φ (g y)) (φ.comp (fderiv ℝ g x)) x :=
    φ.hasFDerivAt.comp x hd.hasFDerivAt
  have := congrArg (fun L : X →L[ℝ] ℝ => L w) h.fderiv
  simpa using this

lemma coordDeriv_toField (φ : ℂ →L[ℝ] ℝ) (u : X → Fin 3 → ℂ) (x : X)
    (hu : ContDiff ℝ (⊤ : ℕ∞) u) (i : Fin 3) :
    coordDeriv (toField φ u) i x
      = WithLp.toLp 2 (fun k => φ (fderiv ℝ u x (coordVector i) k)) := by
  have hF : ∀ y, DifferentiableAt ℝ (toField φ u) y := fun y =>
    ((contDiff_toField φ u hu).differentiable (by simp)).differentiableAt
  have hd : DifferentiableAt ℝ u x := (hu.differentiable (by simp)).differentiableAt
  apply withLp_ext_coord
  intro k
  rw [coordDeriv, fderiv_coordV_apply _ hF k x (coordVector i)]
  have hfun : (fun y => toField φ u y k) = fun y => φ (u y k) := by
    funext y
    rfl
  rw [hfun, fderiv_clm_apply φ (fun y => u y k) x (differentiableAt_pi.mp hd k) (coordVector i)]
  rw [fderiv_coordC u x hd k (coordVector i)]

lemma projX_apply_eq (k : Fin 3) (v : V) : projX k v = v k :=
  PiLp.proj_apply (𝕜 := ℝ) 2 (fun _ : Fin 3 => ℝ) k v

lemma divV_toField (φ : ℂ →L[ℝ] ℝ) (u : X → Fin 3 → ℂ) (x : X)
    (hu : ContDiff ℝ (⊤ : ℕ∞) u) :
    divV (toField φ u) x = φ (divVC u x) := by
  simp only [divV]
  rw [show (∑ i, (fderiv ℝ (toField φ u) x (coordVector i)) i)
      = ∑ i, φ (fderiv ℝ u x (coordVector i) i) from by
    apply Finset.sum_congr rfl
    intro i _
    rw [show fderiv ℝ (toField φ u) x (coordVector i) = coordDeriv (toField φ u) i x from rfl,
      coordDeriv_toField φ u x hu i]]
  rw [divVC, ← map_sum φ]

lemma gradDiv_toField (φ : ℂ →L[ℝ] ℝ) (u : X → Fin 3 → ℂ) (x : X)
    (hu : ContDiff ℝ (⊤ : ℕ∞) u) :
    gradDiv (toField φ u) x = WithLp.toLp 2 (fun k => φ (gradDivC u x k)) := by
  have hd : DifferentiableAt ℝ (divVC u) x := by
    apply DifferentiableAt.fun_sum
    intro i _
    have hcd : ContDiff ℝ (⊤ : ℕ∞) (fun y => (fderiv ℝ u y) (coordVector i)) :=
      (hu.fderiv_right (m := (⊤ : ℕ∞)) (by simp)).clm_apply (contDiff_const (c := coordVector i))
    have hcd' : ContDiff ℝ (⊤ : ℕ∞) (fun y => (fderiv ℝ u y) (coordVector i) i) :=
      (contDiff_pi.mp hcd) i
    exact (hcd'.differentiable (by simp)).differentiableAt
  apply withLp_ext_coord
  intro k
  rw [gradDiv_apply]
  have hfun : divV (toField φ u) = fun y => φ (divVC u y) := by
    funext y
    rw [divV_toField φ u y hu]
  rw [hfun, fderiv_clm_apply φ _ x hd (coordVector k)]
  rfl

lemma laplaceV_toField (φ : ℂ →L[ℝ] ℝ) (u : X → Fin 3 → ℂ) (x : X)
    (hu : ContDiff ℝ (⊤ : ℕ∞) u) :
    laplaceV (toField φ u) x = WithLp.toLp 2 (fun k => φ (laplaceVC u x k)) := by
  apply withLp_ext_coord
  intro k
  rw [laplaceV_apply]
  simp only [laplaceVC]
  rw [show (∑ i, fderiv ℝ (fun y => (coordDeriv (toField φ u) i y).ofLp k) x (coordVector i))
      = ∑ i, φ (fderiv ℝ (fun y => (fderiv ℝ u y) (coordVector i) k) x (coordVector i)) from by
    apply Finset.sum_congr rfl
    intro i _
    have hcd : ContDiff ℝ (⊤ : ℕ∞) (fun y => fderiv ℝ u y (coordVector i) k) :=
      (contDiff_pi.mp ((hu.fderiv_right (m := (⊤ : ℕ∞)) (by simp)).clm_apply
        (contDiff_const (c := coordVector i)))) k
    have hdterm : DifferentiableAt ℝ (fun y => fderiv ℝ u y (coordVector i) k) x :=
      (hcd.differentiable (by simp)).differentiableAt
    rw [show (fun y => (coordDeriv (toField φ u) i y).ofLp k)
        = fun y => φ (fderiv ℝ u y (coordVector i) k) from by
      funext y
      rw [coordDeriv_toField φ u y hu]]
    rw [fderiv_clm_apply φ (fun y => fderiv ℝ u y (coordVector i) k) x hdterm (coordVector i)]]
  rw [← map_sum φ]

lemma divStress_const_toField (lam mu : ℝ) (φ : ℂ →L[ℝ] ℝ) (u : X → Fin 3 → ℂ) (x : X)
    (hu : ContDiff ℝ (⊤ : ℕ∞) u) :
    divStress (fun _ => lam) (fun _ => mu) (toField φ u) x
      = WithLp.toLp 2 (fun k =>
          φ (mu * laplaceVC u x k + ((lam + mu : ℝ) : ℂ) * gradDivC u x k)) := by
  rw [divStress_const_eq lam mu (toField φ u) x ((contDiff_toField φ u hu).of_le (by norm_num))]
  apply withLp_ext_coord
  intro k
  simp only [WithLp.ofLp_add, Pi.add_apply]
  rw [laplaceV_toField φ u x hu, gradDiv_toField φ u x hu]
  simp only [PiLp.smul_apply, smul_eq_mul]
  rw [map_add]
  have hsmul : ∀ (r : ℝ) (z : ℂ), φ ((r : ℂ) * z) = r * φ z := by
    intro r z
    rw [← Complex.real_smul]
    rw [map_smul]
    rfl
  rw [hsmul, hsmul]

/-! ### MemLp гладких полей на ограниченной области -/

lemma memLp_of_contDiff_domain {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {Ω : Set X} (hΩ : Domain Ω) {f : X → E} (hf : ContDiff ℝ (⊤ : ℕ∞) f) :
    MemLp f 2 (volume.restrict Ω) := by
  have : IsFiniteMeasure (volume.restrict Ω) :=
    isFiniteMeasure_restrict.mpr (ne_of_lt (Bornology.IsBounded.measure_lt_top hΩ.2.2.1))
  obtain ⟨R, hR⟩ := hΩ.2.2.1.subset_closedBall (0 : X)
  obtain ⟨C, hC⟩ := (isCompact_closedBall (0 : X) R).exists_bound_of_continuousOn
    hf.continuous.continuousOn
  refine MemLp.of_bound hf.continuous.aestronglyMeasurable C ?_
  filter_upwards [ae_restrict_mem hΩ.1.measurableSet] with y hy
  exact hC y (hR hy)

lemma contDiff_coordDeriv_of_contDiff (f : X → V) (hf : ContDiff ℝ (⊤ : ℕ∞) f)
    (i : Fin 3) : ContDiff ℝ (⊤ : ℕ∞) (coordDeriv f i) := by
  have h1 : ContDiff ℝ (⊤ : ℕ∞) (fderiv ℝ f) :=
    hf.fderiv_right (m := (⊤ : ℕ∞)) (by simp)
  exact h1.clm_apply contDiff_const

/-- Элемент `H¹(Ω)` из гладкого поля с `L²`-оценками поля и его координатных производных. -/
def toH1 (Ω : Set X) (f : X → V) (hf : MemLp f 2 (volume.restrict Ω))
    (hd : ∀ i, MemLp (coordDeriv f i) 2 (volume.restrict Ω))
    (hf_cd : ContDiff ℝ (⊤ : ℕ∞) f) : H1 Ω :=
  ⟨⟨hf.toLp f, fun i => (hd i).toLp (coordDeriv f i)⟩,
    subset_closure ⟨f, hf, hd, hf_cd, rfl, rfl⟩⟩

/-! ### Поперечная CGO-волна -/

/-- Комплексное векторное поле поперечной CGO-волны `expCGO ζ · a`. -/
def transverseC (ζ a : C3) (x : X) : Fin 3 → ℂ := fun i => expCGO ζ x * a i

/-- Комплексное векторное поле CGO-волны Папковича -- Нейбера
`(a + (b·x) ζ) expCGO ζ`. -/
def papkovichC (ζ a b : C3) (x : X) : Fin 3 → ℂ :=
  fun i => (a i + (∑ j, b j * (x j : ℂ)) * ζ i) * expCGO ζ x

lemma contDiff_transverseC (ζ a : C3) : ContDiff ℝ (⊤ : ℕ∞) (transverseC ζ a) := by
  apply contDiff_pi.mpr
  intro i
  exact (contDiff_expCGO ζ).mul contDiff_const

lemma contDiff_papkovichC (ζ a b : C3) : ContDiff ℝ (⊤ : ℕ∞) (papkovichC ζ a b) := by
  apply contDiff_pi.mpr
  intro i
  apply ContDiff.mul _ (contDiff_expCGO ζ)
  apply ContDiff.add contDiff_const
  apply ContDiff.mul _ contDiff_const
  apply ContDiff.sum
  intro j _
  exact contDiff_const.mul (Complex.ofRealCLM.contDiff.comp (projX j).contDiff)

lemma fderiv_transverseC (ζ a : C3) (x : X) (i j : Fin 3) :
    fderiv ℝ (fun y => transverseC ζ a y i) x (coordVector j)
      = expCGO ζ x * ζ j * a i := by
  have hfun : (fun y => transverseC ζ a y i) = fun y => a i * expCGO ζ y := by
    funext y
    show expCGO ζ y * a i = a i * expCGO ζ y
    ring
  rw [hfun, fderiv_const_mul ((hasFDerivAt_expCGO ζ x).differentiableAt)]
  simp only [smul_apply, smul_eq_mul, fderiv_expCGO_coord]
  ring

lemma fderiv2_transverseC (ζ a : C3) (x : X) (i j k : Fin 3) :
    fderiv ℝ (fun y => fderiv ℝ (fun z => transverseC ζ a z i) y (coordVector j))
        x (coordVector k)
      = expCGO ζ x * ζ k * ζ j * a i := by
  have hfun : (fun y => fderiv ℝ (fun z => transverseC ζ a z i) y (coordVector j))
      = fun y => (ζ j * a i) * expCGO ζ y := by
    funext y
    rw [fderiv_transverseC]
    ring
  rw [hfun, fderiv_const_mul ((hasFDerivAt_expCGO ζ x).differentiableAt)]
  simp only [smul_apply, smul_eq_mul, fderiv_expCGO_coord]
  ring

lemma divVC_transverseC (ζ a : C3) (x : X) :
    divVC (transverseC ζ a) x = expCGO ζ x * cgoDot ζ a := by
  simp only [divVC, cgoDot]
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [← fderiv_coordC (transverseC ζ a) x
    ((contDiff_transverseC ζ a).differentiable (by simp)).differentiableAt i (coordVector i),
    fderiv_transverseC]
  ring

lemma laplaceVC_transverseC (ζ a : C3) (x : X) :
    laplaceVC (transverseC ζ a) x
      = fun k => expCGO ζ x * (∑ i, ζ i ^ 2) * a k := by
  funext k
  simp only [laplaceVC]
  rw [show (∑ i, fderiv ℝ (fun y => fderiv ℝ (transverseC ζ a) y (coordVector i) k) x
        (coordVector i))
      = ∑ i, fderiv ℝ (fun y => fderiv ℝ (fun z => transverseC ζ a z k) y
        (coordVector i)) x (coordVector i) from by
    apply Finset.sum_congr rfl
    intro i _
    rw [show (fun y => fderiv ℝ (transverseC ζ a) y (coordVector i) k)
        = fun y => fderiv ℝ (fun z => transverseC ζ a z k) y (coordVector i) from by
      funext y
      exact (fderiv_coordC (transverseC ζ a) y
        ((contDiff_transverseC ζ a).differentiable (by simp)).differentiableAt k (coordVector i)).symm]]
  rw [show (∑ i, fderiv ℝ (fun y => fderiv ℝ (fun z => transverseC ζ a z k) y
        (coordVector i)) x (coordVector i))
      = ∑ i, expCGO ζ x * ζ i * ζ i * a k from by
    apply Finset.sum_congr rfl
    intro i _
    rw [fderiv2_transverseC]]
  rw [show (∑ i, expCGO ζ x * ζ i * ζ i * a k)
      = expCGO ζ x * (∑ i, ζ i ^ 2) * a k from by
    rw [Finset.mul_sum, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro i _
    rw [sq]
    ring]

lemma gradDivC_transverseC (ζ a : C3) (x : X) :
    gradDivC (transverseC ζ a) x = fun k => expCGO ζ x * ζ k * cgoDot ζ a := by
  funext k
  simp only [gradDivC]
  have hfun : divVC (transverseC ζ a) = fun y => cgoDot ζ a * expCGO ζ y := by
    funext y
    rw [divVC_transverseC]
    ring
  rw [hfun, fderiv_const_mul ((hasFDerivAt_expCGO ζ x).differentiableAt)]
  simp only [smul_apply, smul_eq_mul, fderiv_expCGO_coord]
  ring

lemma cgoDot_comm (ζ a : C3) : cgoDot ζ a = cgoDot a ζ := by
  simp only [cgoDot]
  apply Finset.sum_congr rfl
  intro i _
  ring

lemma divStress_transverseC (lam mu : ℝ) (ζ a : C3) (x : X) (hζ : IsotropicCGO ζ)
    (ha : cgoDot a ζ = 0) :
    divStress (fun _ => lam) (fun _ => mu) (toField Complex.reCLM (transverseC ζ a)) x = 0
      ∧ divStress (fun _ => lam) (fun _ => mu) (toField Complex.imCLM (transverseC ζ a)) x = 0 := by
  have hu := contDiff_transverseC ζ a
  have hdot : cgoDot ζ a = 0 := by rw [cgoDot_comm]; exact ha
  constructor
  · rw [divStress_const_toField lam mu Complex.reCLM (transverseC ζ a) x hu]
    apply withLp_ext_coord
    intro k
    rw [laplaceVC_transverseC, gradDivC_transverseC, hζ.1, hdot]
    simp
  · rw [divStress_const_toField lam mu Complex.imCLM (transverseC ζ a) x hu]
    apply withLp_ext_coord
    intro k
    rw [laplaceVC_transverseC, gradDivC_transverseC, hζ.1, hdot]
    simp

lemma divVC_transverseC_eq_zero (ζ a : C3) (x : X) (_hζ : IsotropicCGO ζ)
    (ha : cgoDot a ζ = 0) : divVC (transverseC ζ a) x = 0 := by
  rw [divVC_transverseC, cgoDot_comm, ha, mul_zero]

/-! ### CGO-волна Папковича -- Нейбера -/

/-- Линейная фаза `b·x` волны Папковича -- Нейбера. -/
def pnPhase (b : C3) (x : X) : ℂ := ∑ j, b j * (x j : ℂ)

lemma pnPhase_eq (b : C3) (x : X) : pnPhase b x = cgoCLM b x :=
  (cgoCLM_apply b x).symm

lemma fderiv_pnPhase (b : C3) (x : X) : fderiv ℝ (pnPhase b) x = cgoCLM b := by
  rw [show pnPhase b = cgoCLM b from funext (fun y => pnPhase_eq b y)]
  exact (cgoCLM b).hasFDerivAt.fderiv

lemma differentiableAt_pnPhase (b : C3) (x : X) : DifferentiableAt ℝ (pnPhase b) x := by
  rw [show pnPhase b = cgoCLM b from funext (fun y => pnPhase_eq b y)]
  exact (cgoCLM b).differentiableAt

lemma contDiff_pnPhase (b : C3) : ContDiff ℝ (⊤ : ℕ∞) (pnPhase b) := by
  rw [show pnPhase b = cgoCLM b from funext (fun y => pnPhase_eq b y)]
  exact (cgoCLM b).contDiff

lemma fderiv_pnSum (b : C3) (c d : ℂ) (x : X) :
    fderiv ℝ (fun y => c + d * pnPhase b y) x = d • cgoCLM b := by
  have h1 : DifferentiableAt ℝ (fun y => d * pnPhase b y) x :=
    (differentiableAt_const _).mul (differentiableAt_pnPhase b x)
  have hfun : (fun y => c + d * pnPhase b y)
      = (fun _ => c) + (fun y => d * pnPhase b y) := rfl
  rw [hfun, fderiv_add (differentiableAt_const _) h1]
  have h2 : fderiv ℝ (fun y => d * pnPhase b y) x = d • cgoCLM b := by
    rw [fderiv_const_mul (differentiableAt_pnPhase b x), fderiv_pnPhase]
  have h3 : fderiv ℝ (fun _ : X => c) x = 0 := by
    simp
  rw [h3, h2, zero_add]

lemma fderiv_papkovichC (ζ a b : C3) (x : X) (i j : Fin 3) :
    fderiv ℝ (fun y => papkovichC ζ a b y i) x (coordVector j)
      = expCGO ζ x * (b j * ζ i) + (a i + pnPhase b x * ζ i) * (expCGO ζ x * ζ j) := by
  have hfun : (fun y => papkovichC ζ a b y i)
      = fun y => (a i + pnPhase b y * ζ i) * expCGO ζ y := rfl
  rw [hfun]
  rw [show (fun y => (a i + pnPhase b y * ζ i) * expCGO ζ y)
      = fun y => (a i + ζ i * pnPhase b y) * expCGO ζ y from by
    funext y
    ring]
  have hfun2 : (fun y => (a i + ζ i * pnPhase b y) * expCGO ζ y)
      = (fun y => a i + ζ i * pnPhase b y) * expCGO ζ := rfl
  rw [hfun2, fderiv_mul]
  · rw [fderiv_pnSum]
    simp only [add_apply, smul_apply, smul_eq_mul, cgoCLM_coord,
      fderiv_expCGO_coord]
    ring
  · exact (differentiableAt_const _).add
      ((differentiableAt_const _).mul (differentiableAt_pnPhase b x))
  · exact (hasFDerivAt_expCGO ζ x).differentiableAt


lemma fderiv_papkovichC_coord (ζ a b : C3) (x : X) (i j : Fin 3) :
    (fderiv ℝ (papkovichC ζ a b) x (coordVector j)) i
      = expCGO ζ x * (b j * ζ i) + (a i + pnPhase b x * ζ i) * (expCGO ζ x * ζ j) := by
  rw [← fderiv_coordC (papkovichC ζ a b) x
    ((contDiff_papkovichC ζ a b).differentiable (by simp)).differentiableAt i (coordVector j)]
  exact fderiv_papkovichC ζ a b x i j

/-! ### Лапласиан, дивергенция и `divStress` поля Папковича -- Нейбера -/

lemma fderiv_exp_mul_const (ζ : C3) (c : ℂ) (x : X) (k : Fin 3) :
    fderiv ℝ (fun y => expCGO ζ y * c) x (coordVector k) = expCGO ζ x * ζ k * c := by
  rw [show (fun y => expCGO ζ y * c) = fun y => c * expCGO ζ y from by
    funext y
    ring]
  rw [fderiv_const_mul ((hasFDerivAt_expCGO ζ x).differentiableAt)]
  simp only [smul_apply, smul_eq_mul, fderiv_expCGO_coord]
  ring

lemma fderiv2_diag_papkovichC (ζ a b : C3) (x : X) (i k : Fin 3) :
    fderiv ℝ (fun y => fderiv ℝ (fun z => papkovichC ζ a b z k) y (coordVector i))
        x (coordVector i)
      = 2 * (b i * ζ k * ζ i) * expCGO ζ x
        + (a k + pnPhase b x * ζ k) * (ζ i ^ 2) * expCGO ζ x := by
  have hfun : (fun y => fderiv ℝ (fun z => papkovichC ζ a b z k) y (coordVector i))
      = fun y => expCGO ζ y * (b i * ζ k)
        + (a k + pnPhase b y * ζ k) * (expCGO ζ y * ζ i) := by
    funext y
    rw [fderiv_papkovichC]
  rw [hfun]
  have hA : fderiv ℝ (fun y => expCGO ζ y * (b i * ζ k)) x (coordVector i)
      = expCGO ζ x * ζ i * (b i * ζ k) := fderiv_exp_mul_const ζ _ x i
  have hderivB : fderiv ℝ ((fun _ : X => a k) + (fun _ : X => ζ k) * pnPhase b) x
      = ζ k • cgoCLM b := by
    rw [fderiv_add (differentiableAt_const _)
        ((differentiableAt_const _).mul (differentiableAt_pnPhase b x))]
    rw [show ((fun _ : X => ζ k) * pnPhase b) = fun y => ζ k * pnPhase b y from rfl,
      fderiv_const_mul (differentiableAt_pnPhase b x), fderiv_pnPhase]
    have h0 : fderiv ℝ (fun x : X => a k) x = 0 := by
      simp
    rw [h0, zero_add]
  have hB : fderiv ℝ (fun y => (a k + pnPhase b y * ζ k) * (expCGO ζ y * ζ i))
        x (coordVector i)
      = ζ i * ((a k + pnPhase b x * ζ k) * (expCGO ζ x * ζ i)
          + expCGO ζ x * (ζ k * b i)) := by
    have hp : (fun y => (a k + pnPhase b y * ζ k) * (expCGO ζ y * ζ i))
        = (fun y : X => (fun _ : X => a k) y + ((fun _ : X => ζ k) * pnPhase b) y)
          * (fun y : X => ζ i * expCGO ζ y) := by
      funext y
      simp only [Pi.mul_apply]
      ring
    rw [hp, fderiv_mul]
    · simp only [add_apply, smul_apply, smul_eq_mul]
      rw [fderiv_const_mul ((hasFDerivAt_expCGO ζ x).differentiableAt)]
      rw [show (fun y => (fun x : X => a k) y + ((fun x : X => ζ k) * pnPhase b) y)
          = (fun _ : X => a k) + (fun _ : X => ζ k) * pnPhase b from rfl, hderivB]
      simp only [smul_apply, smul_eq_mul, fderiv_expCGO_coord, cgoCLM_coord,
        Pi.mul_apply]
      ring
    · exact (differentiableAt_const _).add
        ((differentiableAt_const _).mul (differentiableAt_pnPhase b x))
    · exact (differentiableAt_const _).mul (hasFDerivAt_expCGO ζ x).differentiableAt
  have hsplit : (fun y => expCGO ζ y * (b i * ζ k)
        + (a k + pnPhase b y * ζ k) * (expCGO ζ y * ζ i))
      = (fun y => expCGO ζ y * (b i * ζ k))
        + (fun y => (a k + pnPhase b y * ζ k) * (expCGO ζ y * ζ i)) := rfl
  rw [hsplit, fderiv_add]
  · simp only [add_apply]
    rw [hA, hB]
    ring
  · exact (hasFDerivAt_expCGO ζ x).differentiableAt.mul (differentiableAt_const _)
  · exact ((differentiableAt_const _).add
      ((differentiableAt_pnPhase b x).mul (differentiableAt_const _))).mul
      ((hasFDerivAt_expCGO ζ x).differentiableAt.mul (differentiableAt_const _))

lemma laplaceVC_papkovichC (ζ a b : C3) (x : X) (hζ : IsotropicCGO ζ) :
    laplaceVC (papkovichC ζ a b) x
      = fun k => 2 * (cgoDot b ζ) * ζ k * expCGO ζ x := by
  funext k
  simp only [laplaceVC]
  rw [show (∑ i, fderiv ℝ (fun y => fderiv ℝ (papkovichC ζ a b) y (coordVector i) k) x
        (coordVector i))
      = ∑ i, fderiv ℝ (fun y => fderiv ℝ (fun z => papkovichC ζ a b z k) y
        (coordVector i)) x (coordVector i) from by
    apply Finset.sum_congr rfl
    intro i _
    rw [show (fun y => fderiv ℝ (papkovichC ζ a b) y (coordVector i) k)
        = fun y => fderiv ℝ (fun z => papkovichC ζ a b z k) y (coordVector i) from by
      funext y
      exact (fderiv_coordC (papkovichC ζ a b) y
        ((contDiff_papkovichC ζ a b).differentiable (by simp)).differentiableAt k
        (coordVector i)).symm]]
  rw [show (∑ i, fderiv ℝ (fun y => fderiv ℝ (fun z => papkovichC ζ a b z k) y
        (coordVector i)) x (coordVector i))
      = ∑ i, (2 * (b i * ζ k * ζ i) * expCGO ζ x
        + (a k + pnPhase b x * ζ k) * (ζ i ^ 2) * expCGO ζ x) from by
    apply Finset.sum_congr rfl
    intro i _
    rw [fderiv2_diag_papkovichC]]
  rw [Finset.sum_add_distrib]
  rw [show (∑ i, 2 * (b i * ζ k * ζ i) * expCGO ζ x)
      = 2 * ζ k * expCGO ζ x * (∑ i, b i * ζ i) from by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring]
  rw [show (∑ i, (a k + pnPhase b x * ζ k) * (ζ i ^ 2) * expCGO ζ x)
      = (a k + pnPhase b x * ζ k) * expCGO ζ x * (∑ i, ζ i ^ 2) from by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [sq]
    ring]
  rw [hζ.1]
  simp only [cgoDot]
  ring

lemma divVC_papkovichC (ζ a b : C3) (x : X) :
    divVC (papkovichC ζ a b) x = expCGO ζ x
      * (cgoDot b ζ + cgoDot a ζ + pnPhase b x * (∑ i, ζ i ^ 2)) := by
  simp only [divVC]
  rw [show (∑ i, fderiv ℝ (papkovichC ζ a b) x (coordVector i) i)
      = ∑ i, (expCGO ζ x * (b i * ζ i)
        + (a i + pnPhase b x * ζ i) * (expCGO ζ x * ζ i)) from by
    apply Finset.sum_congr rfl
    intro i _
    rw [fderiv_papkovichC_coord]]
  rw [Finset.sum_add_distrib]
  have h1 : (∑ i, expCGO ζ x * (b i * ζ i)) = expCGO ζ x * cgoDot b ζ := by
    rw [cgoDot, Finset.mul_sum]
  have h2 : (∑ i, (a i + pnPhase b x * ζ i) * (expCGO ζ x * ζ i))
      = expCGO ζ x * cgoDot a ζ + expCGO ζ x * (pnPhase b x * ∑ i, ζ i ^ 2) := by
    rw [show (∑ i, (a i + pnPhase b x * ζ i) * (expCGO ζ x * ζ i))
        = ∑ i, (expCGO ζ x * (a i * ζ i)
          + (expCGO ζ x * pnPhase b x) * (ζ i * ζ i)) from by
      apply Finset.sum_congr rfl
      intro i _
      ring]
    rw [Finset.sum_add_distrib, cgoDot, Finset.mul_sum]
    rw [show (∑ i, (expCGO ζ x * pnPhase b x) * (ζ i * ζ i))
        = ∑ i, (expCGO ζ x * pnPhase b x) * ζ i ^ 2 from by
      apply Finset.sum_congr rfl
      intro i _
      rw [sq]]
    rw [show expCGO ζ x * (pnPhase b x * ∑ i, ζ i ^ 2)
        = ∑ i, (expCGO ζ x * pnPhase b x) * ζ i ^ 2 from by
      rw [Finset.mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      ring]
  rw [h1, h2]
  ring

lemma gradDivC_papkovichC (ζ a b : C3) (x : X) (hζ : IsotropicCGO ζ) :
    gradDivC (papkovichC ζ a b) x
      = fun k => ζ k * expCGO ζ x * (cgoDot b ζ + cgoDot a ζ) := by
  funext k
  simp only [gradDivC]
  have hfun : divVC (papkovichC ζ a b)
      = fun y => (cgoDot b ζ + cgoDot a ζ) * expCGO ζ y := by
    funext y
    rw [divVC_papkovichC, hζ.1, mul_zero, add_zero]
    ring
  rw [hfun, fderiv_const_mul ((hasFDerivAt_expCGO ζ x).differentiableAt)]
  simp only [smul_apply, smul_eq_mul, fderiv_expCGO_coord]
  ring

lemma divStress_papkovichC (lam mu : ℝ) (ζ a b : C3) (x : X) (hζ : IsotropicCGO ζ)
    (hcal : 2 * (mu : ℂ) * cgoDot b ζ
      + ((lam + mu : ℝ) : ℂ) * (cgoDot a ζ + cgoDot b ζ) = 0) :
    divStress (fun _ => lam) (fun _ => mu) (toField Complex.reCLM (papkovichC ζ a b)) x = 0
      ∧ divStress (fun _ => lam) (fun _ => mu)
        (toField Complex.imCLM (papkovichC ζ a b)) x = 0 := by
  have hu := contDiff_papkovichC ζ a b
  have hk : ∀ k : Fin 3, mu * laplaceVC (papkovichC ζ a b) x k
      + ((lam + mu : ℝ) : ℂ) * gradDivC (papkovichC ζ a b) x k = 0 := by
    intro k
    rw [laplaceVC_papkovichC ζ a b x hζ, gradDivC_papkovichC ζ a b x hζ]
    linear_combination (ζ k * expCGO ζ x) * hcal
  constructor
  · rw [divStress_const_toField lam mu Complex.reCLM (papkovichC ζ a b) x hu]
    apply withLp_ext_coord
    intro k
    rw [WithLp.ofLp_toLp, hk k]
    simp
  · rw [divStress_const_toField lam mu Complex.imCLM (papkovichC ζ a b) x hu]
    apply withLp_ext_coord
    intro k
    rw [WithLp.ofLp_toLp, hk k]
    simp

lemma divVC_papkovichC_eq (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0) (ζ a b : C3)
    (hζ : IsotropicCGO ζ)
    (hcal : 2 * (G0 : ℂ) * cgoDot b ζ
      + (((K0 - 2 * G0 / 3) + G0 : ℝ) : ℂ) * (cgoDot a ζ + cgoDot b ζ) = 0)
    (x : X) :
    divVC (papkovichC ζ a b) x
      = (2 * (G0 : ℂ) / (((K0 - 2 * G0 / 3) + 3 * G0 : ℝ) : ℂ)) * cgoDot a ζ
          * expCGO ζ x := by
  have hL3 : (((K0 - 2 * G0 / 3) + 3 * G0 : ℝ) : ℂ) ≠ 0 := by
    have hpos : (K0 - 2 * G0 / 3) + 3 * G0 ≠ 0 := by
      have : 0 < (K0 - 2 * G0 / 3) + 3 * G0 := by linarith
      linarith
    exact Complex.ofReal_ne_zero.mpr hpos
  have hcal' := hcal
  push_cast at hcal'
  have hsum : cgoDot b ζ + cgoDot a ζ
      = (2 * (G0 : ℂ) / (((K0 - 2 * G0 / 3) + 3 * G0 : ℝ) : ℂ)) * cgoDot a ζ := by
    rw [div_mul_eq_mul_div, eq_div_iff hL3]
    push_cast
    linear_combination hcal'
  rw [divVC_papkovichC, hζ.1, mul_zero, add_zero, hsum]
  ring

lemma admissible_const (Ω : Set X) (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0) :
    Admissible Ω (fun _ => K0) (fun _ => G0) := by
  refine ⟨⟨univ, isOpen_univ, fun x _ => trivial, contDiff_const.contDiffOn⟩,
    ⟨univ, isOpen_univ, fun x _ => trivial, contDiff_const.contDiffOn⟩, ?_⟩
  intro x _
  exact ⟨hG, hK⟩

lemma memLp_toField_of_contDiff (Ω : Set X) (hΩ : Domain Ω) (φ : ℂ →L[ℝ] ℝ)
    (u : X → Fin 3 → ℂ) (hu : ContDiff ℝ (⊤ : ℕ∞) u) :
    MemLp (toField φ u) 2 (volume.restrict Ω) :=
  memLp_of_contDiff_domain hΩ (contDiff_toField φ u hu)

lemma memLp_coordDeriv_toField_of_contDiff (Ω : Set X) (hΩ : Domain Ω) (φ : ℂ →L[ℝ] ℝ)
    (u : X → Fin 3 → ℂ) (hu : ContDiff ℝ (⊤ : ℕ∞) u) (i : Fin 3) :
    MemLp (coordDeriv (toField φ u) i) 2 (volume.restrict Ω) :=
  memLp_of_contDiff_domain hΩ (contDiff_coordDeriv_of_contDiff _ (contDiff_toField φ u hu) i)

noncomputable def transverseH1C (Ω : Set X) (hΩ : Domain Ω) (ζ a : C3) : H1C Ω :=
  { re := toH1 Ω (toField Complex.reCLM (transverseC ζ a))
      (memLp_toField_of_contDiff Ω hΩ _ _ (contDiff_transverseC ζ a))
      (fun i => memLp_coordDeriv_toField_of_contDiff Ω hΩ _ _ (contDiff_transverseC ζ a) i)
      (contDiff_toField _ _ (contDiff_transverseC ζ a))
    im := toH1 Ω (toField Complex.imCLM (transverseC ζ a))
      (memLp_toField_of_contDiff Ω hΩ _ _ (contDiff_transverseC ζ a))
      (fun i => memLp_coordDeriv_toField_of_contDiff Ω hΩ _ _ (contDiff_transverseC ζ a) i)
      (contDiff_toField _ _ (contDiff_transverseC ζ a)) }

noncomputable def papkovichH1C (Ω : Set X) (hΩ : Domain Ω) (ζ a b : C3) : H1C Ω :=
  { re := toH1 Ω (toField Complex.reCLM (papkovichC ζ a b))
      (memLp_toField_of_contDiff Ω hΩ _ _ (contDiff_papkovichC ζ a b))
      (fun i => memLp_coordDeriv_toField_of_contDiff Ω hΩ _ _ (contDiff_papkovichC ζ a b) i)
      (contDiff_toField _ _ (contDiff_papkovichC ζ a b))
    im := toH1 Ω (toField Complex.imCLM (papkovichC ζ a b))
      (memLp_toField_of_contDiff Ω hΩ _ _ (contDiff_papkovichC ζ a b))
      (fun i => memLp_coordDeriv_toField_of_contDiff Ω hΩ _ _ (contDiff_papkovichC ζ a b) i)
      (contDiff_toField _ _ (contDiff_papkovichC ζ a b)) }

theorem constant_lame_transverse_cgo (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0)
    (ζ a : C3) (hζ : IsotropicCGO ζ) (ha : cgoDot a ζ = 0)
    (Ω : Set X) (hΩ : Domain Ω) :
    (∀ x, divStress (fun _ => K0 - 2 * G0 / 3) (fun _ => G0)
        (toField Complex.reCLM (transverseC ζ a)) x = 0) ∧
    (∀ x, divStress (fun _ => K0 - 2 * G0 / 3) (fun _ => G0)
        (toField Complex.imCLM (transverseC ζ a)) x = 0) ∧
    WeakSolutionC Ω (fun _ => K0) (fun _ => G0) (transverseH1C Ω hΩ ζ a) ∧
    (∀ x, divVC (transverseC ζ a) x = 0) := by
  refine ⟨fun x => (divStress_transverseC _ _ ζ a x hζ ha).1,
    fun x => (divStress_transverseC _ _ ζ a x hζ ha).2, ⟨?_, ?_⟩,
    fun x => divVC_transverseC_eq_zero ζ a x hζ ha⟩
  · exact weakSolution_of_divStress_eq_zero Ω hΩ _ _ (admissible_const Ω K0 G0 hK hG)
      _ (contDiff_toField _ _ (contDiff_transverseC ζ a))
      (memLp_toField_of_contDiff Ω hΩ _ _ (contDiff_transverseC ζ a))
      (fun i => memLp_coordDeriv_toField_of_contDiff Ω hΩ _ _ (contDiff_transverseC ζ a) i)
      (fun x _ => by
        have hlam : lamFromBulk (fun _ => K0) (fun _ => G0) = fun _ => K0 - 2 * G0 / 3 := rfl
        rw [hlam]
        exact (divStress_transverseC _ _ ζ a x hζ ha).1)
  · exact weakSolution_of_divStress_eq_zero Ω hΩ _ _ (admissible_const Ω K0 G0 hK hG)
      _ (contDiff_toField _ _ (contDiff_transverseC ζ a))
      (memLp_toField_of_contDiff Ω hΩ _ _ (contDiff_transverseC ζ a))
      (fun i => memLp_coordDeriv_toField_of_contDiff Ω hΩ _ _ (contDiff_transverseC ζ a) i)
      (fun x _ => by
        have hlam : lamFromBulk (fun _ => K0) (fun _ => G0) = fun _ => K0 - 2 * G0 / 3 := rfl
        rw [hlam]
        exact (divStress_transverseC _ _ ζ a x hζ ha).2)

theorem constant_lame_papkovich_cgo (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0)
    (ζ a b : C3) (hζ : IsotropicCGO ζ)
    (hcal : 2 * (G0 : ℂ) * cgoDot b ζ + (((K0 - 2 * G0 / 3) + G0 : ℝ) : ℂ)
      * (cgoDot a ζ + cgoDot b ζ) = 0)
    (Ω : Set X) (hΩ : Domain Ω) :
    (∀ x, divStress (fun _ => K0 - 2 * G0 / 3) (fun _ => G0)
        (toField Complex.reCLM (papkovichC ζ a b)) x = 0) ∧
    (∀ x, divStress (fun _ => K0 - 2 * G0 / 3) (fun _ => G0)
        (toField Complex.imCLM (papkovichC ζ a b)) x = 0) ∧
    WeakSolutionC Ω (fun _ => K0) (fun _ => G0) (papkovichH1C Ω hΩ ζ a b) ∧
    (∀ x, divVC (papkovichC ζ a b) x
      = (2 * (G0 : ℂ) / (((K0 - 2 * G0 / 3) + 3 * G0 : ℝ) : ℂ)) * cgoDot a ζ
          * expCGO ζ x) := by
  refine ⟨fun x => (divStress_papkovichC _ _ ζ a b x hζ hcal).1,
    fun x => (divStress_papkovichC _ _ ζ a b x hζ hcal).2, ⟨?_, ?_⟩,
    fun x => divVC_papkovichC_eq K0 G0 hK hG ζ a b hζ hcal x⟩
  · exact weakSolution_of_divStress_eq_zero Ω hΩ _ _ (admissible_const Ω K0 G0 hK hG)
      _ (contDiff_toField _ _ (contDiff_papkovichC ζ a b))
      (memLp_toField_of_contDiff Ω hΩ _ _ (contDiff_papkovichC ζ a b))
      (fun i => memLp_coordDeriv_toField_of_contDiff Ω hΩ _ _ (contDiff_papkovichC ζ a b) i)
      (fun x _ => by
        have hlam : lamFromBulk (fun _ => K0) (fun _ => G0) = fun _ => K0 - 2 * G0 / 3 := rfl
        rw [hlam]
        exact (divStress_papkovichC _ _ ζ a b x hζ hcal).1)
  · exact weakSolution_of_divStress_eq_zero Ω hΩ _ _ (admissible_const Ω K0 G0 hK hG)
      _ (contDiff_toField _ _ (contDiff_papkovichC ζ a b))
      (memLp_toField_of_contDiff Ω hΩ _ _ (contDiff_papkovichC ζ a b))
      (fun i => memLp_coordDeriv_toField_of_contDiff Ω hΩ _ _ (contDiff_papkovichC ζ a b) i)
      (fun x _ => by
        have hlam : lamFromBulk (fun _ => K0) (fun _ => G0) = fun _ => K0 - 2 * G0 / 3 := rfl
        rw [hlam]
        exact (divStress_papkovichC _ _ ζ a b x hζ hcal).2)

/-- Комплексная дивергенция продольной CGO-волны Папковича -- Нейбера не равна
нулю при `a·ζ ≠ 0` (экспонента нигде не обращается в нуль). -/
lemma divVC_papkovichC_ne_zero (K0 G0 : ℝ) (hK : 0 < K0) (hG : 0 < G0) (ζ a b : C3)
    (hζ : IsotropicCGO ζ)
    (hcal : 2 * (G0 : ℂ) * cgoDot b ζ + (((K0 - 2 * G0 / 3) + G0 : ℝ) : ℂ)
      * (cgoDot a ζ + cgoDot b ζ) = 0)
    (haz : cgoDot a ζ ≠ 0) (x : X) :
    divVC (papkovichC ζ a b) x ≠ 0 := by
  rw [divVC_papkovichC_eq K0 G0 hK hG ζ a b hζ hcal x]
  have hden : (((K0 - 2 * G0 / 3) + 3 * G0 : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (by linarith)
  have hnum : 2 * (G0 : ℂ) ≠ 0 := by
    apply mul_ne_zero
    · norm_num
    · exact Complex.ofReal_ne_zero.mpr (ne_of_gt hG)
  exact mul_ne_zero (mul_ne_zero (div_ne_zero hnum hden) haz) (Complex.exp_ne_zero _)

end

end Tev.L01.Continuum.Calderon