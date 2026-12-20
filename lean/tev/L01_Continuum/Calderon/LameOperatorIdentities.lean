import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.VariationalEllipticity
import tev.L01_Continuum.Calderon.DivergenceKorn
import tev.L01_Continuum.Calderon.DirichletSolvability

/-!
# Шаг 4D-2a: тождества оператора Ламэ

Этот файл фиксирует поточечную форму оператора Ламэ в терминах тензора
напряжений и доказывает его разложение на главную часть и младшие члены.
Кроме того, здесь записана калибровка `u = μ^{-1/2} w` (формула Лапласа для
произведения `γ • w`) и связь квадратичной энергии со слабой формой
`-∫ ⟨div σ(u), φ⟩`.

Обозначения: `X = ℝ³` (`EuclideanSpace ℝ (Fin 3)`), `V = X`,
`coordDeriv u i x = ∂ᵢu(x)`, `divV u = ∑ᵢ ∂ᵢuᵢ`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.style.setOption false
set_option maxHeartbeats 4000000

set_option linter.style.multiGoal false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter
open Tev.L01.ElasticityBoundary
open scoped BigOperators Topology

/-! ### 1. Точечные операторы -/

/-- Тензор напряжений линейной упругости:
`σᵢⱼ = λ (div u) δᵢⱼ + μ (∂ⱼuᵢ + ∂ᵢuⱼ)`. -/
def stressTensor (lam mu : X → ℝ) (u : X → V) (x : X) (i j : Fin 3) : ℝ :=
  lam x * divV u x * (if i = j then 1 else 0) +
    mu x * (coordDeriv u j x i + coordDeriv u i x j)

/-- Дивергенция тензора напряжений `(∇·σ)_k = ∑ⱼ ∂ⱼσₖⱼ`. -/
def divStress (lam mu : X → ℝ) (u : X → V) (x : X) : V :=
  WithLp.toLp 2 fun k => ∑ j, fderiv ℝ (fun y => stressTensor lam mu u y k j) x
    (coordVector j)

/-- Градиент скалярного поля как вектор. -/
def gradS (s : X → ℝ) (x : X) : V :=
  ∑ i, fderiv ℝ s x (coordVector i) • coordVector i

/-- Свёртка градиента `μ` с симметризованным градиентом `u`:
`(∑ⱼ ∂ⱼμ · ε(u)ₖⱼ)`, где `ε(u)ₖⱼ = (∂ⱼuₖ + ∂ₖuⱼ)/2`. -/
def strainGradMul (u : X → V) (mu : X → ℝ) (x : X) : V :=
  ∑ j, fderiv ℝ mu x (coordVector j) •
    WithLp.toLp 2 (fun k => (coordDeriv u j x k + coordDeriv u k x j) / 2)

/-- Направленный градиент скаляра вдоль поля: `∑ⱼ (∂ⱼγ) ∂ⱼw`. -/
def dirGradVec (γ : X → ℝ) (w : X → V) (x : X) : V :=
  ∑ j, (fderiv ℝ γ x (coordVector j)) • coordDeriv w j x

/-- Скалярный лапласиан `Δγ = ∑ᵢ ∂ᵢ∂ᵢγ`. -/
def laplaceS (γ : X → ℝ) (x : X) : ℝ :=
  ∑ i, fderiv ℝ (fun y => fderiv ℝ γ y (coordVector i)) x (coordVector i)

/-- Поточечное равенство элементов `V` достаточно проверять по координатам. -/
lemma withLp_ext_coord {a b : V} (h : ∀ k, a k = b k) : a = b := by
  rw [WithLp.ext_iff]
  funext k
  exact h k

/-! ### 2. Координатные представления -/

lemma laplaceV_apply (u : X → V) (x : X) (k : Fin 3) :
    laplaceV u x k = ∑ i, fderiv ℝ (fun y => coordDeriv u i y k) x (coordVector i) := by
  rw [laplaceV, WithLp.ofLp_sum, Finset.sum_apply, Finset.sum_eq_single k]
  · have h1 : (coordVector k).ofLp k = 1 := by
      simp [coordVector]
    rw [PiLp.smul_apply, smul_eq_mul, h1, mul_one]
    apply Finset.sum_congr rfl
    intro i _
    rfl
  · intro j _ hjk
    have h0 : (coordVector j).ofLp k = 0 := by
      simp [coordVector, Ne.symm hjk]
    rw [PiLp.smul_apply, smul_eq_mul, h0, mul_zero]
  · intro hk
    exact absurd (Finset.mem_univ k) hk

lemma gradDiv_apply (u : X → V) (x : X) (k : Fin 3) :
    gradDiv u x k = fderiv ℝ (divV u) x (coordVector k) := by
  rw [gradDiv, WithLp.ofLp_sum, Finset.sum_apply, Finset.sum_eq_single k]
  · have h1 : (coordVector k).ofLp k = 1 := by
      simp [coordVector]
    rw [PiLp.smul_apply, smul_eq_mul, h1, mul_one]
  · intro j _ hjk
    have h0 : (coordVector j).ofLp k = 0 := by
      simp [coordVector, Ne.symm hjk]
    rw [PiLp.smul_apply, smul_eq_mul, h0, mul_zero]
  · intro hk
    exact absurd (Finset.mem_univ k) hk

lemma gradS_apply (s : X → ℝ) (x : X) (k : Fin 3) :
    gradS s x k = fderiv ℝ s x (coordVector k) := by
  rw [gradS, WithLp.ofLp_sum, Finset.sum_apply, Finset.sum_eq_single k]
  · have h1 : (coordVector k).ofLp k = 1 := by
      simp [coordVector]
    rw [PiLp.smul_apply, smul_eq_mul, h1, mul_one]
  · intro j _ hjk
    have h0 : (coordVector j).ofLp k = 0 := by
      simp [coordVector, Ne.symm hjk]
    rw [PiLp.smul_apply, smul_eq_mul, h0, mul_zero]
  · intro hk
    exact absurd (Finset.mem_univ k) hk

lemma strainGradMul_apply (u : X → V) (mu : X → ℝ) (x : X) (k : Fin 3) :
    strainGradMul u mu x k
      = ∑ j, fderiv ℝ mu x (coordVector j)
          * ((coordDeriv u j x k + coordDeriv u k x j) / 2) := by
  rw [strainGradMul, WithLp.ofLp_sum, Finset.sum_apply]
  simp only [PiLp.smul_apply, smul_eq_mul]

/- Линейные координатные проекции удобно записывать через `PiLp.proj`. -/
abbrev projX (k : Fin 3) : X →L[ℝ] ℝ := PiLp.proj 2 (fun _ : Fin 3 => ℝ) (𝕜 := ℝ) k

/-! ### 3. Производные координатных полей -/

/-- Производная `y ↦ fderiv u y v` равна `(fderiv (fderiv u) x).flip v`. -/
lemma hasFDerivAt_fderiv_apply_two {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    (u : X → F) (hu : ContDiff ℝ 2 u) (v : X) (x : X) :
    HasFDerivAt (fun y => fderiv ℝ u y v) ((fderiv ℝ (fderiv ℝ u) x).flip v) x := by
  have hd1u : Differentiable ℝ (fderiv ℝ u) :=
    (hu.fderiv_right (m := 1) (by norm_num)).differentiable one_ne_zero
  have hM : HasFDerivAt (fun y => fderiv ℝ u y) (fderiv ℝ (fderiv ℝ u) x) x :=
    (hd1u x).hasFDerivAt
  have hv : HasFDerivAt (fun _ : X => v) (0 : X →L[ℝ] X) x := by
    simpa using (hasFDerivAt_const (𝕜 := ℝ) v x)
  have h := hM.clm_apply hv
  simpa using h

/-- Производная координаты координатной производной:
`∂(∂ᵢuₖ)(v) = (fderiv² u(x)(v, eᵢ))ₖ`. -/
lemma fderiv_coordDeriv_apply (u : X → V) (hu : ContDiff ℝ 2 u) (i k : Fin 3) (x v : X) :
    fderiv ℝ (fun y => coordDeriv u i y k) x v
      = (fderiv ℝ (fderiv ℝ u) x v (coordVector i)) k := by
  have hF : HasFDerivAt (fun y => fderiv ℝ u y (coordVector i))
      ((fderiv ℝ (fderiv ℝ u) x).flip (coordVector i)) x :=
    hasFDerivAt_fderiv_apply_two u hu (coordVector i) x
  have hcomp : (fun y => coordDeriv u i y k)
      = (projX k) ∘ (fun y => fderiv ℝ u y (coordVector i)) := rfl
  rw [hcomp, fderiv_comp x (projX k).differentiableAt hF.differentiableAt,
    (projX k).fderiv, hF.fderiv]
  simp [ContinuousLinearMap.comp_apply, ContinuousLinearMap.flip_apply]

/-- Симметрия второй производной для `C²`-поля. -/
lemma second_deriv_symm (u : X → V) (hu : ContDiff ℝ 2 u) (x v w : X) :
    fderiv ℝ (fderiv ℝ u) x v w = fderiv ℝ (fderiv ℝ u) x w v := by
  have h := (hu.contDiffAt (x := x)).isSymmSndFDerivAt (𝕜 := ℝ) (n := 2) (by simp)
  exact h v w

/-- Перестановка смешанных производных координат. -/
lemma mixed_coordDeriv_comm (u : X → V) (hu : ContDiff ℝ 2 u) (j k : Fin 3) (x : X) :
    fderiv ℝ (fun y => coordDeriv u k y j) x (coordVector j)
      = fderiv ℝ (fun y => coordDeriv u j y j) x (coordVector k) := by
  rw [fderiv_coordDeriv_apply u hu k j x (coordVector j),
    fderiv_coordDeriv_apply u hu j j x (coordVector k),
    second_deriv_symm u hu x (coordVector j) (coordVector k)]

lemma differentiableAt_coordDeriv (u : X → V) (hu : ContDiff ℝ 2 u) (i k : Fin 3) (x : X) :
    DifferentiableAt ℝ (fun y => coordDeriv u i y k) x := by
  have hfd : DifferentiableAt ℝ (fderiv ℝ u) x :=
    ((hu.fderiv_right (m := 1) (by norm_num)).differentiable one_ne_zero).differentiableAt
  have h2 : DifferentiableAt ℝ (fun y => fderiv ℝ u y (coordVector i)) x :=
    hfd.clm_apply (differentiableAt_const _)
  exact (projX k).differentiableAt.comp x h2

lemma differentiableAt_divV (u : X → V) (hu : ContDiff ℝ 2 u) (x : X) :
    DifferentiableAt ℝ (divV u) x := by
  have h : divV u = fun y => ∑ i, coordDeriv u i y i := rfl
  rw [h]
  exact DifferentiableAt.fun_sum fun i _ => differentiableAt_coordDeriv u hu i i x

/-! ### 4. Суммы производных -/

lemma sum_coordDeriv_diag (u : X → V) (hu : ContDiff ℝ 2 u) (k : Fin 3) (x : X) :
    ∑ j, fderiv ℝ (fun y => coordDeriv u j y j) x (coordVector k)
      = fderiv ℝ (divV u) x (coordVector k) := by
  have hsum : (fun y => ∑ j, coordDeriv u j y j) = divV u := rfl
  rw [← hsum, fderiv_fun_sum (fun j _ => differentiableAt_coordDeriv u hu j j x)]
  rw [sum_apply]

lemma sum_coordDeriv_laplace (u : X → V) (_hu : ContDiff ℝ 2 u) (k : Fin 3) (x : X) :
    ∑ j, fderiv ℝ (fun y => coordDeriv u j y k) x (coordVector j) = laplaceV u x k := by
  rw [laplaceV_apply]

lemma sum_mixed_coordDeriv (u : X → V) (hu : ContDiff ℝ 2 u) (k : Fin 3) (x : X) :
    ∑ j, fderiv ℝ (fun y => coordDeriv u k y j) x (coordVector j)
      = fderiv ℝ (divV u) x (coordVector k) := by
  rw [show (∑ j, fderiv ℝ (fun y => coordDeriv u k y j) x (coordVector j))
      = ∑ j, fderiv ℝ (fun y => coordDeriv u j y j) x (coordVector k) from
    Finset.sum_congr rfl fun j _ => mixed_coordDeriv_comm u hu j k x]
  exact sum_coordDeriv_diag u hu k x

/-! ### 5. Производные произведений -/

lemma differentiableAt_lam_divV (lam : X → ℝ) (u : X → V)
    (hl : ContDiff ℝ 1 lam) (hu : ContDiff ℝ 2 u) (x : X) :
    DifferentiableAt ℝ (fun y => lam y * divV u y) x :=
  ((hl.differentiable one_ne_zero).differentiableAt).mul (differentiableAt_divV u hu x)

lemma differentiableAt_mu_strain (mu : X → ℝ) (u : X → V)
    (hm : ContDiff ℝ 1 mu) (hu : ContDiff ℝ 2 u) (j k : Fin 3) (x : X) :
    DifferentiableAt ℝ (fun y => mu y * (coordDeriv u j y k + coordDeriv u k y j)) x :=
  ((hm.differentiable one_ne_zero).differentiableAt).mul
    ((differentiableAt_coordDeriv u hu j k x).add (differentiableAt_coordDeriv u hu k j x))

lemma fderiv_lam_divV (lam : X → ℝ) (u : X → V)
    (hl : ContDiff ℝ 1 lam) (hu : ContDiff ℝ 2 u) (x v : X) :
    fderiv ℝ (fun y => lam y * divV u y) x v
      = fderiv ℝ lam x v * divV u x + lam x * fderiv ℝ (divV u) x v := by
  rw [fderiv_fun_mul ((hl.differentiable one_ne_zero).differentiableAt)
    (differentiableAt_divV u hu x)]
  simp only [add_apply, smul_apply, smul_eq_mul]
  ring

lemma fderiv_mu_strain (mu : X → ℝ) (u : X → V)
    (hm : ContDiff ℝ 1 mu) (hu : ContDiff ℝ 2 u) (j k : Fin 3) (x v : X) :
    fderiv ℝ (fun y => mu y * (coordDeriv u j y k + coordDeriv u k y j)) x v
      = mu x * (fderiv ℝ (fun y => coordDeriv u j y k) x v
          + fderiv ℝ (fun y => coordDeriv u k y j) x v)
        + (coordDeriv u j x k + coordDeriv u k x j) * fderiv ℝ mu x v := by
  have hA := differentiableAt_coordDeriv u hu j k x
  have hB := differentiableAt_coordDeriv u hu k j x
  have hmu : DifferentiableAt ℝ mu x := (hm.differentiable one_ne_zero).differentiableAt
  have hg : fderiv ℝ ((fun y => coordDeriv u j y k) + fun y => coordDeriv u k y j) x
      = fderiv ℝ (fun y => coordDeriv u j y k) x
        + fderiv ℝ (fun y => coordDeriv u k y j) x :=
    fderiv_fun_add hA hB
  have hmul : fderiv ℝ (fun y => mu y * (coordDeriv u j y k + coordDeriv u k y j)) x
      = mu x • fderiv ℝ ((fun y => coordDeriv u j y k) + fun y => coordDeriv u k y j) x
        + (coordDeriv u j x k + coordDeriv u k x j) • fderiv ℝ mu x :=
    fderiv_fun_mul hmu (hA.add hB)
  rw [hmul, hg]
  simp only [add_apply, smul_apply, smul_eq_mul]

/-! ### 6. Разложение Ламэ -/

lemma sum_stress_lam (lam : X → ℝ) (u : X → V)
    (hl : ContDiff ℝ 1 lam) (hu : ContDiff ℝ 2 u) (k : Fin 3) (x : X) :
    ∑ j, fderiv ℝ (fun y => lam y * divV u y * (if k = j then 1 else 0)) x (coordVector j)
      = divV u x * gradS lam x k + lam x * gradDiv u x k := by
  rw [Finset.sum_eq_single k]
  · have hfun : (fun y => lam y * divV u y * (if k = k then 1 else 0))
        = fun y => lam y * divV u y := by
      funext y
      simp
    rw [hfun, fderiv_lam_divV lam u hl hu, gradS_apply, gradDiv_apply]
    ring
  · intro j _ hjk
    have hfun : (fun y => lam y * divV u y * (if k = j then 1 else 0))
        = fun _ => (0 : ℝ) := by
      funext y
      simp [Ne.symm hjk]
    rw [hfun]
    simp
  · intro hk
    exact absurd (Finset.mem_univ k) hk

lemma sum_stress_mu (mu : X → ℝ) (u : X → V)
    (hm : ContDiff ℝ 1 mu) (hu : ContDiff ℝ 2 u) (k : Fin 3) (x : X) :
    ∑ j, fderiv ℝ (fun y => mu y * (coordDeriv u j y k + coordDeriv u k y j)) x
        (coordVector j)
      = mu x * laplaceV u x k + mu x * gradDiv u x k
        + 2 * strainGradMul u mu x k := by
  rw [Finset.sum_congr rfl (fun j _ => fderiv_mu_strain mu u hm hu j k x (coordVector j))]
  rw [Finset.sum_add_distrib]
  have h1 : ∑ j, mu x * (fderiv ℝ (fun y => coordDeriv u j y k) x (coordVector j)
        + fderiv ℝ (fun y => coordDeriv u k y j) x (coordVector j))
      = mu x * laplaceV u x k + mu x * gradDiv u x k := by
    rw [← Finset.mul_sum, Finset.sum_add_distrib, sum_coordDeriv_laplace u hu k x,
      sum_mixed_coordDeriv u hu k x, gradDiv_apply, mul_add]
  have h2 : ∑ j, (coordDeriv u j x k + coordDeriv u k x j) * fderiv ℝ mu x (coordVector j)
      = 2 * strainGradMul u mu x k := by
    rw [strainGradMul_apply, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [h1, h2]

theorem lame_divStress_expansion (lam mu : X → ℝ) (u : X → V) (x : X)
    (hu : ContDiff ℝ 2 u) (hl : ContDiff ℝ 1 lam) (hm : ContDiff ℝ 1 mu) :
    divStress lam mu u x = mu x • laplaceV u x + (lam x + mu x) • gradDiv u x
      + divV u x • gradS lam x + 2 • strainGradMul u mu x := by
  apply withLp_ext_coord
  intro k
  have hd1 : ∀ j, DifferentiableAt ℝ
      (fun y => lam y * divV u y * (if k = j then 1 else 0)) x := by
    intro j
    have h : (fun y => lam y * divV u y * (if k = j then 1 else 0))
        = fun y => (if k = j then 1 else 0) * (lam y * divV u y) := by
      funext y
      ring
    rw [h]
    exact (differentiableAt_lam_divV lam u hl hu x).const_mul _
  have hd2 : ∀ j, DifferentiableAt ℝ
      (fun y => mu y * (coordDeriv u j y k + coordDeriv u k y j)) x :=
    fun j => differentiableAt_mu_strain mu u hm hu j k x
  have hstress : ∀ j : Fin 3,
      fderiv ℝ (fun y => stressTensor lam mu u y k j) x (coordVector j)
        = fderiv ℝ (fun y => lam y * divV u y * (if k = j then 1 else 0)) x
            (coordVector j)
          + fderiv ℝ (fun y => mu y * (coordDeriv u j y k + coordDeriv u k y j)) x
            (coordVector j) := by
    intro j
    have hfun : (fun y => stressTensor lam mu u y k j)
        = fun y => (lam y * divV u y * (if k = j then 1 else 0))
            + mu y * (coordDeriv u j y k + coordDeriv u k y j) := rfl
    rw [hfun, fderiv_fun_add (hd1 j) (hd2 j), add_apply]
  simp only [divStress, WithLp.ofLp_toLp, WithLp.ofLp_add, WithLp.ofLp_smul,
    Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  rw [Finset.sum_congr rfl (fun j _ => hstress j), Finset.sum_add_distrib,
    sum_stress_lam lam u hl hu k x, sum_stress_mu mu u hm hu k x]
  ring

/-- Алгебраическое свёртывание тензора напряжений с градиентом пробного поля:
`∑ₖⱼ σₖⱼ ∂ⱼφₖ = λ (div u)(div φ) + 2μ ∑ᵢⱼ ε(u)ᵢⱼ ε(φ)ᵢⱼ`. -/
lemma sum_stress_mul_coordDeriv (lam mu : X → ℝ) (u φ : X → V) (x : X) :
    ∑ k, ∑ j, stressTensor lam mu u x k j * coordDeriv φ j x k
      = lam x * divV u x * divV φ x
        + 2 * mu x * ∑ i, ∑ j,
            ((coordDeriv u j x i + coordDeriv u i x j) / 2)
              * ((coordDeriv φ j x i + coordDeriv φ i x j) / 2) := by
  simp only [stressTensor, divV, coordDeriv, Fin.sum_univ_three]
  simp
  ring

/-! ### 7. Калибровка `u = μ^{-1/2} w` -/

lemma fderiv_fderiv_scalar_apply (γ : X → ℝ) (hγ : ContDiff ℝ 2 γ) (i : Fin 3) (x v : X) :
    fderiv ℝ (fun y => fderiv ℝ γ y (coordVector i)) x v
      = fderiv ℝ (fderiv ℝ γ) x v (coordVector i) := by
  have hF := hasFDerivAt_fderiv_apply_two γ hγ (coordVector i) x
  rw [hF.fderiv]
  simp [ContinuousLinearMap.flip_apply]

lemma fderiv_coord_apply_fin (w : X → V) (hw : ContDiff ℝ 2 w) (i k : Fin 3) (x : X) :
    fderiv ℝ (fun y => w y k) x (coordVector i) = coordDeriv w i x k := by
  have hdiff : ∀ x, DifferentiableAt ℝ w x :=
    fun x => (hw.differentiable (by norm_num)).differentiableAt
  rw [fderiv_coord w hdiff k x]
  simp only [ContinuousLinearMap.comp_apply, PiLp.proj_apply]
  rfl

lemma differentiableAt_fderiv_coord (γ : X → ℝ) (hγ : ContDiff ℝ 2 γ) (i : Fin 3) (x : X) :
    DifferentiableAt ℝ (fun y => fderiv ℝ γ y (coordVector i)) x := by
  have hfd : DifferentiableAt ℝ (fderiv ℝ γ) x :=
    ((hγ.fderiv_right (m := 1) (by norm_num)).differentiable one_ne_zero).differentiableAt
  exact hfd.clm_apply (differentiableAt_const _)

lemma coordDeriv_smul (γ : X → ℝ) (w : X → V)
    (hγ : ContDiff ℝ 2 γ) (hw : ContDiff ℝ 2 w) (i : Fin 3) (x : X) :
    coordDeriv (fun z => γ z • w z) i x
      = fderiv ℝ γ x (coordVector i) • w x + γ x • coordDeriv w i x := by
  rw [coordDeriv, fderiv_fun_smul ((hγ.differentiable (by norm_num)).differentiableAt)
    ((hw.differentiable (by norm_num)).differentiableAt)]
  simp only [add_apply, smul_apply,
    ContinuousLinearMap.smulRight_apply]
  rw [add_comm]
  rfl

lemma coordDeriv_smul_apply (γ : X → ℝ) (w : X → V)
    (hγ : ContDiff ℝ 2 γ) (hw : ContDiff ℝ 2 w) (i k : Fin 3) (x : X) :
    coordDeriv (fun z => γ z • w z) i x k
      = fderiv ℝ γ x (coordVector i) * w x k + γ x * coordDeriv w i x k := by
  rw [coordDeriv_smul γ w hγ hw i x]
  simp [PiLp.smul_apply, smul_eq_mul]

theorem lame_gauge_mul_scalar (γ : X → ℝ) (w : X → V) (x : X)
    (hγ : ContDiff ℝ 2 γ) (hw : ContDiff ℝ 2 w) :
    laplaceV (fun y => γ y • w y) x
      = γ x • laplaceV w x + 2 • dirGradVec γ w x + laplaceS γ x • w x := by
  apply withLp_ext_coord
  intro k
  rw [laplaceV_apply]
  have hfun : ∀ i : Fin 3, (fun y => coordDeriv (fun z => γ z • w z) i y k)
      = fun y => fderiv ℝ γ y (coordVector i) * w y k + γ y * coordDeriv w i y k := by
    intro i
    funext y
    exact coordDeriv_smul_apply γ w hγ hw i k y
  simp only [hfun]
  have hterm : ∀ i : Fin 3,
      fderiv ℝ (fun y => fderiv ℝ γ y (coordVector i) * w y k
          + γ y * coordDeriv w i y k) x (coordVector i)
        = fderiv ℝ (fun y => fderiv ℝ γ y (coordVector i)) x (coordVector i) * w x k
          + 2 * fderiv ℝ γ x (coordVector i) * coordDeriv w i x k
          + γ x * fderiv ℝ (fun y => coordDeriv w i y k) x (coordVector i) := by
    intro i
    have hA : DifferentiableAt ℝ (fun y => fderiv ℝ γ y (coordVector i)) x :=
      differentiableAt_fderiv_coord γ hγ i x
    have hB : DifferentiableAt ℝ (fun y => w y k) x :=
      (projX k).differentiableAt.comp x ((hw.differentiable (by norm_num)).differentiableAt)
    have hC : DifferentiableAt ℝ γ x := (hγ.differentiable (by norm_num)).differentiableAt
    have hD : DifferentiableAt ℝ (fun y => coordDeriv w i y k) x :=
      differentiableAt_coordDeriv w hw i k x
    have h1 : fderiv ℝ (fun y => fderiv ℝ γ y (coordVector i) * w y k
          + γ y * coordDeriv w i y k) x
        = fderiv ℝ (fun y => fderiv ℝ γ y (coordVector i) * w y k) x
          + fderiv ℝ (fun y => γ y * coordDeriv w i y k) x :=
      fderiv_fun_add (hA.mul hB) (hC.mul hD)
    have h2 : fderiv ℝ (fun y => fderiv ℝ γ y (coordVector i) * w y k) x (coordVector i)
        = fderiv ℝ γ x (coordVector i) * coordDeriv w i x k
          + w x k * fderiv ℝ (fun y => fderiv ℝ γ y (coordVector i)) x (coordVector i) := by
      have h := congrArg (fun L : X →L[ℝ] ℝ => L (coordVector i)) (fderiv_fun_mul hA hB)
      simpa [smul_eq_mul, fderiv_coord_apply_fin w hw i k x] using h
    have h3 : fderiv ℝ (fun y => γ y * coordDeriv w i y k) x (coordVector i)
        = γ x * fderiv ℝ (fun y => coordDeriv w i y k) x (coordVector i)
          + coordDeriv w i x k * fderiv ℝ γ x (coordVector i) := by
      have h := congrArg (fun L : X →L[ℝ] ℝ => L (coordVector i)) (fderiv_fun_mul hC hD)
      simpa [smul_eq_mul] using h
    rw [h1, add_apply, h2, h3]
    ring
  rw [Finset.sum_congr rfl (fun i _ => hterm i)]
  have s1 : ∑ i, fderiv ℝ (fun y => fderiv ℝ γ y (coordVector i)) x (coordVector i)
        * w x k = laplaceS γ x * w x k := by
    rw [laplaceS, Finset.sum_mul]
  have s2 : ∑ i, 2 * fderiv ℝ γ x (coordVector i) * coordDeriv w i x k
      = 2 * dirGradVec γ w x k := by
    have hdir : ∑ i, fderiv ℝ γ x (coordVector i) * coordDeriv w i x k
        = dirGradVec γ w x k := by
      rw [dirGradVec]
      simp only [WithLp.ofLp_sum, Finset.sum_apply, PiLp.smul_apply, smul_eq_mul]
    rw [show ∑ i, 2 * fderiv ℝ γ x (coordVector i) * coordDeriv w i x k
        = 2 * ∑ i, fderiv ℝ γ x (coordVector i) * coordDeriv w i x k from by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      ring, hdir]
  have s3 : ∑ i, γ x * fderiv ℝ (fun y => coordDeriv w i y k) x (coordVector i)
      = γ x * laplaceV w x k := by
    rw [laplaceV_apply, ← Finset.mul_sum]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, s1, s2, s3]
  simp only [WithLp.ofLp_add, WithLp.ofLp_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  ring

/-! ### 8. Интегрирование по частям -/

lemma coordVector_apply (i j : Fin 3) : coordVector i j = if j = i then 1 else 0 := by
  simp [coordVector, PiLp.single_apply]

lemma fderiv_coord_eq_zero_of_not_mem_tsupport {h : X → ℝ} {x : X} (hx : x ∉ tsupport h)
    (a : Fin 3) : fderiv ℝ h x (coordVector a) = 0 := by
  have hopen : (tsupport h)ᶜ ∈ 𝓝 x := (isClosed_tsupport h).isOpen_compl.mem_nhds hx
  have hev : h =ᶠ[𝓝 x] 0 := by
    filter_upwards [hopen] with z hz
    exact image_eq_zero_of_notMem_tsupport hz
  rw [hev.fderiv_eq]
  simp

/-- Интеграл координатной производной гладкой финитной скалярной функции равен нулю. -/
lemma integral_fderiv_coord_eq_zero (h : X → ℝ) (hh : ContDiff ℝ (⊤ : ℕ∞) h)
    (hcs : HasCompactSupport h) (a : Fin 3) :
    ∫ x, fderiv ℝ h x (coordVector a) = 0 := by
  let w : X → X := fun y => h y • coordVector a
  have hw : ContDiff ℝ (⊤ : ℕ∞) w := hh.smul contDiff_const
  have hcw : HasCompactSupport w := by
    refine hcs.mono ?_
    intro y hy
    simp only [Function.mem_support, w] at hy ⊢
    intro h0
    exact hy (by simp [h0])
  have h_eq : ∀ x, (∑ i : Fin 3, fderiv ℝ (fun y => w y i) x (coordVector i))
      = fderiv ℝ h x (coordVector a) := by
    intro x
    have h_fderiv : ∀ i : Fin 3, fderiv ℝ (fun y => w y i) x
        = if i = a then fderiv ℝ h x else 0 := by
      intro i
      have h_fn : (fun y => w y i) = (fun y => if i = a then h y else 0) := by
        ext y
        simp only [w, PiLp.smul_apply, smul_eq_mul]
        rw [coordVector_apply]
        split_ifs <;> simp
      rw [h_fn]
      split_ifs with hia
      · rfl
      · simp
    simp_rw [h_fderiv]
    rw [Finset.sum_eq_single a]
    · simp
    · intro b _ hb
      simp [hb]
    · intro ha
      exact absurd (Finset.mem_univ a) ha
  have h := integral_div_eq_zero w hw hcw
  simpa [h_eq] using h

/-- Интегрирование по частям: для гладкой `f` и гладкой финитной `h`
`∫ f ∂ₐh = -∫ h ∂ₐf`. -/
lemma integral_fderiv_mul_eq_neg (h : X → ℝ) (hh : ContDiff ℝ (⊤ : ℕ∞) h)
    (hcs : HasCompactSupport h) (f : X → ℝ) (hf : ContDiff ℝ (⊤ : ℕ∞) f)
    (a : Fin 3) :
    ∫ x, f x * fderiv ℝ h x (coordVector a)
      = - ∫ x, h x * fderiv ℝ f x (coordVector a) := by
  have hdh : Differentiable ℝ h := hh.differentiable (by simp)
  have hdf : Differentiable ℝ f := hf.differentiable (by simp)
  have hg : ContDiff ℝ (⊤ : ℕ∞) (fun y => h y * f y) := hh.mul hf
  have hgc : HasCompactSupport (fun y => h y * f y) := by
    refine hcs.mono ?_
    intro y hy
    simp only [Function.mem_support] at hy ⊢
    intro h0
    exact hy (by simp [h0])
  have hprod : ∀ x, fderiv ℝ (fun y => h y * f y) x (coordVector a)
      = f x * fderiv ℝ h x (coordVector a) + h x * fderiv ℝ f x (coordVector a) := by
    intro x
    rw [fderiv_fun_mul (hdh.differentiableAt) (hdf.differentiableAt)]
    simp only [add_apply, smul_apply, smul_eq_mul]
    ring
  have hzero : ∫ x, (f x * fderiv ℝ h x (coordVector a)
      + h x * fderiv ℝ f x (coordVector a)) = 0 := by
    rw [show (fun x => f x * fderiv ℝ h x (coordVector a)
        + h x * fderiv ℝ f x (coordVector a))
        = fun x => fderiv ℝ (fun y => h y * f y) x (coordVector a) from funext fun x => (hprod x).symm]
    exact integral_fderiv_coord_eq_zero (fun y => h y * f y) hg hgc a
  have hsupp1 : HasCompactSupport
      (fun x => f x * fderiv ℝ h x (coordVector a)) := by
    refine hcs.of_isClosed_subset (isClosed_tsupport _) ?_
    exact (tsupport_mul_subset_right
      (f := f) (g := fun x => fderiv ℝ h x (coordVector a))).trans
      (tsupport_fderiv_apply_subset (𝕜 := ℝ) (f := h) (v := coordVector a))
  have hsupp2 : HasCompactSupport
      (fun x => h x * fderiv ℝ f x (coordVector a)) := by
    refine hcs.of_isClosed_subset (isClosed_tsupport _) ?_
    exact tsupport_mul_subset_left
  have hint1 : Integrable (fun x => f x * fderiv ℝ h x (coordVector a)) :=
    (hf.continuous.mul
      ((hh.continuous_fderiv (by simp)).clm_apply continuous_const)).integrable_of_hasCompactSupport
      hsupp1
  have hint2 : Integrable (fun x => h x * fderiv ℝ f x (coordVector a)) :=
    (hh.continuous.mul
      ((hf.continuous_fderiv (by simp)).clm_apply continuous_const)).integrable_of_hasCompactSupport
      hsupp2
  have hsplit : (∫ x, f x * fderiv ℝ h x (coordVector a))
      + (∫ x, h x * fderiv ℝ f x (coordVector a)) = 0 := by
    rw [← integral_add hint1 hint2]
    exact hzero
  linarith

/-- Версия интегрирования по частям на области `Ω` (носитель `h` внутри `Ω`). -/
lemma integral_fderiv_mul_eq_neg_on (Ω : Set X)
    (h : X → ℝ) (hh : ContDiff ℝ (⊤ : ℕ∞) h) (hcs : HasCompactSupport h)
    (hts : tsupport h ⊆ Ω) (f : X → ℝ) (hf : ContDiff ℝ (⊤ : ℕ∞) f) (a : Fin 3) :
    ∫ x in Ω, f x * fderiv ℝ h x (coordVector a)
      = - ∫ x in Ω, h x * fderiv ℝ f x (coordVector a) := by
  rw [setIntegral_eq_integral_of_forall_compl_eq_zero (μ := volume) (s := Ω)
        (f := fun x => f x * fderiv ℝ h x (coordVector a)) (fun x hx => by
      rw [fderiv_coord_eq_zero_of_not_mem_tsupport (fun hmem => hx (hts hmem)) a, mul_zero]),
    setIntegral_eq_integral_of_forall_compl_eq_zero (μ := volume) (s := Ω)
        (f := fun x => h x * fderiv ℝ f x (coordVector a)) (fun x hx => by
      rw [image_eq_zero_of_notMem_tsupport (fun hmem => hx (hts hmem)), zero_mul])]
  exact integral_fderiv_mul_eq_neg h hh hcs f hf a

lemma tsupport_coord_subset {φ : X → V} (k : Fin 3) :
    tsupport (fun y => φ y k) ⊆ tsupport φ :=
  tsupport_comp_subset (g := fun x : X => x.ofLp k) (by simp) φ

lemma hasCompactSupport_coord {φ : X → V} (hφs : HasCompactSupport φ) (k : Fin 3) :
    HasCompactSupport (fun y => φ y k) :=
  hφs.of_isClosed_subset (isClosed_tsupport _) (tsupport_coord_subset k)

lemma contDiff_stressTensor (lam mu : X → ℝ) (u : X → V)
    (hl : ContDiff ℝ (⊤ : ℕ∞) lam) (hm : ContDiff ℝ (⊤ : ℕ∞) mu)
    (hu : ContDiff ℝ (⊤ : ℕ∞) u) (k j : Fin 3) :
    ContDiff ℝ (⊤ : ℕ∞) (fun y => stressTensor lam mu u y k j) := by
  unfold stressTensor divV coordDeriv
  fun_prop

theorem integral_inner_divStress_eq_neg
    (Ω : Set X) (lam mu : X → ℝ) (u φ : X → V)
    (hu : ContDiff ℝ (⊤ : ℕ∞) u) (hφ : ContDiff ℝ (⊤ : ℕ∞) φ)
    (hφs : HasCompactSupport φ) (hφts : tsupport φ ⊆ Ω)
    (hl : ContDiff ℝ (⊤ : ℕ∞) lam) (hm : ContDiff ℝ (⊤ : ℕ∞) mu) :
    ∫ x in Ω, inner ℝ (divStress lam mu u x) (φ x)
      = - ∫ x in Ω, (lam x * divV u x * divV φ x
          + 2 * mu x * ∑ i, ∑ j,
              ((coordDeriv u j x i + coordDeriv u i x j) / 2)
              * ((coordDeriv φ j x i + coordDeriv φ i x j) / 2)) := by
  classical
  have hS_cd : ∀ k j : Fin 3, ContDiff ℝ (⊤ : ℕ∞) (fun y => stressTensor lam mu u y k j) :=
    fun k j => contDiff_stressTensor lam mu u hl hm hu k j
  have hP_cd : ∀ k : Fin 3, ContDiff ℝ (⊤ : ℕ∞) (fun y => φ y k) :=
    fun k => contDiff_coord hφ k
  have hP_cs : ∀ k : Fin 3, HasCompactSupport (fun y => φ y k) :=
    fun k => hasCompactSupport_coord hφs k
  have hP_ts : ∀ k : Fin 3, tsupport (fun y => φ y k) ⊆ Ω :=
    fun k => (tsupport_coord_subset k).trans hφts
  have hInt1 : ∀ k j : Fin 3, Integrable (fun x =>
      fderiv ℝ (fun y => stressTensor lam mu u y k j) x (coordVector j) * φ x k)
      (volume.restrict Ω) := by
    intro k j
    have hcont : Continuous (fun x =>
        fderiv ℝ (fun y => stressTensor lam mu u y k j) x (coordVector j) * φ x k) :=
      (((hS_cd k j).continuous_fderiv (by simp)).clm_apply continuous_const).mul
        (hP_cd k).continuous
    have hsupp : HasCompactSupport (fun x =>
        fderiv ℝ (fun y => stressTensor lam mu u y k j) x (coordVector j) * φ x k) :=
      (hP_cs k).mono (fun x hx => by
        simp only [Function.mem_support] at hx ⊢
        intro h0
        exact hx (by simp [h0]))
    exact (hcont.integrable_of_hasCompactSupport hsupp).integrableOn
  have hInt2 : ∀ k j : Fin 3, Integrable (fun x =>
      stressTensor lam mu u x k j * fderiv ℝ (fun y => φ y k) x (coordVector j))
      (volume.restrict Ω) := by
    intro k j
    have hcont : Continuous (fun x =>
        stressTensor lam mu u x k j * fderiv ℝ (fun y => φ y k) x (coordVector j)) :=
      (hS_cd k j).continuous.mul
        (((hP_cd k).continuous_fderiv (by simp)).clm_apply continuous_const)
    have hsupp : HasCompactSupport (fun x =>
        stressTensor lam mu u x k j * fderiv ℝ (fun y => φ y k) x (coordVector j)) :=
      (hP_cs k).of_isClosed_subset (isClosed_tsupport _)
        ((tsupport_mul_subset_right
          (f := fun x => stressTensor lam mu u x k j)
          (g := fun x => fderiv ℝ (fun y => φ y k) x (coordVector j))).trans
          (tsupport_fderiv_apply_subset (𝕜 := ℝ) (f := fun y => φ y k) (v := coordVector j)))
    exact (hcont.integrable_of_hasCompactSupport hsupp).integrableOn
  have hstep1 : ∫ x in Ω, inner ℝ (divStress lam mu u x) (φ x)
      = ∑ k, ∑ j, ∫ x in Ω,
          fderiv ℝ (fun y => stressTensor lam mu u y k j) x (coordVector j) * φ x k := by
    have hpt : ∀ x, inner ℝ (divStress lam mu u x) (φ x)
        = ∑ k, ∑ j,
            fderiv ℝ (fun y => stressTensor lam mu u y k j) x (coordVector j) * φ x k := by
      intro x
      rw [PiLp.inner_apply]
      simp only [divStress, WithLp.ofLp_toLp]
      apply Finset.sum_congr rfl
      intro k _
      rw [Real.inner_apply, Finset.sum_mul]
    rw [funext hpt]
    rw [integral_finsetSum (s := Finset.univ)
      (f := fun k x => ∑ j, fderiv ℝ (fun y => stressTensor lam mu u y k j) x (coordVector j)
        * φ x k) (fun k _ => integrable_finsetSum _ (fun j _ => hInt1 k j))]
    apply Finset.sum_congr rfl
    intro k _
    rw [integral_finsetSum (s := Finset.univ)
      (f := fun j x => fderiv ℝ (fun y => stressTensor lam mu u y k j) x (coordVector j)
        * φ x k) (fun j _ => hInt1 k j)]
  have hstep2 : ∀ k j : Fin 3, ∫ x in Ω,
      fderiv ℝ (fun y => stressTensor lam mu u y k j) x (coordVector j) * φ x k
      = - ∫ x in Ω,
          stressTensor lam mu u x k j * fderiv ℝ (fun y => φ y k) x (coordVector j) := by
    intro k j
    have h := integral_fderiv_mul_eq_neg_on Ω (fun y => φ y k) (hP_cd k) (hP_cs k) (hP_ts k)
      (fun y => stressTensor lam mu u y k j) (hS_cd k j) j
    calc ∫ x in Ω,
          fderiv ℝ (fun y => stressTensor lam mu u y k j) x (coordVector j) * φ x k
        = ∫ x in Ω,
            φ x k * fderiv ℝ (fun y => stressTensor lam mu u y k j) x (coordVector j) := by
          apply integral_congr_ae
          filter_upwards with x
          ring
      _ = - ∫ x in Ω,
            stressTensor lam mu u x k j * fderiv ℝ (fun y => φ y k) x (coordVector j) := by
          rw [h]
          ring
  have hstep3 : ∫ x in Ω, (lam x * divV u x * divV φ x
        + 2 * mu x * ∑ i, ∑ j,
            ((coordDeriv u j x i + coordDeriv u i x j) / 2)
            * ((coordDeriv φ j x i + coordDeriv φ i x j) / 2))
      = ∑ k, ∑ j, ∫ x in Ω,
          stressTensor lam mu u x k j * fderiv ℝ (fun y => φ y k) x (coordVector j) := by
    have hpt : ∀ x, (∑ k, ∑ j, stressTensor lam mu u x k j
          * fderiv ℝ (fun y => φ y k) x (coordVector j))
        = lam x * divV u x * divV φ x
          + 2 * mu x * ∑ i, ∑ j,
              ((coordDeriv u j x i + coordDeriv u i x j) / 2)
              * ((coordDeriv φ j x i + coordDeriv φ i x j) / 2) := by
      intro x
      rw [← sum_stress_mul_coordDeriv lam mu u φ x]
      apply Finset.sum_congr rfl
      intro k _
      apply Finset.sum_congr rfl
      intro j _
      rw [fderiv_coord_apply_fin φ (hφ.of_le (by simp)) j k x]
    rw [← funext hpt]
    rw [integral_finsetSum (s := Finset.univ)
      (f := fun k x => ∑ j, stressTensor lam mu u x k j
        * fderiv ℝ (fun y => φ y k) x (coordVector j))
      (fun k _ => integrable_finsetSum _ (fun j _ => hInt2 k j))]
    apply Finset.sum_congr rfl
    intro k _
    rw [integral_finsetSum (s := Finset.univ)
      (f := fun j x => stressTensor lam mu u x k j
        * fderiv ℝ (fun y => φ y k) x (coordVector j)) (fun j _ => hInt2 k j)]
  rw [hstep1]
  rw [Finset.sum_congr rfl (fun k _ => Finset.sum_congr rfl (fun j _ => hstep2 k j))]
  simp only [Finset.sum_neg_distrib]
  rw [← hstep3]

lemma contDiff_lamFromBulk (K0 G0 : X → ℝ)
    (hK : ContDiff ℝ (⊤ : ℕ∞) K0) (hG : ContDiff ℝ (⊤ : ℕ∞) G0) :
    ContDiff ℝ (⊤ : ℕ∞) (lamFromBulk K0 G0) := by
  have h1 : ContDiff ℝ (⊤ : ℕ∞) (fun x => 2 * G0 x / 3) := by
    have h := (hG.const_smul (2 : ℝ)).mul (contDiff_const (c := (1/3 : ℝ)))
    simpa [smul_eq_mul, div_eq_mul_inv, mul_assoc] using h
  exact hK.sub h1

theorem energy_eq_neg_integral_divStress_of_contDiff
    (Ω : Set X) (K0 G0 : X → ℝ)
    (hK : ContDiff ℝ (⊤ : ℕ∞) K0) (hG : ContDiff ℝ (⊤ : ℕ∞) G0)
    (u : X → V) (hu_cd : ContDiff ℝ (⊤ : ℕ∞) u)
    (hu : MemLp u 2 (volume.restrict Ω))
    (hud : ∀ i, MemLp (coordDeriv u i) 2 (volume.restrict Ω))
    (φ : X → V) (hφ_cd : ContDiff ℝ (⊤ : ℕ∞) φ)
    (hφ_s : HasCompactSupport φ) (hφ_ts : tsupport φ ⊆ Ω)
    (hφ : MemLp φ 2 (volume.restrict Ω))
    (hφd : ∀ i, MemLp (coordDeriv φ i) 2 (volume.restrict Ω)) :
    energy Ω K0 G0
      ⟨⟨hu.toLp u, fun i => (hud i).toLp (coordDeriv u i)⟩,
        subset_closure ⟨u, hu, hud, hu_cd, rfl, rfl⟩⟩
      ⟨⟨hφ.toLp φ, fun i => (hφd i).toLp (coordDeriv φ i)⟩,
        subset_closure (testJets_subset_smoothJets Ω
          ⟨φ, hφ, hφd, hφ_cd, hφ_s, hφ_ts, rfl, rfl⟩)⟩
    = - ∫ x in Ω, inner ℝ (divStress (lamFromBulk K0 G0) G0 u x) (φ x) := by
  classical
  have hdiv_u : (fun x => div Ω
      (⟨⟨hu.toLp u, fun i => (hud i).toLp (coordDeriv u i)⟩,
        subset_closure ⟨u, hu, hud, hu_cd, rfl, rfl⟩⟩ : H1 Ω) x)
      =ᵐ[volume.restrict Ω] divV u := by
    have h : ∀ i : Fin 3,
        (fun x => (((⟨hu.toLp u, fun i => (hud i).toLp (coordDeriv u i)⟩ : Ambient Ω).2 i) x) i)
          =ᵐ[volume.restrict Ω] fun x => (coordDeriv u i x) i := by
      intro i
      filter_upwards [(hud i).coeFn_toLp] with x hx
      exact congrArg (fun v : V => v i) hx
    filter_upwards [ae_all_iff.mpr h] with x hx
    simp only [div, divV]
    exact Finset.sum_congr rfl (fun i _ => hx i)
  have hdiv_φ : (fun x => div Ω
      (⟨⟨hφ.toLp φ, fun i => (hφd i).toLp (coordDeriv φ i)⟩,
        subset_closure (testJets_subset_smoothJets Ω
          ⟨φ, hφ, hφd, hφ_cd, hφ_s, hφ_ts, rfl, rfl⟩)⟩ : H1 Ω) x)
      =ᵐ[volume.restrict Ω] divV φ := by
    have h : ∀ i : Fin 3,
        (fun x => (((⟨hφ.toLp φ, fun i => (hφd i).toLp (coordDeriv φ i)⟩ : Ambient Ω).2 i) x) i)
          =ᵐ[volume.restrict Ω] fun x => (coordDeriv φ i x) i := by
      intro i
      filter_upwards [(hφd i).coeFn_toLp] with x hx
      exact congrArg (fun v : V => v i) hx
    filter_upwards [ae_all_iff.mpr h] with x hx
    simp only [div, divV]
    exact Finset.sum_congr rfl (fun i _ => hx i)
  have hstrain_u : ∀ i j : Fin 3, (fun x => strain Ω
      (⟨⟨hu.toLp u, fun i => (hud i).toLp (coordDeriv u i)⟩,
        subset_closure ⟨u, hu, hud, hu_cd, rfl, rfl⟩⟩ : H1 Ω) x i j)
      =ᵐ[volume.restrict Ω] fun x => (coordDeriv u j x i + coordDeriv u i x j) / 2 := by
    intro i j
    have h1 : (fun x => (((⟨hu.toLp u, fun i => (hud i).toLp (coordDeriv u i)⟩ : Ambient Ω).2 j) x) i)
        =ᵐ[volume.restrict Ω] fun x => (coordDeriv u j x) i := by
      filter_upwards [(hud j).coeFn_toLp] with x hx
      exact congrArg (fun v : V => v i) hx
    have h2 : (fun x => (((⟨hu.toLp u, fun i => (hud i).toLp (coordDeriv u i)⟩ : Ambient Ω).2 i) x) j)
        =ᵐ[volume.restrict Ω] fun x => (coordDeriv u i x) j := by
      filter_upwards [(hud i).coeFn_toLp] with x hx
      exact congrArg (fun v : V => v j) hx
    filter_upwards [h1, h2] with x hx1 hx2
    simp only [strain, hx1, hx2]
  have hstrain_φ : ∀ i j : Fin 3, (fun x => strain Ω
      (⟨⟨hφ.toLp φ, fun i => (hφd i).toLp (coordDeriv φ i)⟩,
        subset_closure (testJets_subset_smoothJets Ω
          ⟨φ, hφ, hφd, hφ_cd, hφ_s, hφ_ts, rfl, rfl⟩)⟩ : H1 Ω) x i j)
      =ᵐ[volume.restrict Ω] fun x => (coordDeriv φ j x i + coordDeriv φ i x j) / 2 := by
    intro i j
    have h1 : (fun x => (((⟨hφ.toLp φ, fun i => (hφd i).toLp (coordDeriv φ i)⟩ : Ambient Ω).2 j) x) i)
        =ᵐ[volume.restrict Ω] fun x => (coordDeriv φ j x) i := by
      filter_upwards [(hφd j).coeFn_toLp] with x hx
      exact congrArg (fun v : V => v i) hx
    have h2 : (fun x => (((⟨hφ.toLp φ, fun i => (hφd i).toLp (coordDeriv φ i)⟩ : Ambient Ω).2 i) x) j)
        =ᵐ[volume.restrict Ω] fun x => (coordDeriv φ i x) j := by
      filter_upwards [(hφd i).coeFn_toLp] with x hx
      exact congrArg (fun v : V => v j) hx
    filter_upwards [h1, h2] with x hx1 hx2
    simp only [strain, hx1, hx2]
  rw [energy]
  have hpt : (fun x => ((K0 x - 2 * G0 x / 3) * div Ω
        (⟨⟨hu.toLp u, fun i => (hud i).toLp (coordDeriv u i)⟩,
          subset_closure ⟨u, hu, hud, hu_cd, rfl, rfl⟩⟩ : H1 Ω) x * div Ω
        (⟨⟨hφ.toLp φ, fun i => (hφd i).toLp (coordDeriv φ i)⟩,
          subset_closure (testJets_subset_smoothJets Ω
            ⟨φ, hφ, hφd, hφ_cd, hφ_s, hφ_ts, rfl, rfl⟩)⟩ : H1 Ω) x
      + 2 * G0 x * ∑ i, ∑ j, strain Ω
          (⟨⟨hu.toLp u, fun i => (hud i).toLp (coordDeriv u i)⟩,
            subset_closure ⟨u, hu, hud, hu_cd, rfl, rfl⟩⟩ : H1 Ω) x i j * strain Ω
          (⟨⟨hφ.toLp φ, fun i => (hφd i).toLp (coordDeriv φ i)⟩,
            subset_closure (testJets_subset_smoothJets Ω
              ⟨φ, hφ, hφd, hφ_cd, hφ_s, hφ_ts, rfl, rfl⟩)⟩ : H1 Ω) x i j))
      =ᵐ[volume.restrict Ω]
      fun x => ((K0 x - 2 * G0 x / 3) * divV u x * divV φ x
        + 2 * G0 x * ∑ i, ∑ j,
            ((coordDeriv u j x i + coordDeriv u i x j) / 2)
            * ((coordDeriv φ j x i + coordDeriv φ i x j) / 2)) := by
    filter_upwards [hdiv_u, hdiv_φ,
      ae_all_iff.mpr (fun i => ae_all_iff.mpr (fun j => hstrain_u i j)),
      ae_all_iff.mpr (fun i => ae_all_iff.mpr (fun j => hstrain_φ i j))]
      with x hxu hxφ hsu hsφ
    rw [hxu, hxφ]
    have hsum : (∑ i, ∑ j, strain Ω
          (⟨⟨hu.toLp u, fun i => (hud i).toLp (coordDeriv u i)⟩,
            subset_closure ⟨u, hu, hud, hu_cd, rfl, rfl⟩⟩ : H1 Ω) x i j * strain Ω
          (⟨⟨hφ.toLp φ, fun i => (hφd i).toLp (coordDeriv φ i)⟩,
            subset_closure (testJets_subset_smoothJets Ω
              ⟨φ, hφ, hφd, hφ_cd, hφ_s, hφ_ts, rfl, rfl⟩)⟩ : H1 Ω) x i j)
        = ∑ i, ∑ j, ((coordDeriv u j x i + coordDeriv u i x j) / 2)
            * ((coordDeriv φ j x i + coordDeriv φ i x j) / 2) := by
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      rw [hsu i j, hsφ i j]
    rw [hsum]
  rw [integral_congr_ae hpt, integral_inner_divStress_eq_neg Ω (lamFromBulk K0 G0) G0 u φ
    hu_cd hφ_cd hφ_s hφ_ts (contDiff_lamFromBulk K0 G0 hK hG) hG]
  rw [neg_neg]
  rfl

lemma exists_contDiff_eq_one_on_ball {x : X} {U : Set X} (hU : U ∈ 𝓝 x) :
    ∃ (f : X → ℝ) (r : ℝ), 0 < r ∧ ContDiff ℝ (⊤ : ℕ∞) f ∧ HasCompactSupport f ∧
      tsupport f ⊆ U ∧ ∀ y : X, dist y x < r → f y = 1 := by
  obtain ⟨d, d_pos, hd⟩ := Metric.nhds_basis_closedBall.mem_iff.1 hU
  let c : ContDiffBump x :=
    { rIn := d / 2, rOut := d, rIn_pos := half_pos d_pos, rIn_lt_rOut := half_lt_self d_pos }
  have hsupp : Function.support c ⊆ Metric.ball x d := by
    rw [c.support_eq]
  have hts : tsupport c ⊆ Metric.closedBall x d :=
    closure_minimal (hsupp.trans Metric.ball_subset_closedBall) Metric.isClosed_closedBall
  refine ⟨c, d / 2, half_pos d_pos, c.contDiff, ?_, hts.trans hd, ?_⟩
  · exact IsCompact.of_isClosed_subset (isCompact_closedBall x d) (isClosed_tsupport _) hts
  · intro y hy
    exact c.one_of_mem_closedBall (Metric.mem_closedBall.mpr (le_of_lt hy))

lemma exists_contDiff_one_on_compact {K U : Set X} (hK : IsCompact K) (hU : IsOpen U)
    (hKU : K ⊆ U) :
    ∃ χ : X → ℝ, ContDiff ℝ (⊤ : ℕ∞) χ ∧ HasCompactSupport χ ∧ tsupport χ ⊆ U ∧
      ∀ x ∈ K, χ x = 1 := by
  have hpt : ∀ x : K, ∃ (f : X → ℝ) (r : ℝ), 0 < r ∧ ContDiff ℝ (⊤ : ℕ∞) f ∧
      HasCompactSupport f ∧ tsupport f ⊆ U ∧ ∀ y : X, dist y x.1 < r → f y = 1 :=
    fun x => exists_contDiff_eq_one_on_ball (hU.mem_nhds (hKU x.2))
  choose f r hr hf hfs hfts hfone using hpt
  have hcov : K ⊆ ⋃ x : K, Metric.ball x.1 (r x) := by
    intro y hy
    exact Set.mem_iUnion.mpr ⟨⟨y, hy⟩, Metric.mem_ball_self (hr ⟨y, hy⟩)⟩
  obtain ⟨t, ht⟩ := hK.elim_finite_subcover (fun x : K => Metric.ball x.1 (r x))
    (fun x => Metric.isOpen_ball) hcov
  have hsub : Function.support (fun y => 1 - ∏ x ∈ t, (1 - f x y))
      ⊆ ⋃ x ∈ t, tsupport (f x) := by
    intro y hy
    simp only [Function.mem_support, ne_eq] at hy
    have hp : (∏ x ∈ t, (1 - f x y)) ≠ 1 := fun h => hy (by rw [h]; ring)
    obtain ⟨x, hx, hx1⟩ : ∃ x ∈ t, (1 - f x y) ≠ 1 := by
      by_contra h
      push Not at h
      exact hp (Finset.prod_eq_one h)
    exact Set.mem_iUnion₂.mpr ⟨x, hx, subset_tsupport _ (by
      simp only [Function.mem_support, ne_eq]
      intro h0; exact hx1 (by rw [h0]; ring))⟩
  have hcomp : IsCompact (⋃ x ∈ t, tsupport (f x)) :=
    t.finite_toSet.isCompact_biUnion (fun x _ => hfs x)
  have hts : tsupport (fun y => 1 - ∏ x ∈ t, (1 - f x y)) ⊆ ⋃ x ∈ t, tsupport (f x) := by
    rw [tsupport]
    exact closure_minimal hsub (t.finite_toSet.isClosed_biUnion (fun x _ => isClosed_tsupport _))
  refine ⟨fun y => 1 - ∏ x ∈ t, (1 - f x y), ?_, ?_, ?_, ?_⟩
  · exact contDiff_const.sub (contDiff_prod fun x _ => contDiff_const.sub (hf x))
  · exact hcomp.of_isClosed_subset (isClosed_tsupport _) hts
  · exact hts.trans (Set.iUnion₂_subset fun x _ => hfts x)
  · intro y hy
    obtain ⟨i, hi, hiy⟩ := Set.mem_iUnion₂.mp (ht hy)
    have h1 : f i y = 1 := hfone i y hiy
    change (1 : ℝ) - ∏ x ∈ t, (1 - f x y) = 1
    rw [Finset.prod_eq_zero hi (by rw [h1]; ring)]
    ring

lemma contDiff_mul_of_contDiffOn {f g : X → ℝ} {U : Set X} (hU : IsOpen U)
    (hg : ContDiff ℝ (⊤ : ℕ∞) g) (hgts : tsupport g ⊆ U) (hf : ContDiffOn ℝ (⊤ : ℕ∞) f U) :
    ContDiff ℝ (⊤ : ℕ∞) (fun x => g x * f x) := by
  apply contDiff_of_contDiffOn_union_of_isOpen (s := U) (t := (tsupport g)ᶜ)
  · exact hg.contDiffOn.mul hf
  · apply ContDiffOn.congr contDiffOn_const
    intro x hx
    rw [image_eq_zero_of_notMem_tsupport hx, zero_mul]
  · apply eq_univ_iff_forall.mpr
    intro x
    by_cases hx : x ∈ U
    · exact Or.inl hx
    · exact Or.inr (fun h => hx (hgts h))
  · exact hU
  · exact (isClosed_tsupport g).isOpen_compl

theorem energy_eq_neg_integral_divStress
    (Ω : Set X) (_hΩ : Domain Ω) (K0 G0 : X → ℝ) (hKG : Admissible Ω K0 G0)
    (u : X → V) (hu_cd : ContDiff ℝ (⊤ : ℕ∞) u)
    (hu : MemLp u 2 (volume.restrict Ω))
    (hud : ∀ i, MemLp (coordDeriv u i) 2 (volume.restrict Ω))
    (φ : X → V) (hφ_cd : ContDiff ℝ (⊤ : ℕ∞) φ)
    (hφ_s : HasCompactSupport φ) (hφ_ts : tsupport φ ⊆ Ω)
    (hφ : MemLp φ 2 (volume.restrict Ω))
    (hφd : ∀ i, MemLp (coordDeriv φ i) 2 (volume.restrict Ω)) :
    energy Ω K0 G0
      ⟨⟨hu.toLp u, fun i => (hud i).toLp (coordDeriv u i)⟩,
        subset_closure ⟨u, hu, hud, hu_cd, rfl, rfl⟩⟩
      ⟨⟨hφ.toLp φ, fun i => (hφd i).toLp (coordDeriv φ i)⟩,
        subset_closure (testJets_subset_smoothJets Ω
          ⟨φ, hφ, hφd, hφ_cd, hφ_s, hφ_ts, rfl, rfl⟩)⟩
    = - ∫ x in Ω, inner ℝ (divStress (lamFromBulk K0 G0) G0 u x) (φ x) := by
  classical
  obtain ⟨UK, hUKo, hUKc, hKcont⟩ := hKG.1
  obtain ⟨UG, hUGo, hUGc, hGcont⟩ := hKG.2.1
  let U : Set X := UK ∩ UG
  have hUo : IsOpen U := hUKo.inter hUGo
  have hUc : closure Ω ⊆ U := fun x hx => ⟨hUKc hx, hUGc hx⟩
  have hφU : tsupport φ ⊆ U := hφ_ts.trans (subset_closure.trans hUc)
  obtain ⟨χ, hχ_cd, hχ_cs, hχ_ts, hχ_one⟩ :=
    exists_contDiff_one_on_compact hφ_s.isCompact hUo hφU
  have hK' : ContDiff ℝ (⊤ : ℕ∞) (fun x => χ x * K0 x) :=
    contDiff_mul_of_contDiffOn hUo hχ_cd hχ_ts (hKcont.mono inter_subset_left)
  have hG' : ContDiff ℝ (⊤ : ℕ∞) (fun x => χ x * G0 x) :=
    contDiff_mul_of_contDiffOn hUo hχ_cd hχ_ts (hGcont.mono inter_subset_right)
  set χK : X → ℝ := fun x => χ x * K0 x with hχK
  set χG : X → ℝ := fun x => χ x * G0 x with hχG
  set uH1 : H1 Ω :=
    ⟨⟨hu.toLp u, fun i => (hud i).toLp (coordDeriv u i)⟩,
      subset_closure ⟨u, hu, hud, hu_cd, rfl, rfl⟩⟩ with huH1
  set φH1 : H1 Ω :=
    ⟨⟨hφ.toLp φ, fun i => (hφd i).toLp (coordDeriv φ i)⟩,
      subset_closure (testJets_subset_smoothJets Ω
        ⟨φ, hφ, hφd, hφ_cd, hφ_s, hφ_ts, rfl, rfl⟩)⟩ with hφH1
  have hdiv_φ : (fun x => div Ω φH1 x) =ᵐ[volume.restrict Ω] divV φ := by
    have h : ∀ i : Fin 3, (fun x => ((φH1.val.2 i) x) i)
        =ᵐ[volume.restrict Ω] fun x => (coordDeriv φ i x) i := by
      intro i
      filter_upwards [(hφd i).coeFn_toLp] with x hx
      exact congrArg (fun v : V => v i) hx
    filter_upwards [ae_all_iff.mpr h] with x hx
    simp only [div, divV]
    exact Finset.sum_congr rfl (fun i _ => hx i)
  have hstrain_φ : ∀ i j : Fin 3, (fun x => strain Ω φH1 x i j)
      =ᵐ[volume.restrict Ω] fun x => (coordDeriv φ j x i + coordDeriv φ i x j) / 2 := by
    intro i j
    have h1 : (fun x => (φH1.val.2 j x) i)
        =ᵐ[volume.restrict Ω] fun x => (coordDeriv φ j x) i := by
      filter_upwards [(hφd j).coeFn_toLp] with x hx
      exact congrArg (fun v : V => v i) hx
    have h2 : (fun x => (φH1.val.2 i x) j)
        =ᵐ[volume.restrict Ω] fun x => (coordDeriv φ i x) j := by
      filter_upwards [(hφd i).coeFn_toLp] with x hx
      exact congrArg (fun v : V => v j) hx
    filter_upwards [h1, h2] with x hx1 hx2
    simp only [strain, hx1, hx2]
  have hEnergy : energy Ω K0 G0 uH1 φH1 = energy Ω χK χG uH1 φH1 := by
    rw [energy, energy]
    apply integral_congr_ae
    filter_upwards [hdiv_φ,
      ae_all_iff.mpr (fun i => ae_all_iff.mpr (fun j => hstrain_φ i j))]
      with x hxφ hsφ
    by_cases hx : x ∈ tsupport φ
    · simp only [hχK, hχG, hχ_one x hx, one_mul]
    · have hx' : x ∉ tsupport φ := hx
      have hdφ : divV φ x = 0 := by
        simp only [divV]
        apply Finset.sum_eq_zero
        intro i _
        have h0 : fderiv ℝ φ x (coordVector i) = 0 :=
          coordDeriv_eq_zero_of_not_mem_tsupport hx' i
        rw [h0]
        simp
      have hstrφ : ∀ i j, (coordDeriv φ j x i + coordDeriv φ i x j) / 2 = 0 := by
        intro i j
        have h0 : coordDeriv φ j x = 0 :=
          coordDeriv_eq_zero_of_not_mem_tsupport hx' j
        have h1 : coordDeriv φ i x = 0 :=
          coordDeriv_eq_zero_of_not_mem_tsupport hx' i
        rw [h0, h1]
        simp
      have hS : ∀ a : Fin 3 → Fin 3 → ℝ,
          (∑ i, ∑ j, a i j * strain Ω φH1 x i j) = 0 := by
        intro a
        apply Finset.sum_eq_zero
        intro i _
        apply Finset.sum_eq_zero
        intro j _
        rw [hsφ i j, hstrφ i j, mul_zero]
      have hS' : (∑ i, ∑ j, strain Ω uH1 x i j * strain Ω φH1 x i j) = 0 :=
        hS (fun i j => strain Ω uH1 x i j)
      rw [hxφ, hdφ, hS']
      simp
  have hIntEq : ∫ x in Ω, inner ℝ (divStress (lamFromBulk K0 G0) G0 u x) (φ x)
      = ∫ x in Ω, inner ℝ (divStress (lamFromBulk χK χG) χG u x) (φ x) := by
    apply integral_congr_ae
    filter_upwards with x
    by_cases hx : φ x = 0
    · simp [hx]
    · have hxsupp : x ∈ Function.support φ := hx
      have hopen : Function.support φ ∈ 𝓝 x := by
        have ho : IsOpen (Function.support φ) := by
          have hsupp : Function.support φ = φ ⁻¹' ({0}ᶜ : Set V) := rfl
          rw [hsupp]
          exact isClosed_singleton.isOpen_compl.preimage hφ_cd.continuous
        exact ho.mem_nhds hxsupp
      have hχ1 : χ =ᶠ[𝓝 x] 1 := by
        filter_upwards [hopen] with y hy
        exact hχ_one y (subset_tsupport φ hy)
      have hKx : χK =ᶠ[𝓝 x] K0 := by
        filter_upwards [hχ1] with y hy
        show χ y * K0 y = K0 y
        rw [hy]
        simp
      have hGx : χG =ᶠ[𝓝 x] G0 := by
        filter_upwards [hχ1] with y hy
        show χ y * G0 y = G0 y
        rw [hy]
        simp
      have hlamx : lamFromBulk χK χG =ᶠ[𝓝 x] lamFromBulk K0 G0 := by
        filter_upwards [hKx, hGx] with y h1 h2
        simp only [lamFromBulk, h1, h2]
      have hstress : ∀ k j : Fin 3,
          (fun y => stressTensor (lamFromBulk χK χG) χG u y k j)
            =ᶠ[𝓝 x] (fun y => stressTensor (lamFromBulk K0 G0) G0 u y k j) := by
        intro k j
        filter_upwards [hlamx, hGx] with y h1 h2
        simp only [stressTensor, h1, h2]
      have hdiv : divStress (lamFromBulk χK χG) χG u x
          = divStress (lamFromBulk K0 G0) G0 u x := by
        apply withLp_ext_coord
        intro k
        simp only [divStress, WithLp.ofLp_toLp]
        apply Finset.sum_congr rfl
        intro j _
        rw [(hstress k j).fderiv_eq]
      rw [hdiv]
  rw [hEnergy, hIntEq]
  exact energy_eq_neg_integral_divStress_of_contDiff Ω χK χG hK' hG' u hu_cd hu hud φ
    hφ_cd hφ_s hφ_ts hφ hφd

theorem weakSolution_of_divStress_eq_zero
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ) (hKG : Admissible Ω K0 G0)
    (u : X → V) (hu_cd : ContDiff ℝ (⊤ : ℕ∞) u)
    (hu : MemLp u 2 (volume.restrict Ω))
    (hud : ∀ i, MemLp (coordDeriv u i) 2 (volume.restrict Ω))
    (hdiv0 : ∀ x ∈ Ω, divStress (lamFromBulk K0 G0) G0 u x = 0) :
    WeakSolution Ω K0 G0
      ⟨⟨hu.toLp u, fun i => (hud i).toLp (coordDeriv u i)⟩,
        subset_closure ⟨u, hu, hud, hu_cd, rfl, rfl⟩⟩ := by
  classical
  set uH1 : H1 Ω :=
    ⟨⟨hu.toLp u, fun i => (hud i).toLp (coordDeriv u i)⟩,
      subset_closure ⟨u, hu, hud, hu_cd, rfl, rfl⟩⟩ with huH1
  intro v hv
  have hcont : Continuous (fun w : H1 Ω => energy Ω K0 G0 uH1 w) :=
    energy_continuousOn_right Ω hΩ K0 G0 hKG uH1
  rw [HasZeroTrace] at hv
  rw [mem_closure_iff_seq_limit] at hv
  obtain ⟨j, hjmem, hjtend⟩ := hv
  let vn : ℕ → H1 Ω := fun n =>
    ⟨j n, closure_mono (testJets_subset_smoothJets Ω) (subset_closure (hjmem n))⟩
  have hvn_tend : Tendsto vn atTop (𝓝 v) := by
    rw [tendsto_subtype_rng]
    exact hjtend
  have hvn_energy : ∀ n, energy Ω K0 G0 uH1 (vn n) = 0 := by
    intro n
    obtain ⟨f, hf, hd, hfc, hcs, hts, hj1, hj2⟩ := hjmem n
    have h1 := energy_eq_neg_integral_divStress Ω hΩ K0 G0 hKG u hu_cd hu hud f hfc hcs
      hts hf hd
    have hvn_eq : vn n = ⟨⟨hf.toLp f, fun i => (hd i).toLp (coordDeriv f i)⟩,
        subset_closure (testJets_subset_smoothJets Ω ⟨f, hf, hd, hfc, hcs, hts, rfl, rfl⟩)⟩ := by
      apply Subtype.ext
      apply Prod.ext
      · exact hj1
      · funext i
        exact congrFun hj2 i
    rw [hvn_eq, h1]
    have h0 : ∫ x in Ω, inner ℝ (divStress (lamFromBulk K0 G0) G0 u x) (f x) = 0 := by
      apply integral_eq_zero_of_ae
      filter_upwards [ae_restrict_mem hΩ.1.measurableSet] with x hx
      rw [hdiv0 x hx]
      simp
    rw [h0, neg_zero]
  have htend_energy : Tendsto (fun n => energy Ω K0 G0 uH1 (vn n)) atTop
      (𝓝 (energy Ω K0 G0 uH1 v)) :=
    (hcont.tendsto v).comp hvn_tend
  have hzero_tend : Tendsto (fun n => energy Ω K0 G0 uH1 (vn n)) atTop (𝓝 0) := by
    simpa only [hvn_energy] using tendsto_const_nhds
  exact tendsto_nhds_unique htend_energy hzero_tend

theorem mu_mul_inv_sqrt_sq (mu : ℝ) (h : 0 < mu) : mu * (mu ^ (-1/2 : ℝ)) ^ 2 = 1 := by
  rw [← Real.rpow_natCast]
  rw [← Real.rpow_mul (le_of_lt h)]
  have hexp : (-1/2 : ℝ) * ((2 : ℕ) : ℝ) = -1 := by norm_num
  rw [hexp, Real.rpow_neg_one, mul_inv_cancel₀ (ne_of_gt h)]

end

end Tev.L01.Continuum.Calderon
