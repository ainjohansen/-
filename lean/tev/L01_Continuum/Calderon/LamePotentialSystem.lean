import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.LameOperatorIdentities
import tev.L01_Continuum.Calderon.LameSystemReduction
import tev.L01_Continuum.Calderon.LameVectorGauge

/-!
# Шаг 4D-8: бездефектная потенциальная редукция `u = μ^{-1/2} v + ∇φ`

Этот файл реализует потенциальную редукцию Накамуры -- Ульмана для системы
Ламэ: неизвестное поле `u` раскладывается как

`u = μ^{-1/2} v + ∇φ`,

где `v : X → V` и `φ : X → ℝ` — независимые потенциалы. В отличие от пары
`(v, θ̃)` из `LameCoupledSystem.lean`, здесь нет связи `θ̃ = (λ/μ + 2) div u`:
четыре потенциала независимы, и любое решение получающейся `4×4`-системы
автоматически даёт `divStress λ μ u = 0` (нулевая невязка связи).

## Содержание

* `gradDiv_gradS`, `laplaceV_gradS` — коммутация `∇` с `Δ`:
  `∇(div ∇φ) = ∇(Δφ)` и `Δ(∇φ) = ∇(Δφ)`;
* `divStress_gradS_expansion` — разложение `divStress λ μ (∇φ)`:
  главная часть собирается в `∇((λ+2μ) Δφ)`, а поправки содержат только
  `Δφ` и `∇φ` (никаких третьих производных `φ`, то есть нет `∇(Δφ)`);
* `logMu`, `S_pot` — скалярная калибровочная функция потенциальной системы
  (`S_pot = 0` — уравнение для `φ` с главной частью `Δφ`);
* `hessMulGrad` и `PotentialSystemV` — векторное уравнение для `v`
  (главная часть `Δv` плюс члены первого и нулевого порядка);
* `muInvSqrt_divStress_eq_gradS_S_pot_add` — точное тождество
  `μ^{-1/2} divStress λ μ u = ∇(S_pot) + PotentialSystemV`: градиент `S_pot`
  сокращает все третьи производные `∇(Δφ)` и все вторые перекрёстные
  `∇(div v)`;
* `lame_divStress_zero_of_potential_system` — главная теорема: решение
  потенциальной системы даёт `divStress λ μ u = 0`;
* `weakSolution_of_potential_system` — следствие `WeakSolution Ω K₀ G₀`.

Обозначения: `X = ℝ³` (`EuclideanSpace ℝ (Fin 3)`), `V = X`,
`coordDeriv u i x = ∂ᵢu(x)`, `divV u = ∑ᵢ ∂ᵢuᵢ`, `gradS γ = ∇γ`,
`laplaceS γ = Δγ`, `laplaceV u = Δu`, `gradDiv u = ∇(div u)`,
`strainGradMul u μ = ε(u) ∇μ`.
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

/-! ### 1. Симметрия второй производной для произвольного нормированного пространства -/

/-- Симметрия второй производной (общая версия для любого банахова пространства
значений). -/
lemma second_deriv_symm' {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    (u : X → F) (hu : ContDiff ℝ 2 u) (x v w : X) :
    fderiv ℝ (fderiv ℝ u) x v w = fderiv ℝ (fderiv ℝ u) x w v := by
  have h := (hu.contDiffAt (x := x)).isSymmSndFDerivAt (𝕜 := ℝ) (n := 2) (by simp)
  exact h v w

/-! ### 2. Градиент: линейность и правило произведения -/

lemma gradS_add (f g : X → ℝ) (x : X) (hf : ContDiff ℝ 1 f) (hg : ContDiff ℝ 1 g) :
    gradS (fun y => f y + g y) x = gradS f x + gradS g x := by
  apply withLp_ext_coord
  intro k
  rw [gradS_apply, fderiv_fun_add ((hf.differentiable one_ne_zero).differentiableAt)
    ((hg.differentiable one_ne_zero).differentiableAt), add_apply, WithLp.ofLp_add,
    Pi.add_apply, gradS_apply, gradS_apply]

lemma gradS_const_mul (c : ℝ) (f : X → ℝ) (x : X) (hf : ContDiff ℝ 1 f) :
    gradS (fun y => c * f y) x = c • gradS f x := by
  apply withLp_ext_coord
  intro k
  rw [gradS_apply, fderiv_const_mul ((hf.differentiable one_ne_zero).differentiableAt) c,
    smul_apply, smul_eq_mul, WithLp.ofLp_smul, Pi.smul_apply, smul_eq_mul, gradS_apply]

lemma gradS_neg (f : X → ℝ) (x : X) (hf : ContDiff ℝ 1 f) :
    gradS (fun y => -f y) x = -gradS f x := by
  have h : (fun y => -f y) = fun y => (-1 : ℝ) * f y := by
    funext y
    ring
  rw [h, gradS_const_mul (-1) f x hf]
  simp

lemma gradS_sub (f g : X → ℝ) (x : X) (hf : ContDiff ℝ 1 f) (hg : ContDiff ℝ 1 g) :
    gradS (fun y => f y - g y) x = gradS f x - gradS g x := by
  apply withLp_ext_coord
  intro k
  rw [gradS_apply, fderiv_fun_sub ((hf.differentiable one_ne_zero).differentiableAt)
    ((hg.differentiable one_ne_zero).differentiableAt), sub_apply, WithLp.ofLp_sub,
    Pi.sub_apply, gradS_apply, gradS_apply]

lemma gradS_of_const (c : ℝ) (x : X) : gradS (fun _ => c) x = 0 := by
  apply withLp_ext_coord
  intro k
  rw [gradS_apply]
  simp

/-- Правило произведения для градиента: `∇(fg) = f ∇g + g ∇f`. -/
lemma gradS_mul (f g : X → ℝ) (x : X) (hf : ContDiff ℝ 1 f) (hg : ContDiff ℝ 1 g) :
    gradS (fun y => f y * g y) x = f x • gradS g x + g x • gradS f x := by
  apply withLp_ext_coord
  intro k
  rw [gradS_apply, fderiv_fun_mul ((hf.differentiable one_ne_zero).differentiableAt)
    ((hg.differentiable one_ne_zero).differentiableAt)]
  simp only [add_apply, WithLp.ofLp_add, Pi.add_apply, WithLp.ofLp_smul, Pi.smul_apply,
    smul_apply, smul_eq_mul, gradS_apply]

/-! ### 3. Гладкость `∇φ` и `Δφ` -/

lemma contDiff_gradS (φ : X → ℝ) (hφ : ContDiff ℝ 3 φ) : ContDiff ℝ 2 (gradS φ) := by
  have h : gradS φ = fun y => ∑ i, (fderiv ℝ φ y (coordVector i)) • coordVector i := rfl
  rw [h]
  apply ContDiff.sum
  intro i _
  exact ((hφ.fderiv_right (m := 2) (by norm_num)).clm_apply contDiff_const).smul
    contDiff_const

lemma contDiff_fderiv_coord (φ : X → ℝ) (hφ : ContDiff ℝ 3 φ) (k : Fin 3) :
    ContDiff ℝ 2 (fun y => fderiv ℝ φ y (coordVector k)) :=
  (hφ.fderiv_right (m := 2) (by norm_num)).clm_apply contDiff_const

lemma contDiff_gradS_top (φ : X → ℝ) (hφ : ContDiff ℝ (⊤ : ℕ∞) φ) :
    ContDiff ℝ (⊤ : ℕ∞) (gradS φ) := by
  have h : gradS φ = fun y => ∑ i, (fderiv ℝ φ y (coordVector i)) • coordVector i := rfl
  rw [h]
  apply ContDiff.sum
  intro i _
  exact ((hφ.fderiv_right (m := (⊤ : ℕ∞)) (by simp)).clm_apply contDiff_const).smul contDiff_const

lemma contDiff_laplaceS (φ : X → ℝ) (hφ : ContDiff ℝ 3 φ) : ContDiff ℝ 1 (laplaceS φ) := by
  have h : laplaceS φ = fun y => ∑ i, fderiv ℝ (fun z => fderiv ℝ φ z (coordVector i)) y
      (coordVector i) := rfl
  rw [h]
  apply ContDiff.sum
  intro i _
  have h1 : ContDiff ℝ 2 (fun z => fderiv ℝ φ z (coordVector i)) :=
    contDiff_fderiv_coord φ hφ i
  exact (h1.fderiv_right (m := 1) (by norm_num)).clm_apply contDiff_const

/-! ### 4. Коммутация градиента с дивергенцией и лапласианом -/

/-- `∇(div ∇φ) = ∇(Δφ)`. -/
lemma gradDiv_gradS (φ : X → ℝ) (x : X) (hφ : ContDiff ℝ 2 φ) :
    gradDiv (gradS φ) x = gradS (laplaceS φ) x := by
  have h : gradDiv (gradS φ) = gradS (divV (gradS φ)) := rfl
  rw [h, show divV (gradS φ) = laplaceS φ from funext (fun y => divV_gradS φ y hφ)]

/-- Циклическая симметрия третьей производной: `∂ᵢ(∂ⱼ∂ₖφ) = ∂ₖ(∂ᵢ∂ⱼφ)`. -/
lemma fderiv3_cyclic (φ : X → ℝ) (hφ : ContDiff ℝ 3 φ) (x : X) (i j k : Fin 3) :
    fderiv ℝ (fun y => fderiv ℝ (fderiv ℝ φ) y (coordVector j) (coordVector k)) x (coordVector i)
      = fderiv ℝ (fun y => fderiv ℝ (fderiv ℝ φ) y (coordVector i) (coordVector j)) x
        (coordVector k) := by
  have hφ2 : ContDiff ℝ 2 φ := hφ.of_le (by norm_num)
  have hu : ContDiff ℝ 2 (fun y => fderiv ℝ φ y (coordVector j)) :=
    contDiff_fderiv_coord φ hφ j
  have h := second_deriv_symm' (fun y => fderiv ℝ φ y (coordVector j)) hu x
    (coordVector i) (coordVector k)
  have key : ∀ a b : Fin 3,
      fderiv ℝ (fderiv ℝ (fun y => fderiv ℝ φ y (coordVector j))) x
          (coordVector a) (coordVector b)
        = fderiv ℝ (fun y => fderiv ℝ (fderiv ℝ φ) y (coordVector b) (coordVector j)) x
          (coordVector a) := by
    intro a b
    have h1 : fderiv ℝ (fun y => fderiv ℝ (fun z => fderiv ℝ φ z (coordVector j)) y
          (coordVector b)) x
        = (fderiv ℝ (fderiv ℝ (fun y => fderiv ℝ φ y (coordVector j))) x).flip
          (coordVector b) :=
      (hasFDerivAt_fderiv_apply_two (fun y => fderiv ℝ φ y (coordVector j)) hu
        (coordVector b) x).fderiv
    have h2 : fderiv ℝ (fderiv ℝ (fun y => fderiv ℝ φ y (coordVector j))) x
          (coordVector a) (coordVector b)
        = fderiv ℝ (fun y => fderiv ℝ (fun z => fderiv ℝ φ z (coordVector j)) y
          (coordVector b)) x (coordVector a) := by
      rw [h1, ContinuousLinearMap.flip_apply]
    rw [h2]
    have h3 : (fun y => fderiv ℝ (fun z => fderiv ℝ φ z (coordVector j)) y (coordVector b))
        = fun y => fderiv ℝ (fderiv ℝ φ) y (coordVector b) (coordVector j) := by
      funext y
      rw [show fderiv ℝ (fun z => fderiv ℝ φ z (coordVector j)) y
          = (fderiv ℝ (fderiv ℝ φ) y).flip (coordVector j)
          from (hasFDerivAt_fderiv_apply_two φ hφ2 (coordVector j) y).fderiv]
      rw [ContinuousLinearMap.flip_apply]
    rw [h3]
  rw [key i k, key k i] at h
  rw [show (fun y => fderiv ℝ (fderiv ℝ φ) y (coordVector k) (coordVector j))
      = (fun y => fderiv ℝ (fderiv ℝ φ) y (coordVector j) (coordVector k))
      from funext (fun y => second_deriv_symm' φ hφ2 y (coordVector k) (coordVector j))] at h
  exact h

/-- `Δ(∇φ) = ∇(Δφ)`. -/
lemma laplaceV_gradS (φ : X → ℝ) (x : X) (hφ : ContDiff ℝ 3 φ) :
    laplaceV (gradS φ) x = gradS (laplaceS φ) x := by
  have hφ2 : ContDiff ℝ 2 φ := hφ.of_le (by norm_num)
  apply withLp_ext_coord
  intro k
  rw [laplaceV_apply, gradS_apply]
  have hcoord : ∀ i : Fin 3, (fun y => coordDeriv (gradS φ) i y k)
      = fun y => fderiv ℝ (fun z => fderiv ℝ φ z (coordVector k)) y (coordVector i) := by
    intro i
    funext y
    show fderiv ℝ (gradS φ) y (coordVector i) k = _
    rw [fderiv_coord_apply' (gradS φ) (differentiableAt_gradS φ hφ2 y) k (coordVector i)]
    rw [show (fun z => gradS φ z k) = fun z => fderiv ℝ φ z (coordVector k)
      from funext (fun z => gradS_apply φ z k)]
  have hflip : ∀ i j : Fin 3,
      (fun y => fderiv ℝ (fun z => fderiv ℝ φ z (coordVector j)) y (coordVector i))
        = fun y => fderiv ℝ (fderiv ℝ φ) y (coordVector i) (coordVector j) := by
    intro i j
    funext y
    rw [show fderiv ℝ (fun z => fderiv ℝ φ z (coordVector j)) y
        = (fderiv ℝ (fderiv ℝ φ) y).flip (coordVector j)
        from (hasFDerivAt_fderiv_apply_two φ hφ2 (coordVector j) y).fderiv]
    rw [ContinuousLinearMap.flip_apply]
  have hLHS : (∑ i, fderiv ℝ (fun y => coordDeriv (gradS φ) i y k) x (coordVector i))
      = ∑ i, fderiv ℝ (fun y => fderiv ℝ (fderiv ℝ φ) y (coordVector i) (coordVector k)) x
        (coordVector i) := by
    apply Finset.sum_congr rfl
    intro i _
    rw [hcoord i, hflip i k]
  have hlap : laplaceS φ = fun y =>
      ∑ i, fderiv ℝ (fun z => fderiv ℝ φ z (coordVector i)) y (coordVector i) := rfl
  have hsum : fderiv ℝ (fun y =>
      ∑ i, fderiv ℝ (fun z => fderiv ℝ φ z (coordVector i)) y (coordVector i)) x
      = ∑ i, fderiv ℝ (fun y =>
        fderiv ℝ (fun z => fderiv ℝ φ z (coordVector i)) y (coordVector i)) x := by
    rw [fderiv_fun_sum]
    intro i _
    exact differentiableAt_fderiv_coord _ (contDiff_fderiv_coord φ hφ i) i x
  have hRHS : fderiv ℝ (laplaceS φ) x (coordVector k)
      = ∑ i, fderiv ℝ (fun y => fderiv ℝ (fderiv ℝ φ) y (coordVector i) (coordVector i)) x
        (coordVector k) := by
    rw [hlap, hsum, sum_apply]
    apply Finset.sum_congr rfl
    intro i _
    rw [hflip i i]
  rw [hLHS, hRHS]
  exact Finset.sum_congr rfl (fun i _ => fderiv3_cyclic φ hφ x i i k)

/-! ### 5. Разложение `divStress λ μ (∇φ)` без третьих производных `φ` -/

/-- Разложение `divStress λ μ (∇φ)`: главная часть собирается в `∇((λ+2μ) Δφ)`,
а поправки содержат только `Δφ` и `∇φ` (нет `∇(Δφ)`, то есть нет третьих
производных `φ`). -/
theorem divStress_gradS_expansion (lam mu : X → ℝ) (φ : X → ℝ) (x : X)
    (hφ : ContDiff ℝ 3 φ) (hl : ContDiff ℝ 2 lam) (hm : ContDiff ℝ 2 mu) :
    divStress lam mu (gradS φ) x
      = gradS (fun y => (lam y + 2 * mu y) * laplaceS φ y) x
        - (2 * laplaceS φ x) • gradS mu x
        + 2 • strainGradMul (gradS φ) mu x := by
  have hφ2 : ContDiff ℝ 2 φ := hφ.of_le (by norm_num)
  have hl1 : ContDiff ℝ 1 lam := hl.of_le (by norm_num)
  have hm1 : ContDiff ℝ 1 mu := hm.of_le (by norm_num)
  have hg2 : ContDiff ℝ 2 (gradS φ) := contDiff_gradS φ hφ
  have hΔ1 : ContDiff ℝ 1 (laplaceS φ) := contDiff_laplaceS φ hφ
  have hL2 : ContDiff ℝ 1 (fun y => lam y + 2 * mu y) :=
    hl1.add (contDiff_two_mul mu hm1)
  have h2m : ContDiff ℝ 1 (fun y => 2 * mu y) := contDiff_two_mul mu hm1
  rw [lame_divStress_expansion lam mu (gradS φ) x hg2 hl1 hm1,
    divV_gradS φ x hφ2, laplaceV_gradS φ x hφ, gradDiv_gradS φ x hφ2,
    gradS_mul (fun y => lam y + 2 * mu y) (laplaceS φ) x hL2 hΔ1,
    gradS_add lam (fun y => 2 * mu y) x hl1 h2m, gradS_const_mul 2 mu x hm1]
  module

/-! ### 6. Аддитивность операторов по полю `u` -/

lemma contDiff_divV_of_two (F : X → V) (hF : ContDiff ℝ 2 F) : ContDiff ℝ 1 (divV F) := by
  have h : divV F = fun y => ∑ i, (fderiv ℝ F y (coordVector i)) i := rfl
  rw [h]
  apply ContDiff.sum
  intro i _
  have h1 : ContDiff ℝ 1 (fun y => fderiv ℝ F y (coordVector i)) :=
    (hF.fderiv_right (m := 1) (by norm_num)).clm_apply contDiff_const
  exact (projX i).contDiff.comp h1

lemma laplaceV_add (F G : X → V) (x : X) (hF : ContDiff ℝ 2 F) (hG : ContDiff ℝ 2 G) :
    laplaceV (fun y => F y + G y) x = laplaceV F x + laplaceV G x := by
  apply withLp_ext_coord
  intro k
  have h4 : (laplaceV F x + laplaceV G x) k = laplaceV F x k + laplaceV G x k := by
    rw [WithLp.ofLp_add, Pi.add_apply]
  rw [h4, laplaceV_apply, laplaceV_apply, laplaceV_apply]
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  have hfun : (fun y => coordDeriv (fun z => F z + G z) i y k)
      = fun y => coordDeriv F i y k + coordDeriv G i y k := by
    funext y
    show fderiv ℝ (F + G) y (coordVector i) k
      = fderiv ℝ F y (coordVector i) k + fderiv ℝ G y (coordVector i) k
    rw [fderiv_add ((hF.differentiable (by norm_num)).differentiableAt)
      ((hG.differentiable (by norm_num)).differentiableAt)]
    rfl
  rw [hfun, fderiv_fun_add (differentiableAt_coordDeriv F hF i k x)
    (differentiableAt_coordDeriv G hG i k x), add_apply]

lemma gradDiv_add (F G : X → V) (x : X) (hF : ContDiff ℝ 2 F) (hG : ContDiff ℝ 2 G) :
    gradDiv (fun y => F y + G y) x = gradDiv F x + gradDiv G x := by
  have h : gradDiv (fun y => F y + G y) = gradS (divV (fun y => F y + G y)) := rfl
  rw [h, show divV (fun y => F y + G y) = fun y => divV F y + divV G y from
    funext (fun y => divV_add F G y (hF.differentiable (by norm_num)).differentiableAt
      (hG.differentiable (by norm_num)).differentiableAt),
    gradS_add (divV F) (divV G) x (contDiff_divV_of_two F hF) (contDiff_divV_of_two G hG)]
  rfl

lemma strainGradMul_add (F G : X → V) (mu : X → ℝ) (x : X)
    (hF : ContDiff ℝ 2 F) (hG : ContDiff ℝ 2 G) :
    strainGradMul (fun y => F y + G y) mu x = strainGradMul F mu x + strainGradMul G mu x := by
  apply withLp_ext_coord
  intro k
  have h4 : (strainGradMul F mu x + strainGradMul G mu x) k
      = strainGradMul F mu x k + strainGradMul G mu x k := by
    rw [WithLp.ofLp_add, Pi.add_apply]
  rw [h4, strainGradMul_apply, strainGradMul_apply, strainGradMul_apply]
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro j _
  have h1 : coordDeriv (fun z => F z + G z) j x k = coordDeriv F j x k + coordDeriv G j x k := by
    show fderiv ℝ (F + G) x (coordVector j) k
      = fderiv ℝ F x (coordVector j) k + fderiv ℝ G x (coordVector j) k
    rw [fderiv_add ((hF.differentiable (by norm_num)).differentiableAt)
      ((hG.differentiable (by norm_num)).differentiableAt)]
    rfl
  have h2 : coordDeriv (fun z => F z + G z) k x j = coordDeriv F k x j + coordDeriv G k x j := by
    show fderiv ℝ (F + G) x (coordVector k) j
      = fderiv ℝ F x (coordVector k) j + fderiv ℝ G x (coordVector k) j
    rw [fderiv_add ((hF.differentiable (by norm_num)).differentiableAt)
      ((hG.differentiable (by norm_num)).differentiableAt)]
    rfl
  rw [h1, h2]
  ring

/-- Аддитивность `divStress` по полю `u`. -/
theorem divStress_add (lam mu : X → ℝ) (F G : X → V) (x : X)
    (hF : ContDiff ℝ 2 F) (hG : ContDiff ℝ 2 G) (hl : ContDiff ℝ 1 lam)
    (hm : ContDiff ℝ 1 mu) :
    divStress lam mu (fun y => F y + G y) x = divStress lam mu F x + divStress lam mu G x := by
  have hdF : DifferentiableAt ℝ F x := (hF.differentiable (by norm_num)).differentiableAt
  have hdG : DifferentiableAt ℝ G x := (hG.differentiable (by norm_num)).differentiableAt
  have hdiv : divV (fun y => F y + G y) x = divV F x + divV G x := divV_add F G x hdF hdG
  have hstrain : strainGradMul (fun y => F y + G y) mu x
      = strainGradMul F mu x + strainGradMul G mu x := strainGradMul_add F G mu x hF hG
  rw [lame_divStress_expansion lam mu (fun y => F y + G y) x (hF.add hG) hl hm,
    lame_divStress_expansion lam mu F x hF hl hm,
    lame_divStress_expansion lam mu G x hG hl hm,
    laplaceV_add F G x hF hG, gradDiv_add F G x hF hG, hdiv, hstrain]
  simp only [smul_add, add_smul]
  abel

/-! ### 7. Степени `μ` и градиент `μ^{-1/2}` -/

lemma muInvSqrt_mul_sqrt (mu : X → ℝ) (x : X) (h : 0 < mu x) :
    muInvSqrt mu x * mu x ^ (1 / 2 : ℝ) = 1 := by
  rw [muInvSqrt, ← Real.rpow_add h]
  norm_num

lemma rpow_half_mul_half (mu : X → ℝ) (x : X) (h : 0 < mu x) :
    mu x ^ (1 / 2 : ℝ) * mu x ^ (1 / 2 : ℝ) = mu x := by
  rw [← Real.rpow_add h]
  norm_num

lemma muInvSqrt_mul_self (mu : X → ℝ) (x : X) (h : 0 < mu x) :
    muInvSqrt mu x * muInvSqrt mu x = (mu x)⁻¹ := by
  rw [muInvSqrt, ← Real.rpow_add h, show (-(1 / 2 : ℝ) + -(1 / 2)) = -1 from by norm_num,
    Real.rpow_neg_one]

lemma muInvSqrt_ne_zero (mu : X → ℝ) (x : X) (h : 0 < mu x) : muInvSqrt mu x ≠ 0 := by
  have h1 := muInvSqrt_mul_sqrt mu x h
  have h2 : mu x ^ (1 / 2 : ℝ) ≠ 0 := by
    have := Real.rpow_pos_of_pos h (1 / 2 : ℝ)
    exact ne_of_gt this
  intro h0
  rw [h0, zero_mul] at h1
  exact zero_ne_one h1

lemma muInvSqrt_mul_mu (mu : X → ℝ) (x : X) (h : 0 < mu x) :
    muInvSqrt mu x * mu x = mu x ^ (1 / 2 : ℝ) := by
  have h1 := Real.rpow_add h (-(1 / 2)) 1
  rw [show (-(1 / 2) + 1 : ℝ) = 1 / 2 from by norm_num, Real.rpow_one] at h1
  rw [muInvSqrt]
  exact h1.symm

/-- `∇(μ^{-1/2}) = -(1/2)(μ^{-1/2}/μ) ∇μ = -(1/2) μ^{-3/2} ∇μ`. -/
lemma gradS_muInvSqrt (mu : X → ℝ) (x : X) (hm : ContDiff ℝ 2 mu)
    (hmu : ∀ y, 0 < mu y) :
    gradS (muInvSqrt mu) x = (-(1 / 2) * (muInvSqrt mu x / mu x)) • gradS mu x := by
  apply withLp_ext_coord
  intro j
  rw [gradS_apply, fderiv_muInvSqrt_coord mu hm hmu x j]
  have hdiv : muInvSqrt mu x / mu x = (mu x) ^ (-(3 / 2) : ℝ) := by
    have h1 := Real.rpow_sub (hmu x) (-(1 / 2)) 1
    rw [show (-(1 / 2) - 1 : ℝ) = -(3 / 2) from by norm_num, Real.rpow_one] at h1
    rw [muInvSqrt]
    exact h1.symm
  rw [hdiv]
  simp only [WithLp.ofLp_smul, Pi.smul_apply, smul_eq_mul, gradS_apply]

/-! ### 8. Логарифм `μ`, гессиан и разложение `∇(∇μ · ∇φ)` -/

/-- `ln μ`. -/
def logMu (mu : X → ℝ) : X → ℝ := fun x => Real.log (mu x)

lemma logMu_apply (mu : X → ℝ) (x : X) : logMu mu x = Real.log (mu x) := rfl

/-- `∇(ln μ) = μ^{-1} ∇μ`. -/
lemma fderiv_logMu_coord (mu : X → ℝ) (hm : ContDiff ℝ 1 mu) (hmu : ∀ y, 0 < mu y)
    (x : X) (j : Fin 3) :
    fderiv ℝ (logMu mu) x (coordVector j) = (mu x)⁻¹ * fderiv ℝ mu x (coordVector j) := by
  have hd : DifferentiableAt ℝ mu x := (hm.differentiable one_ne_zero).differentiableAt
  have h := (Real.hasDerivAt_log (ne_of_gt (hmu x))).hasFDerivAt.comp x hd.hasFDerivAt
  have h' : ((mu x)⁻¹ • fderiv ℝ mu x : X →L[ℝ] ℝ)
      = (ContinuousLinearMap.toSpanSingleton ℝ (mu x)⁻¹).comp (fderiv ℝ mu x) := by
    ext w
    simp [ContinuousLinearMap.toSpanSingleton_apply, smul_apply, smul_eq_mul]
    ring
  have h2 : HasFDerivAt (logMu mu) ((mu x)⁻¹ • fderiv ℝ mu x) x := by
    rw [h']
    exact h
  have := congrArg (fun L : X →L[ℝ] ℝ => L (coordVector j)) h2.fderiv
  simpa [smul_apply, smul_eq_mul] using this

/-- Свёртка гессиана скаляра с векторным полем: `(∇²f) w = ∑ᵢ (∑ⱼ ∂ᵢ∂ⱼf wⱼ) eᵢ`. -/
def hessMulGrad (f : X → ℝ) (w : X → V) (x : X) : V :=
  ∑ i, (∑ j, fderiv ℝ (fun y => fderiv ℝ f y (coordVector j)) x (coordVector i) * w x j)
    • coordVector i

/-- `∇(∇f · w) = (∇²f) w + ∑ᵢ (∑ⱼ ∂ⱼf ∂ᵢwⱼ) eᵢ`. -/
lemma gradS_dotGrad (f : X → ℝ) (w : X → V) (x : X) (hf : ContDiff ℝ 2 f)
    (hw : ContDiff ℝ 1 w) :
    gradS (fun y => dotGrad f w y) x
      = hessMulGrad f w x
        + ∑ i, (∑ j, fderiv ℝ f x (coordVector j) * coordDeriv w i x j) • coordVector i := by
  apply withLp_ext_coord
  intro i
  rw [WithLp.ofLp_add, Pi.add_apply, gradS_apply,
    show hessMulGrad f w x i
        = ∑ j, fderiv ℝ (fun y => fderiv ℝ f y (coordVector j)) x (coordVector i) * w x j
      from sum_smul_coordVector_apply _ i,
    show (∑ i, (∑ j, fderiv ℝ f x (coordVector j) * coordDeriv w i x j) • coordVector i : V) i
        = ∑ j, fderiv ℝ f x (coordVector j) * coordDeriv w i x j
      from sum_smul_coordVector_apply _ i]
  rw [add_comm]
  exact grad_dotGrad_decomposition f w x i hf hw

/-! ### 9. Потенциальная система `(v, φ)` -/

/-- Скалярная калибровочная функция потенциальной системы (уравнение для `φ`):
`S_pot = (λ+2μ)/μ^{1/2} Δφ + 2/μ^{1/2} ∇μ·∇φ + (λ+μ)/μ^{1/2} div(μ^{-1/2} v) + v·∇ln μ`.
Главная часть — `Δφ`. -/
def S_pot (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ) (x : X) : ℝ :=
  (lam x + 2 * mu x) * muInvSqrt mu x * laplaceS φ x
    + 2 * muInvSqrt mu x * dotGrad mu (gradS φ) x
    + (lam x + mu x) * muInvSqrt mu x * divV (fun y => muInvSqrt mu y • v y) x
    + dotGrad (logMu mu) v x

/-- Уравнение для `φ` потенциальной системы (совпадает с `S_pot = 0`). -/
def PotentialSystemPhi (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ) (x : X) : ℝ :=
  S_pot lam mu v φ x

/-- Уравнение для `v` потенциальной системы: главная часть `Δv`, плюс члены
первого порядка по `(v, ∇φ)` и нулевого порядка по `v`. Третьих производных `φ`
и вторых перекрёстных производных `v` (кроме `Δv`) не содержит. -/
def PotentialSystemV (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ) (x : X) : V :=
  laplaceV v x
    + muInvSqrt mu x • Q0 mu v x
    + ((lam x - mu x) / (2 * mu x)
        * (muInvSqrt mu x * divV (fun y => muInvSqrt mu y • v y) x)) • gradS mu x
    - hessMulGrad (logMu mu) v x
    + (((lam x + 2 * mu x) / (2 * mu x) - 2) * muInvSqrt mu x * laplaceS φ x) • gradS mu x
    + ((muInvSqrt mu x / mu x) * dotGrad mu (gradS φ) x) • gradS mu x
    - (2 * muInvSqrt mu x) • hessMulGrad mu (gradS φ) x

/-- Главная часть `φ`-уравнения: `S_pot = 0` позволяет выразить `Δφ`. -/
lemma laplaceS_eq_of_S_pot_eq_zero (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ) (x : X)
    (h : S_pot lam mu v φ x = 0) (hmu : 0 < mu x)
    (hL : lam x + 2 * mu x ≠ 0) :
    laplaceS φ x
      = - (2 / (lam x + 2 * mu x)) * dotGrad mu (gradS φ) x
        - ((lam x + mu x) / (lam x + 2 * mu x))
          * divV (fun y => muInvSqrt mu y • v y) x
        - (mu x ^ (1 / 2 : ℝ) / (lam x + 2 * mu x)) * dotGrad (logMu mu) v x := by
  have hγ : muInvSqrt mu x = (mu x ^ (1 / 2 : ℝ))⁻¹ := by
    rw [muInvSqrt]
    exact Real.rpow_neg (le_of_lt hmu) (1 / 2)
  have hp : mu x ^ (1 / 2 : ℝ) ≠ 0 := ne_of_gt (Real.rpow_pos_of_pos hmu _)
  rw [S_pot] at h
  rw [hγ] at h
  field_simp [hL, hp] at h ⊢
  linarith [h]

/-! ### 10. Векторная часть: `μ^{-1/2} divStress (μ^{-1/2} v)` -/

/-- Калибровка `u = μ^{-1/2} v` после умножения на `μ^{-1/2}`: главная часть
`Δv`, члены с `∇(div v)` сократились до `∇(div(μ^{-1/2} v))`, остались `Q₀`
и `∇λ`. -/
lemma muInvSqrt_smul_divStress_smul (lam mu : X → ℝ) (v : X → V) (x : X)
    (hv : ContDiff ℝ 3 v) (hl : ContDiff ℝ 2 lam) (hm : ContDiff ℝ 2 mu)
    (hmu : ∀ y, 0 < mu y) :
    muInvSqrt mu x • divStress lam mu (fun y => muInvSqrt mu y • v y) x
      = laplaceV v x
        + (mu x)⁻¹ • (∑ i, (∑ j, fderiv ℝ mu x (coordVector j) * coordDeriv v i x j)
            • coordVector i)
        + muInvSqrt mu x • Q0 mu v x
        + ((lam x + mu x) * muInvSqrt mu x) • gradDiv (fun y => muInvSqrt mu y • v y) x
        + (muInvSqrt mu x * divV (fun y => muInvSqrt mu y • v y) x) • gradS lam x := by
  have hv2 : ContDiff ℝ 2 v := hv.of_le (by norm_num)
  have hm1 : ContDiff ℝ 1 mu := hm.of_le (by norm_num)
  have hl1 : ContDiff ℝ 1 lam := hl.of_le (by norm_num)
  have hγ2 : ContDiff ℝ 2 (muInvSqrt mu) := contDiff_muInvSqrt mu hm hmu
  have hγv2 : ContDiff ℝ 2 (fun y => muInvSqrt mu y • v y) := hγ2.smul hv2
  have hg := nakamura_uhlmann_vector_gauge_cancellation mu v x hm hmu hv2
  have hg' : (muInvSqrt mu x * mu x) • laplaceV (fun y => muInvSqrt mu y • v y) x
        + (muInvSqrt mu x * 2) • strainGradMul (fun y => muInvSqrt mu y • v y) mu x
      = laplaceV v x
        + (mu x)⁻¹ • (∑ i, (∑ j, fderiv ℝ mu x (coordVector j) * coordDeriv v i x j)
            • coordVector i)
        + muInvSqrt mu x • Q0 mu v x := by
    have h := congrArg (fun w : V => muInvSqrt mu x • w) hg
    rw [smul_add, smul_add, smul_add, smul_smul, smul_smul, smul_smul, smul_smul,
      muInvSqrt_mul_sqrt mu x (hmu x), one_smul,
      muInvSqrt_mul_self mu x (hmu x)] at h
    exact h
  rw [lame_divStress_expansion lam mu (fun y => muInvSqrt mu y • v y) x hγv2 hl1 hm1]
  simp only [smul_add]
  rw [← Nat.cast_smul_eq_nsmul ℝ (2 : ℕ)]
  rw [smul_smul, smul_smul, smul_smul, smul_smul]
  norm_num
  rw [show (muInvSqrt mu x * mu x) • laplaceV (fun y => muInvSqrt mu y • v y) x
        + (muInvSqrt mu x * (lam x + mu x)) • gradDiv (fun y => muInvSqrt mu y • v y) x
        + (muInvSqrt mu x * divV (fun y => muInvSqrt mu y • v y) x) • gradS lam x
        + (muInvSqrt mu x * 2) • strainGradMul (fun y => muInvSqrt mu y • v y) mu x
      = ((muInvSqrt mu x * mu x) • laplaceV (fun y => muInvSqrt mu y • v y) x
          + (muInvSqrt mu x * 2) • strainGradMul (fun y => muInvSqrt mu y • v y) mu x)
        + ((muInvSqrt mu x * (lam x + mu x)) • gradDiv (fun y => muInvSqrt mu y • v y) x
          + (muInvSqrt mu x * divV (fun y => muInvSqrt mu y • v y) x) • gradS lam x)
      from by abel]
  rw [hg']
  rw [show muInvSqrt mu x * (lam x + mu x) = (lam x + mu x) * muInvSqrt mu x from by ring]
  module

/-! ### 11. Скалярная часть: `μ^{-1/2} divStress (∇φ)` -/

lemma muInvSqrt_smul_divStress_gradS (lam mu : X → ℝ) (φ : X → ℝ) (x : X)
    (hφ : ContDiff ℝ 3 φ) (hl : ContDiff ℝ 2 lam) (hm : ContDiff ℝ 2 mu) :
    muInvSqrt mu x • divStress lam mu (gradS φ) x
      = muInvSqrt mu x • gradS (fun y => (lam y + 2 * mu y) * laplaceS φ y) x
        - (2 * muInvSqrt mu x * laplaceS φ x) • gradS mu x
        + (2 * muInvSqrt mu x) • strainGradMul (gradS φ) mu x := by
  rw [divStress_gradS_expansion lam mu φ x hφ hl hm]
  rw [smul_add, smul_sub]
  rw [← Nat.cast_smul_eq_nsmul ℝ (2 : ℕ)]
  rw [smul_smul, smul_smul]
  norm_num
  rw [show muInvSqrt mu x * (2 * laplaceS φ x) = 2 * muInvSqrt mu x * laplaceS φ x from by ring,
    show muInvSqrt mu x * 2 = 2 * muInvSqrt mu x from by ring]

/-! ### 12. Градиент `S_pot` по частям -/

lemma gradS_laplaceS_term (lam mu : X → ℝ) (φ : X → ℝ) (x : X) (hφ : ContDiff ℝ 3 φ)
    (hl : ContDiff ℝ 2 lam) (hm : ContDiff ℝ 2 mu) (hmu : ∀ y, 0 < mu y) :
    gradS (fun y => (lam y + 2 * mu y) * muInvSqrt mu y * laplaceS φ y) x
      = ((lam x + 2 * mu x) * muInvSqrt mu x) • gradS (laplaceS φ) x
        + laplaceS φ x • gradS (fun y => (lam y + 2 * mu y) * muInvSqrt mu y) x := by
  have hγ2 : ContDiff ℝ 2 (muInvSqrt mu) := contDiff_muInvSqrt mu hm hmu
  have h1 : ContDiff ℝ 1 (fun y => (lam y + 2 * mu y) * muInvSqrt mu y) :=
    ((contDiff_lamTwoMu lam mu hl hm).of_le (m := 1) (by norm_num)).mul
      (hγ2.of_le (m := 1) (by norm_num))
  have h2 : ContDiff ℝ 1 (laplaceS φ) := contDiff_laplaceS φ hφ
  exact gradS_mul _ _ x h1 h2

lemma gradS_lamTwoMu_mul_gamma (lam mu : X → ℝ) (x : X) (hl : ContDiff ℝ 2 lam)
    (hm : ContDiff ℝ 2 mu) (hmu : ∀ y, 0 < mu y) :
    gradS (fun y => (lam y + 2 * mu y) * muInvSqrt mu y) x
      = muInvSqrt mu x • gradS (fun y => lam y + 2 * mu y) x
        + (lam x + 2 * mu x) • gradS (muInvSqrt mu) x := by
  have hγ2 : ContDiff ℝ 2 (muInvSqrt mu) := contDiff_muInvSqrt mu hm hmu
  have hl1 : ContDiff ℝ 1 lam := hl.of_le (by norm_num)
  have hm1 : ContDiff ℝ 1 mu := hm.of_le (by norm_num)
  rw [gradS_mul _ _ x ((contDiff_lamTwoMu lam mu hl hm).of_le (m := 1) (by norm_num))
    (hγ2.of_le (m := 1) (by norm_num))]
  rw [add_comm]

lemma gradS_lamTwoMu_laplaceS (lam mu : X → ℝ) (φ : X → ℝ) (x : X) (hφ : ContDiff ℝ 3 φ)
    (hl : ContDiff ℝ 2 lam) (hm : ContDiff ℝ 2 mu) :
    gradS (fun y => (lam y + 2 * mu y) * laplaceS φ y) x
      = (lam x + 2 * mu x) • gradS (laplaceS φ) x
        + laplaceS φ x • gradS (fun y => lam y + 2 * mu y) x := by
  have h1 : ContDiff ℝ 1 (fun y => lam y + 2 * mu y) :=
    (contDiff_lamTwoMu lam mu hl hm).of_le (m := 1) (by norm_num)
  exact gradS_mul _ _ x h1 (contDiff_laplaceS φ hφ)

lemma gradS_lamTwoMu (lam mu : X → ℝ) (x : X) (hl : ContDiff ℝ 2 lam)
    (hm : ContDiff ℝ 2 mu) :
    gradS (fun y => lam y + 2 * mu y) x = gradS lam x + (2 : ℝ) • gradS mu x := by
  have hl1 : ContDiff ℝ 1 lam := hl.of_le (by norm_num)
  have hm1 : ContDiff ℝ 1 mu := hm.of_le (by norm_num)
  rw [gradS_add lam (fun y => 2 * mu y) x hl1 (contDiff_two_mul mu hm1),
    gradS_const_mul 2 mu x hm1]

lemma gradS_lamMu (lam mu : X → ℝ) (x : X) (hl : ContDiff ℝ 2 lam)
    (hm : ContDiff ℝ 2 mu) :
    gradS (fun y => lam y + mu y) x = gradS lam x + gradS mu x :=
  gradS_add lam mu x (hl.of_le (by norm_num)) (hm.of_le (by norm_num))

lemma contDiff_dotGrad_gradS (mu : X → ℝ) (φ : X → ℝ) (hm : ContDiff ℝ 2 mu)
    (hφ : ContDiff ℝ 3 φ) : ContDiff ℝ 1 (fun y => dotGrad mu (gradS φ) y) := by
  have h : (fun y => dotGrad mu (gradS φ) y)
      = fun y => ∑ j, fderiv ℝ mu y (coordVector j) * fderiv ℝ φ y (coordVector j) := by
    funext y
    simp only [dotGrad]
    apply Finset.sum_congr rfl
    intro j _
    rw [gradS_apply]
  rw [h]
  apply ContDiff.sum
  intro j _
  exact ((hm.fderiv_right (m := 1) (by norm_num)).clm_apply contDiff_const).mul
    ((contDiff_fderiv_coord φ hφ j).of_le (m := 1) (by norm_num))

lemma gradS_two_gamma_mul_dotGrad (mu : X → ℝ) (φ : X → ℝ) (x : X) (hm : ContDiff ℝ 2 mu)
    (hφ : ContDiff ℝ 3 φ) (hmu : ∀ y, 0 < mu y) :
    gradS (fun y => 2 * muInvSqrt mu y * dotGrad mu (gradS φ) y) x
      = (2 * muInvSqrt mu x) • gradS (fun y => dotGrad mu (gradS φ) y) x
        + (2 * dotGrad mu (gradS φ) x) • gradS (muInvSqrt mu) x := by
  have hγ2 : ContDiff ℝ 2 (muInvSqrt mu) := contDiff_muInvSqrt mu hm hmu
  have hγ1 : ContDiff ℝ 1 (muInvSqrt mu) := hγ2.of_le (by norm_num)
  have hdot1 : ContDiff ℝ 1 (fun y => dotGrad mu (gradS φ) y) :=
    contDiff_dotGrad_gradS mu φ hm hφ
  have h1 : (fun y => 2 * muInvSqrt mu y * dotGrad mu (gradS φ) y)
      = fun y => (2 : ℝ) * (muInvSqrt mu y * dotGrad mu (gradS φ) y) := by
    funext y
    ring
  rw [h1, gradS_const_mul 2 _ x (hγ1.mul hdot1), gradS_mul _ _ x hγ1 hdot1]
  module

lemma gradS_lamMu_mul_gamma (lam mu : X → ℝ) (x : X) (hl : ContDiff ℝ 2 lam)
    (hm : ContDiff ℝ 2 mu) (hmu : ∀ y, 0 < mu y) :
    gradS (fun y => (lam y + mu y) * muInvSqrt mu y) x
      = muInvSqrt mu x • gradS (fun y => lam y + mu y) x
        + (lam x + mu x) • gradS (muInvSqrt mu) x := by
  have hγ2 : ContDiff ℝ 2 (muInvSqrt mu) := contDiff_muInvSqrt mu hm hmu
  have hl1 : ContDiff ℝ 1 lam := hl.of_le (by norm_num)
  have hm1 : ContDiff ℝ 1 mu := hm.of_le (by norm_num)
  rw [gradS_mul _ _ x (hl1.add hm1) (hγ2.of_le (m := 1) (by norm_num))]
  rw [add_comm]

lemma gradS_divV_term (lam mu : X → ℝ) (v : X → V) (x : X) (hl : ContDiff ℝ 2 lam)
    (hm : ContDiff ℝ 2 mu) (hv : ContDiff ℝ 3 v) (hmu : ∀ y, 0 < mu y) :
    gradS (fun y => (lam y + mu y) * muInvSqrt mu y
        * divV (fun z => muInvSqrt mu z • v z) y) x
      = ((lam x + mu x) * muInvSqrt mu x)
          • gradS (fun y => divV (fun z => muInvSqrt mu z • v z) y) x
        + divV (fun y => muInvSqrt mu y • v y) x
          • gradS (fun y => (lam y + mu y) * muInvSqrt mu y) x := by
  have hγ2 : ContDiff ℝ 2 (muInvSqrt mu) := contDiff_muInvSqrt mu hm hmu
  have h1 : ContDiff ℝ 1 (fun y => (lam y + mu y) * muInvSqrt mu y) :=
    ((hl.of_le (by norm_num)).add (hm.of_le (by norm_num))).mul (hγ2.of_le (by norm_num))
  have h2 : ContDiff ℝ 1 (fun y => divV (fun z => muInvSqrt mu z • v z) y) :=
    contDiff_divV_of_two _ (hγ2.smul (hv.of_le (by norm_num)))
  exact gradS_mul _ _ x h1 h2

lemma gradS_divV_gammaV (mu : X → ℝ) (v : X → V) (x : X) :
    gradS (fun y => divV (fun z => muInvSqrt mu z • v z) y) x
      = gradDiv (fun z => muInvSqrt mu z • v z) x := rfl

/-- `∑ⱼ ∂ⱼ(ln μ) ∂ₖvⱼ = μ^{-1} ∑ⱼ ∂ⱼμ ∂ₖvⱼ`. -/
lemma sum_logMu_coordDeriv (mu : X → ℝ) (v : X → V) (x : X) (k : Fin 3)
    (hm : ContDiff ℝ 2 mu) (hmu : ∀ y, 0 < mu y) :
    (∑ j, fderiv ℝ (logMu mu) x (coordVector j) * coordDeriv v k x j)
      = (mu x)⁻¹ * (∑ j, fderiv ℝ mu x (coordVector j) * coordDeriv v k x j) := by
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  rw [fderiv_logMu_coord mu (hm.of_le (by norm_num)) hmu x j]
  ring

/-- Векторная форма: `∑ᵢ (∑ⱼ ∂ⱼ(ln μ) ∂ᵢvⱼ) eᵢ = μ^{-1} ∑ᵢ (∑ⱼ ∂ⱼμ ∂ᵢvⱼ) eᵢ`. -/
lemma sum_logMu_smul_eq (mu : X → ℝ) (v : X → V) (x : X) (hm : ContDiff ℝ 2 mu)
    (hmu : ∀ y, 0 < mu y) :
    (∑ i, (∑ j, fderiv ℝ (logMu mu) x (coordVector j) * coordDeriv v i x j) • coordVector i)
      = (mu x)⁻¹ • (∑ i, (∑ j, fderiv ℝ mu x (coordVector j) * coordDeriv v i x j)
          • coordVector i) := by
  rw [Finset.smul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [smul_smul, sum_logMu_coordDeriv mu v x i hm hmu]

/-- `∇(v · ∇ln μ) = (∇² ln μ) v + μ^{-1} (∇² μ) v`. -/
lemma gradS_dotGrad_logMu (mu : X → ℝ) (v : X → V) (x : X) (hm : ContDiff ℝ 2 mu)
    (hv : ContDiff ℝ 3 v) (hmu : ∀ y, 0 < mu y) :
    gradS (fun y => dotGrad (logMu mu) v y) x
      = hessMulGrad (logMu mu) v x
        + (mu x)⁻¹ • (∑ i, (∑ j, fderiv ℝ mu x (coordVector j) * coordDeriv v i x j)
            • coordVector i) := by
  rw [gradS_dotGrad (logMu mu) v x (hm.log (fun y => ne_of_gt (hmu y)))
      (hv.of_le (by norm_num)),
    sum_logMu_smul_eq mu v x hm hmu]

lemma contDiff_dotGrad (f : X → ℝ) (w : X → V) (hf : ContDiff ℝ 2 f)
    (hw : ContDiff ℝ 2 w) : ContDiff ℝ 1 (fun y => dotGrad f w y) := by
  have h : (fun y => dotGrad f w y)
      = fun y => ∑ j, fderiv ℝ f y (coordVector j) * w y j := by
    funext y
    simp only [dotGrad]
  rw [h]
  apply ContDiff.sum
  intro j _
  have hproj : ContDiff ℝ 1 (fun z : V => z j) :=
    (PiLp.proj 2 (fun _ : Fin 3 => ℝ) (𝕜 := ℝ) j).contDiff
  exact ((hf.fderiv_right (m := 1) (by norm_num)).clm_apply contDiff_const).mul
    (hproj.comp (hw.of_le (m := 1) (by norm_num)))

lemma gradS_S_pot_expansion (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ) (x : X)
    (hv : ContDiff ℝ 3 v) (hφ : ContDiff ℝ 3 φ) (hl : ContDiff ℝ 2 lam)
    (hm : ContDiff ℝ 2 mu) (hmu : ∀ y, 0 < mu y) :
    gradS (S_pot lam mu v φ) x
      = gradS (fun y => (lam y + 2 * mu y) * muInvSqrt mu y * laplaceS φ y) x
        + gradS (fun y => 2 * muInvSqrt mu y * dotGrad mu (gradS φ) y) x
        + gradS (fun y => (lam y + mu y) * muInvSqrt mu y
            * divV (fun z => muInvSqrt mu z • v z) y) x
        + gradS (fun y => dotGrad (logMu mu) v y) x := by
  have hγ2 : ContDiff ℝ 2 (muInvSqrt mu) := contDiff_muInvSqrt mu hm hmu
  have hγ1 : ContDiff ℝ 1 (muInvSqrt mu) := hγ2.of_le (by norm_num)
  have hΔ1 : ContDiff ℝ 1 (laplaceS φ) := contDiff_laplaceS φ hφ
  have hD1 : ContDiff ℝ 1 (fun y => divV (fun z => muInvSqrt mu z • v z) y) :=
    contDiff_divV_of_two _ (hγ2.smul (hv.of_le (by norm_num)))
  have hdot1 : ContDiff ℝ 1 (fun y => dotGrad mu (gradS φ) y) :=
    contDiff_dotGrad mu (gradS φ) hm (contDiff_gradS φ hφ)
  have hlog2 : ContDiff ℝ 2 (logMu mu) := hm.log (fun y => ne_of_gt (hmu y))
  have hdot2 : ContDiff ℝ 1 (fun y => dotGrad (logMu mu) v y) :=
    contDiff_dotGrad (logMu mu) v hlog2 (hv.of_le (by norm_num))
  have ht1 : ContDiff ℝ 1 (fun y => (lam y + 2 * mu y) * muInvSqrt mu y * laplaceS φ y) :=
    ((contDiff_lamTwoMu lam mu hl hm).of_le (m := 1) (by norm_num)).mul hγ1 |>.mul hΔ1
  have ht2 : ContDiff ℝ 1 (fun y => 2 * muInvSqrt mu y * dotGrad mu (gradS φ) y) :=
    (contDiff_const.mul hγ1).mul hdot1
  have ht3 : ContDiff ℝ 1 (fun y => (lam y + mu y) * muInvSqrt mu y
      * divV (fun z => muInvSqrt mu z • v z) y) :=
    (((hl.of_le (by norm_num)).add (hm.of_le (by norm_num))).mul hγ1).mul hD1
  have h1 := gradS_add (f := fun y => (lam y + 2 * mu y) * muInvSqrt mu y * laplaceS φ y
        + 2 * muInvSqrt mu y * dotGrad mu (gradS φ) y
        + (lam y + mu y) * muInvSqrt mu y * divV (fun z => muInvSqrt mu z • v z) y)
    (g := fun y => dotGrad (logMu mu) v y) x ((ht1.add ht2).add ht3) hdot2
  have h2 := gradS_add (f := fun y => (lam y + 2 * mu y) * muInvSqrt mu y * laplaceS φ y
        + 2 * muInvSqrt mu y * dotGrad mu (gradS φ) y)
    (g := fun y => (lam y + mu y) * muInvSqrt mu y
      * divV (fun z => muInvSqrt mu z • v z) y) x (ht1.add ht2) ht3
  have h3 := gradS_add (f := fun y => (lam y + 2 * mu y) * muInvSqrt mu y * laplaceS φ y)
    (g := fun y => 2 * muInvSqrt mu y * dotGrad mu (gradS φ) y) x ht1 ht2
  rw [show S_pot lam mu v φ = fun y => ((lam y + 2 * mu y) * muInvSqrt mu y * laplaceS φ y
        + 2 * muInvSqrt mu y * dotGrad mu (gradS φ) y)
        + (lam y + mu y) * muInvSqrt mu y * divV (fun z => muInvSqrt mu z • v z) y
        + dotGrad (logMu mu) v y from rfl]
  rw [h1, h2, h3]

/-- `∑ⱼ ∂ⱼμ ∂ₖ(∇φ)ⱼ` совпадает с `k`-й координатой `ε(∇φ)∇μ` (симметрия гессиана). -/
lemma sum_gradMu_coordDeriv_gradS (mu : X → ℝ) (φ : X → ℝ) (x : X) (k : Fin 3)
    (hφ : ContDiff ℝ 3 φ) :
    (∑ j, fderiv ℝ mu x (coordVector j) * coordDeriv (gradS φ) k x j)
      = strainGradMul (gradS φ) mu x k := by
  have hφ2 : ContDiff ℝ 2 φ := hφ.of_le (by norm_num)
  rw [strainGradMul_apply]
  apply Finset.sum_congr rfl
  intro j _
  have h1 : coordDeriv (gradS φ) k x j
      = fderiv ℝ (fderiv ℝ φ) x (coordVector k) (coordVector j) := by
    show fderiv ℝ (gradS φ) x (coordVector k) j = _
    rw [fderiv_coord_apply' (gradS φ) (differentiableAt_gradS φ hφ2 x) j (coordVector k)]
    rw [show (fun y => gradS φ y j) = fun y => fderiv ℝ φ y (coordVector j)
      from funext (fun y => gradS_apply φ y j)]
    rw [fderiv_fderiv_scalar_apply φ hφ2 j x (coordVector k)]
  have h2 : coordDeriv (gradS φ) j x k
      = fderiv ℝ (fderiv ℝ φ) x (coordVector j) (coordVector k) := by
    show fderiv ℝ (gradS φ) x (coordVector j) k = _
    rw [fderiv_coord_apply' (gradS φ) (differentiableAt_gradS φ hφ2 x) k (coordVector j)]
    rw [show (fun y => gradS φ y k) = fun y => fderiv ℝ φ y (coordVector k)
      from funext (fun y => gradS_apply φ y k)]
    rw [fderiv_fderiv_scalar_apply φ hφ2 k x (coordVector j)]
  rw [h1, h2, second_deriv_symm' φ hφ2 x (coordVector k) (coordVector j)]
  ring

lemma gradS_dotGrad_gradS (mu : X → ℝ) (φ : X → ℝ) (x : X) (hm : ContDiff ℝ 2 mu)
    (hφ : ContDiff ℝ 3 φ) :
    gradS (fun y => dotGrad mu (gradS φ) y) x
      = hessMulGrad mu (gradS φ) x + strainGradMul (gradS φ) mu x := by
  rw [gradS_dotGrad mu (gradS φ) x hm ((contDiff_gradS φ hφ).of_le (m := 1) (by norm_num))]
  congr 1
  apply withLp_ext_coord
  intro k
  rw [sum_smul_coordVector_apply]
  exact sum_gradMu_coordDeriv_gradS mu φ x k hφ

/-- Эквивалентная форма разложения `divStress λ μ (∇φ)` с `2 ∇μ · ∇φ`
под градиентом: главная часть `∇((λ+2μ) Δφ + 2 ∇μ·∇φ)`, поправки
`-2 Δφ ∇μ - 2 (∇²μ) ∇φ` (без `∇(Δφ)`). -/
theorem divStress_gradS_expansion_dotGrad (lam mu : X → ℝ) (φ : X → ℝ) (x : X)
    (hφ : ContDiff ℝ 3 φ) (hl : ContDiff ℝ 2 lam) (hm : ContDiff ℝ 2 mu) :
    divStress lam mu (gradS φ) x
      = gradS (fun y => (lam y + 2 * mu y) * laplaceS φ y + 2 * dotGrad mu (gradS φ) y) x
        - (2 * laplaceS φ x) • gradS mu x
        - 2 • hessMulGrad mu (gradS φ) x := by
  have hΔ1 : ContDiff ℝ 1 (laplaceS φ) := contDiff_laplaceS φ hφ
  have hL1 : ContDiff ℝ 1 (fun y => lam y + 2 * mu y) :=
    (hl.of_le (by norm_num)).add (contDiff_two_mul mu (hm.of_le (by norm_num)))
  have hdot1 : ContDiff ℝ 1 (fun y => dotGrad mu (gradS φ) y) :=
    contDiff_dotGrad mu (gradS φ) hm (contDiff_gradS φ hφ)
  rw [divStress_gradS_expansion lam mu φ x hφ hl hm,
    gradS_add _ _ x (hL1.mul hΔ1) (contDiff_const.mul hdot1),
    gradS_const_mul 2 _ x hdot1, gradS_dotGrad_gradS mu φ x hm hφ]
  module

/-- Точное тождество потенциальной редукции:
`μ^{-1/2} divStress λ μ (μ^{-1/2} v + ∇φ) = ∇(S_pot) + PotentialSystemV`.
Градиент `S_pot` сокращает третьи производные `∇(Δφ)` и вторые перекрёстные
`∇(div v)`. -/
theorem muInvSqrt_divStress_eq_gradS_S_pot_add (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ)
    (x : X) (hv : ContDiff ℝ 3 v) (hφ : ContDiff ℝ 3 φ) (hl : ContDiff ℝ 2 lam)
    (hm : ContDiff ℝ 2 mu) (hmu : ∀ y, 0 < mu y) :
    muInvSqrt mu x • divStress lam mu (fun y => muInvSqrt mu y • v y + gradS φ y) x
      = gradS (S_pot lam mu v φ) x + PotentialSystemV lam mu v φ x := by
  have hv2 : ContDiff ℝ 2 v := hv.of_le (by norm_num)
  have hφ2 : ContDiff ℝ 2 φ := hφ.of_le (by norm_num)
  have hl1 : ContDiff ℝ 1 lam := hl.of_le (by norm_num)
  have hm1 : ContDiff ℝ 1 mu := hm.of_le (by norm_num)
  have hγ2 : ContDiff ℝ 2 (muInvSqrt mu) := contDiff_muInvSqrt mu hm hmu
  have hγv2 : ContDiff ℝ 2 (fun y => muInvSqrt mu y • v y) := hγ2.smul hv2
  have hgradPhi2 : ContDiff ℝ 2 (gradS φ) := contDiff_gradS φ hφ
  rw [divStress_add lam mu _ _ x hγv2 hgradPhi2 hl1 hm1, smul_add,
    muInvSqrt_smul_divStress_smul lam mu v x hv hl hm hmu,
    muInvSqrt_smul_divStress_gradS lam mu φ x hφ hl hm,
    gradS_lamTwoMu_laplaceS lam mu φ x hφ hl hm,
    gradS_S_pot_expansion lam mu v φ x hv hφ hl hm hmu,
    gradS_laplaceS_term lam mu φ x hφ hl hm hmu,
    gradS_lamTwoMu_mul_gamma lam mu x hl hm hmu,
    gradS_lamTwoMu lam mu x hl hm,
    gradS_two_gamma_mul_dotGrad mu φ x hm hφ hmu,
    gradS_dotGrad_gradS mu φ x hm hφ,
    gradS_divV_term lam mu v x hl hm hv hmu,
    gradS_lamMu_mul_gamma lam mu x hl hm hmu,
    gradS_lamMu lam mu x hl hm,
    gradS_divV_gammaV,
    gradS_dotGrad_logMu mu v x hm hv hmu,
    gradS_muInvSqrt mu x hm hmu,
    PotentialSystemV]
  apply withLp_ext_coord
  intro k
  set r : ℝ := mu x ^ (1 / 2 : ℝ) with hr
  have hr2 : r * r = mu x := rpow_half_mul_half mu x (hmu x)
  have hr0 : r ≠ 0 := by
    have h := Real.rpow_pos_of_pos (hmu x) (1 / 2 : ℝ)
    rw [← hr] at h
    exact ne_of_gt h
  have hg : muInvSqrt mu x = r⁻¹ := by
    rw [muInvSqrt, hr]
    exact Real.rpow_neg (le_of_lt (hmu x)) (1 / 2)
  rw [hg]
  rw [← hr2]
  simp only [WithLp.ofLp_add, WithLp.ofLp_sub, Pi.add_apply, Pi.sub_apply, WithLp.ofLp_smul,
    Pi.smul_apply, smul_eq_mul, WithLp.ofLp_sum, Finset.sum_apply, coordVector_apply]
  field_simp
  ring

/-! ### 13. Главная теорема: решение потенциальной системы даёт `divStress = 0` -/

/-- **Главная теорема шага 4D-8.** Если `(v, φ)` решает потенциальную систему
`PotentialSystemPhi = 0`, `PotentialSystemV = 0` на открытой области `Ω`, то поле
`u = μ^{-1/2} v + ∇φ` удовлетворяет `divStress λ μ u = 0` в каждой точке `Ω`.
Невязка связи отсутствует: уравнения независимы. -/
theorem lame_divStress_zero_of_potential_system
    (Ω : Set X) (lam mu : X → ℝ) (v : X → V) (φ : X → ℝ)
    (hv : ContDiff ℝ 3 v) (hφ : ContDiff ℝ 3 φ) (hl : ContDiff ℝ 2 lam)
    (hm : ContDiff ℝ 2 mu) (hmu : ∀ y, 0 < mu y) (_hL : ∀ y ∈ Ω, 0 < lam y + 2 * mu y)
    (hΩ : IsOpen Ω)
    (hPhi : ∀ y ∈ Ω, PotentialSystemPhi lam mu v φ y = 0)
    (hV : ∀ y ∈ Ω, PotentialSystemV lam mu v φ y = 0)
    {x : X} (hx : x ∈ Ω) :
    divStress lam mu (fun y => muInvSqrt mu y • v y + gradS φ y) x = 0 := by
  have h := muInvSqrt_divStress_eq_gradS_S_pot_add lam mu v φ x hv hφ hl hm hmu
  have hzero : S_pot lam mu v φ =ᶠ[𝓝 x] 0 := by
    filter_upwards [hΩ.mem_nhds hx] with y hy
    exact hPhi y hy
  have hgrad : gradS (S_pot lam mu v φ) x = 0 := by
    have hfe : fderiv ℝ (S_pot lam mu v φ) x = fderiv ℝ (fun _ => (0 : ℝ)) x :=
      hzero.fderiv_eq
    have h2 : gradS (S_pot lam mu v φ) x = gradS (fun _ => (0 : ℝ)) x := by
      apply withLp_ext_coord
      intro k
      simp only [gradS_apply, hfe]
    rw [h2]
    exact gradS_of_const 0 x
  rw [hgrad, hV x hx, add_zero] at h
  have hγ0 : muInvSqrt mu x ≠ 0 := muInvSqrt_ne_zero mu x (hmu x)
  exact (smul_eq_zero.mp h).resolve_left hγ0

/-- **Следствие для слабого решения.** При глобальной гладкости коэффициентов,
положительности `G₀` и интегрируемости `u = G₀^{-1/2} v + ∇φ` решение
потенциальной системы даёт `WeakSolution Ω K₀ G₀`. -/
theorem weakSolution_of_potential_system
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ) (hKG : Admissible Ω K0 G0)
    (hKtop : ContDiff ℝ (⊤ : ℕ∞) (lamFromBulk K0 G0))
    (hGtop : ContDiff ℝ (⊤ : ℕ∞) G0) (hGpos : ∀ y, 0 < G0 y)
    (v : X → V) (φ : X → ℝ) (hv : ContDiff ℝ (⊤ : ℕ∞) v) (hφ : ContDiff ℝ (⊤ : ℕ∞) φ)
    (hPhi : ∀ y ∈ Ω, PotentialSystemPhi (lamFromBulk K0 G0) G0 v φ y = 0)
    (hV : ∀ y ∈ Ω, PotentialSystemV (lamFromBulk K0 G0) G0 v φ y = 0)
    (hu : MemLp (fun y => muInvSqrt G0 y • v y + gradS φ y) 2 (volume.restrict Ω))
    (hud : ∀ i, MemLp (coordDeriv (fun y => muInvSqrt G0 y • v y + gradS φ y) i) 2
      (volume.restrict Ω)) :
    WeakSolution Ω K0 G0
      ⟨⟨hu.toLp _, fun i => (hud i).toLp _⟩,
        subset_closure ⟨_, hu, hud,
          (((hGtop.rpow_const_of_ne (fun y => ne_of_gt (hGpos y)))).smul hv).add
            (contDiff_gradS_top φ hφ), rfl, rfl⟩⟩ := by
  apply weakSolution_of_divStress_eq_zero Ω hΩ K0 G0 hKG _ _ hu hud
  · intro x hx
    have hxcl : x ∈ closure Ω := subset_closure hx
    exact lame_divStress_zero_of_potential_system Ω (lamFromBulk K0 G0) G0 v φ
      (hv.of_le (by norm_num)) (hφ.of_le (by norm_num)) (hKtop.of_le (by norm_num))
      (hGtop.of_le (by norm_num)) hGpos (fun y hy => by
        have h3 : lamFromBulk K0 G0 y + 2 * G0 y = K0 y + 4 * G0 y / 3 := by
          rw [lamFromBulk]
          ring
        rw [h3]
        have hpos := hKG.2.2 y (subset_closure hy)
        linarith [hpos.1, hpos.2]) hΩ.1 hPhi hV hx
  · exact (((hGtop.rpow_const_of_ne (fun y => ne_of_gt (hGpos y)))).smul hv).add
      (contDiff_gradS_top φ hφ)

end

end Tev.L01.Continuum.Calderon