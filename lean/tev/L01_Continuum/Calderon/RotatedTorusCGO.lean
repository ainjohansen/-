import Mathlib
import tev.L01_Continuum.Calderon.LameOperatorIdentities
import tev.L01_Continuum.Calderon.LamePotentialSystem
import tev.L01_Continuum.Calderon.LameCoupledSystem

/-!
# Фаза C.4i: ортогональная инвариантность оператора Ламэ и выравнивание CGO-вектора

CGO-вектор `zetaCGO τ = (τ, I τ, 0)` из `TorusCGOInvertibility.lean` ориентирован
вдоль плоскости `(e₀, e₁)`, тогда как пара `(ζ₁, ζ₂)` из `exists_complex_cgo_pair`
лежит в произвольной плоскости. Здесь показано, что оператор Ламэ ковариантен
относительно ортогональных замен координат `O : X ≃ₗᵢ[ℝ] X`:

`divStress (λ ∘ O) (μ ∘ O) (O⁻¹ ∘ u ∘ O) = O⁻¹ ∘ divStress λ μ u ∘ O`,

а также что любой ненулевой вектор `k` поворотом переводится в `‖k‖ • e₂`.
Отсюда: анализ CGO для произвольного направления сводится к готовому случаю
`zetaCGO` без переделки решётки `Z3`.

Никаких `sorry` и пользовательских аксиом: всё выводится из Mathlib и ядра.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.style.haveILetI false
-- Лимит heartbeat (и linter.flexible) нужен всему файлу, поэтому задан на уровне
-- файла, а не на отдельном объявлении.
set_option linter.style.setOption false
set_option linter.flexible false
set_option maxHeartbeats 4000000

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set
open Tev.L01.ElasticityBoundary
open scoped BigOperators Topology InnerProductSpace

-- ============================================================================
-- Шаг 0: стандартный ортонормированный базис
-- ============================================================================

/-- Стандартный ортонормированный базис `X = ℝ³`. -/
def stdONB : OrthonormalBasis (Fin 3) ℝ X := EuclideanSpace.basisFun (Fin 3) ℝ

/-- Элементы `stdONB` совпадают с координатными векторами. -/
theorem stdONB_apply (i : Fin 3) : stdONB i = coordVector i := by
  simp [stdONB, coordVector, EuclideanSpace.basisFun_apply]

/-- Скалярное произведение с координатным вектором есть координата. -/
theorem inner_coordVector (w : X) (i : Fin 3) : ⟪coordVector i, w⟫_ℝ = w i := by
  rw [real_inner_comm, ← stdONB_apply i]
  exact EuclideanSpace.inner_basisFun_real (ι := Fin 3) w i

/-- Скалярное произведение как сумма произведений координат. -/
theorem inner_eq_sum_coord (a b : X) :
    ⟪a, b⟫_ℝ = ∑ i, a i * b i := by
  rw [PiLp.inner_apply]
  simp [mul_comm]

/-- Разложение вектора по координатному базису через скалярные произведения. -/
theorem sum_inner_smul_coordVector (w : X) :
    ∑ i, ⟪w, coordVector i⟫_ℝ • coordVector i = w := by
  have h := stdONB.sum_repr w
  rwa [Finset.sum_congr rfl (fun i (_ : i ∈ Finset.univ) => by
    rw [OrthonormalBasis.repr_apply_apply, stdONB_apply, real_inner_comm])] at h

/-- Градиент как сумма координатных производных по базису. -/
theorem gradS_eq_sum (f : X → ℝ) (x : X) :
    gradS f x = ∑ i, fderiv ℝ f x (coordVector i) • coordVector i := by
  apply withLp_ext_coord
  intro k
  rw [gradS_apply, WithLp.ofLp_sum, Finset.sum_apply]
  have h1 : ∀ j, (fderiv ℝ f x (coordVector j) • coordVector j) k
      = fderiv ℝ f x (coordVector j) * (if k = j then 1 else 0) := by
    intro j
    rw [PiLp.smul_apply, smul_eq_mul, coordVector_apply]
  rw [Finset.sum_congr rfl (fun j _ => h1 j), Finset.sum_eq_single k]
  · rw [ite_eq_left rfl, mul_one]
  · intro j _ hjk
    rw [ite_eq_right (fun h => hjk h.symm), mul_zero]
  · intro hk
    exact absurd (Finset.mem_univ k) hk

/-- Представление Риcца: `⟪v, ∇f⟫ = Df(v)`. -/
theorem inner_gradS (v : X) (f : X → ℝ) (x : X) :
    ⟪v, gradS f x⟫_ℝ = fderiv ℝ f x v := by
  rw [gradS_eq_sum, inner_sum]
  calc ∑ i, ⟪v, fderiv ℝ f x (coordVector i) • coordVector i⟫_ℝ
      = ∑ i, fderiv ℝ f x (⟪v, coordVector i⟫_ℝ • coordVector i) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [inner_smul_right, map_smul, smul_eq_mul, mul_comm]
    _ = fderiv ℝ f x (∑ i, ⟪v, coordVector i⟫_ℝ • coordVector i) :=
        (map_sum (fderiv ℝ f x) _ _).symm
    _ = fderiv ℝ f x v := by rw [sum_inner_smul_coordVector]

-- ============================================================================
-- Шаг 1: цепное правило для композиции с ортогональным преобразованием
-- ============================================================================

/-- Перенос поля: `pullO O u = O⁻¹ ∘ u ∘ O`. -/
def pullO (O : X ≃ₗᵢ[ℝ] X) (u : X → V) : X → V := fun y => O.symm (u (O y))

/-- Перенос коэффициентов: `pushCoeff O lam = lam ∘ O`. -/
def pushCoeff (O : X ≃ₗᵢ[ℝ] X) (lam : X → ℝ) : X → ℝ := fun y => lam (O y)

/-- Производная `O` как непрерывного линейного отображения. -/
theorem hasFDerivAt_linearIsometryEquiv (O : X ≃ₗᵢ[ℝ] X) (x : X) :
    HasFDerivAt (fun y => O y) O.toContinuousLinearMap x :=
  O.toContinuousLinearMap.hasFDerivAt

/-- Производная обратного отображения. -/
theorem hasFDerivAt_linearIsometryEquiv_symm (O : X ≃ₗᵢ[ℝ] X) (x : X) :
    HasFDerivAt (fun y => O.symm y) O.symm.toContinuousLinearMap x :=
  O.symm.toContinuousLinearMap.hasFDerivAt

/-- Гладкость переноса скалярного коэффициента. -/
theorem contDiff_pushCoeff (O : X ≃ₗᵢ[ℝ] X) {n : ℕ∞} {f : X → ℝ}
    (hf : ContDiff ℝ n f) : ContDiff ℝ n (pushCoeff O f) :=
  hf.comp O.toContinuousLinearMap.contDiff

/-- Гладкость переноса поля. -/
theorem contDiff_pullO (O : X ≃ₗᵢ[ℝ] X) {n : ℕ∞} {u : X → V}
    (hu : ContDiff ℝ n u) : ContDiff ℝ n (pullO O u) := by
  unfold pullO
  exact O.symm.toContinuousLinearMap.contDiff.comp (hu.comp O.toContinuousLinearMap.contDiff)

/-- Цепное правило: производная переноса поля. -/
theorem fderiv_pullO (O : X ≃ₗᵢ[ℝ] X) (u : X → V) (x : X)
    (hu : DifferentiableAt ℝ u (O x)) :
    fderiv ℝ (pullO O u) x
      = O.symm.toContinuousLinearMap.comp
          ((fderiv ℝ u (O x)).comp O.toContinuousLinearMap) := by
  have hcomp : HasFDerivAt (fun y => u (O y))
      ((fderiv ℝ u (O x)).comp O.toContinuousLinearMap) x :=
    hu.hasFDerivAt.comp x (hasFDerivAt_linearIsometryEquiv O x)
  have h := (hasFDerivAt_linearIsometryEquiv_symm O (u (O x))).comp x hcomp
  exact h.fderiv

/-- Координатная производная переноса поля. -/
theorem coordDeriv_pullO (O : X ≃ₗᵢ[ℝ] X) (u : X → V) (x : X)
    (hu : DifferentiableAt ℝ u (O x)) (i : Fin 3) :
    coordDeriv (pullO O u) i x
      = O.symm (fderiv ℝ u (O x) (O (coordVector i))) := by
  rw [coordDeriv, fderiv_pullO O u x hu]
  rfl

-- ============================================================================
-- Шаг 2: инвариантность следа под ортогональным сопряжением
-- ============================================================================

/-- Диагональная сумма оператора по стандартному базису инвариантна относительно
ортогонального сопряжения: `∑ ⟪O eᵢ, T (O eᵢ)⟫ = ∑ ⟪eᵢ, T eᵢ⟫`. -/
theorem sum_inner_comp_linearIsometryEquiv (O : X ≃ₗᵢ[ℝ] X) (T : X →L[ℝ] X) :
    ∑ i, ⟪O (coordVector i), T (O (coordVector i))⟫_ℝ
      = ∑ i, ⟪coordVector i, T (coordVector i)⟫_ℝ := by
  set T' : X →ₗ[ℝ] X := (O.symm : X →ₗ[ℝ] X).comp (T.toLinearMap.comp (O : X →ₗ[ℝ] X))
    with hT'
  have hleft : ∑ i, ⟪O (coordVector i), T (O (coordVector i))⟫_ℝ
      = T'.trace ℝ X := by
    rw [LinearMap.trace_eq_sum_inner T' stdONB]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [stdONB_apply]
    show ⟪O (coordVector i), T (O (coordVector i))⟫_ℝ = ⟪coordVector i, T' (coordVector i)⟫_ℝ
    rw [hT']
    simp only [LinearMap.comp_apply]
    rw [← LinearIsometryEquiv.inner_map_map O.symm (O (coordVector i)) (T (O (coordVector i))),
      LinearIsometryEquiv.symm_apply_apply]
    rfl
  have hright : ∑ i, ⟪coordVector i, T (coordVector i)⟫_ℝ = T.trace ℝ X := by
    rw [LinearMap.trace_eq_sum_inner T stdONB]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [stdONB_apply]
    rfl
  have htrace : T'.trace ℝ X = T.trace ℝ X := by
    rw [hT']
    have h1 : ((O.symm : X →ₗ[ℝ] X).comp (T.toLinearMap.comp (O : X →ₗ[ℝ] X)))
        = ((O.symm : X →ₗ[ℝ] X).comp T.toLinearMap) * (O : X →ₗ[ℝ] X) := rfl
    rw [h1, LinearMap.trace_mul_comm]
    have h2 : (O : X →ₗ[ℝ] X) * ((O.symm : X →ₗ[ℝ] X).comp T.toLinearMap)
        = ((O : X →ₗ[ℝ] X) * (O.symm : X →ₗ[ℝ] X)).comp T.toLinearMap := rfl
    rw [h2]
    have h3 : (O : X →ₗ[ℝ] X) * (O.symm : X →ₗ[ℝ] X) = LinearMap.id := by
      ext v
      simp
    rw [h3, LinearMap.id_comp]
  rw [hleft, hright, htrace]

/-- Версия шага 2 для билинейной формы, заданной линейным оператором через
скалярное произведение: `∑ B (O eᵢ) (O eᵢ) = ∑ B eᵢ eᵢ`. -/
theorem sum_bilin_comp_linearIsometryEquiv (O : X ≃ₗᵢ[ℝ] X)
    (B : X →L[ℝ] X →L[ℝ] ℝ) :
    ∑ i, B (O (coordVector i)) (O (coordVector i))
      = ∑ i, B (coordVector i) (coordVector i) := by
  set T : X →L[ℝ] X := InnerProductSpace.continuousLinearMapOfBilin B with hT
  calc ∑ i, B (O (coordVector i)) (O (coordVector i))
      = ∑ i, ⟪T (O (coordVector i)), O (coordVector i)⟫_ℝ := by
        refine Finset.sum_congr rfl fun i _ => ?_
        exact (InnerProductSpace.continuousLinearMapOfBilin_apply B _ _).symm
    _ = ∑ i, ⟪O (coordVector i), T (O (coordVector i))⟫_ℝ := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [real_inner_comm]
    _ = ∑ i, ⟪coordVector i, T (coordVector i)⟫_ℝ :=
        sum_inner_comp_linearIsometryEquiv O T
    _ = ∑ i, ⟪T (coordVector i), coordVector i⟫_ℝ := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [real_inner_comm]
    _ = ∑ i, B (coordVector i) (coordVector i) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        exact InnerProductSpace.continuousLinearMapOfBilin_apply B _ _

-- ============================================================================
-- Шаг 3: инвариантность `divV`, `gradS`, `laplaceS`
-- ============================================================================

/-- Дивергенция переноса поля: `div (O⁻¹ ∘ u ∘ O) (O x) = div u (O (O x))` — иначе
говоря, `div (pullO O u) = (div u) ∘ O`. -/
theorem divV_pullO (O : X ≃ₗᵢ[ℝ] X) (u : X → V) (y : X)
    (hu : DifferentiableAt ℝ u (O y)) :
    divV (pullO O u) y = divV u (O y) := by
  unfold divV
  have h1 : ∑ i, (fderiv ℝ (pullO O u) y (coordVector i)) i
      = ∑ i, ⟪O (coordVector i), fderiv ℝ u (O y) (O (coordVector i))⟫_ℝ := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [show (fderiv ℝ (pullO O u) y (coordVector i)) i
        = (coordDeriv (pullO O u) i y) i from rfl, coordDeriv_pullO O u y hu,
      ← inner_coordVector]
    have h := LinearIsometryEquiv.inner_map_map O.symm (O (coordVector i))
      (fderiv ℝ u (O y) (O (coordVector i)))
    rwa [LinearIsometryEquiv.symm_apply_apply] at h
  have h2 : ∑ i, ⟪O (coordVector i), fderiv ℝ u (O y) (O (coordVector i))⟫_ℝ
      = ∑ i, ⟪coordVector i, fderiv ℝ u (O y) (coordVector i)⟫_ℝ :=
    sum_inner_comp_linearIsometryEquiv O _
  have h3 : ∑ i, ⟪coordVector i, fderiv ℝ u (O y) (coordVector i)⟫_ℝ
      = ∑ i, (fderiv ℝ u (O y) (coordVector i)) i := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [inner_coordVector]
  rw [h1, h2, h3]

/-- Градиент переноса скалярного коэффициента: `∇ (f ∘ O) y = O⁻¹ (∇ f (O y))`. -/
theorem gradS_pushCoeff (O : X ≃ₗᵢ[ℝ] X) (f : X → ℝ) (y : X)
    (hf : DifferentiableAt ℝ f (O y)) :
    gradS (pushCoeff O f) y = O.symm (gradS f (O y)) := by
  apply withLp_ext_coord
  intro k
  have hO : HasFDerivAt (fun z => O z) O.toContinuousLinearMap y :=
    hasFDerivAt_linearIsometryEquiv O y
  have hfd : fderiv ℝ (pushCoeff O f) y
      = (fderiv ℝ f (O y)).comp O.toContinuousLinearMap := by
    have h := fderiv_comp (x := y) (f := fun z => O z) (g := f) hf hO.differentiableAt
    have hfdO : fderiv ℝ (fun z => O z) y = O.toContinuousLinearMap := hO.fderiv
    rw [hfdO] at h
    exact h
  rw [gradS_apply, hfd]
  simp only [ContinuousLinearMap.comp_apply]
  have h2 : (O.symm (gradS f (O y))) k = ⟪O (coordVector k), gradS f (O y)⟫_ℝ := by
    rw [← inner_coordVector]
    have h := LinearIsometryEquiv.inner_map_map O.symm (O (coordVector k)) (gradS f (O y))
    rwa [LinearIsometryEquiv.symm_apply_apply] at h
  rw [h2, inner_gradS]
  rfl

-- ============================================================================
-- Шаг 4: инвариантность скалярного лапласиана
-- ============================================================================

/-- Вторая производная скалярной функции: `d/dw [∂ᵥ f] = (D²f).flip v`. -/
theorem fderiv_apply_eq_hess (f : X → ℝ) (hf : ContDiff ℝ 2 f) (v x : X) :
    fderiv ℝ (fun w => fderiv ℝ f w v) x = (fderiv ℝ (fderiv ℝ f) x).flip v := by
  have hc : DifferentiableAt ℝ (fderiv ℝ f) x :=
    (hf.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num) _
  have hclm : DifferentiableAt ℝ (ContinuousLinearMap.apply ℝ ℝ v)
      ((fderiv ℝ f) x) := ContinuousLinearMap.differentiableAt _
  have hfun : (fun w => fderiv ℝ f w v)
      = (ContinuousLinearMap.apply ℝ ℝ v) ∘ (fderiv ℝ f) := rfl
  rw [hfun, fderiv_comp (x := x) (g := ContinuousLinearMap.apply ℝ ℝ v) hclm hc]
  rw [ContinuousLinearMap.fderiv]
  rfl

/-- Скалярный лапласиан инвариантен относительно переноса: `Δ (f ∘ O) y = Δ f (O y)`. -/
theorem laplaceS_comp_pull (O : X ≃ₗᵢ[ℝ] X) (f : X → ℝ) (hf : ContDiff ℝ 2 f) (y : X) :
    laplaceS (fun z => f (O z)) y = laplaceS f (O y) := by
  have hfd : ∀ z, fderiv ℝ (fun z => f (O z)) z
      = (fderiv ℝ f (O z)).comp O.toContinuousLinearMap := by
    intro z
    have hO : HasFDerivAt (fun z => O z) O.toContinuousLinearMap z :=
      hasFDerivAt_linearIsometryEquiv O z
    have h := fderiv_comp (x := z) (f := fun z => O z) (g := f)
      (hf.differentiable (by norm_num) (O z)) hO.differentiableAt
    rw [hO.fderiv] at h
    exact h
  unfold laplaceS
  calc ∑ i, fderiv ℝ (fun z => fderiv ℝ (fun z => f (O z)) z (coordVector i)) y (coordVector i)
      = ∑ i, ((fderiv ℝ (fderiv ℝ f) (O y)).flip (O (coordVector i))) (O (coordVector i)) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        have hfun : (fun z => fderiv ℝ (fun z => f (O z)) z (coordVector i))
            = (fun w => fderiv ℝ f w (O (coordVector i))) ∘ O := by
          funext z
          rw [hfd z]
          rfl
        rw [hfun]
        have hO : HasFDerivAt (fun z => O z) O.toContinuousLinearMap y :=
          hasFDerivAt_linearIsometryEquiv O y
        have hφ : DifferentiableAt ℝ (fun w => fderiv ℝ f w (O (coordVector i))) (O y) := by
          have hc : DifferentiableAt ℝ (fderiv ℝ f) (O y) :=
            (hf.fderiv_right (m := 1) (by norm_num)).differentiable (by norm_num) _
          exact hc.clm_apply (differentiableAt_const _)
        rw [fderiv_comp (x := y) (f := fun z => O z)
          (g := fun w => fderiv ℝ f w (O (coordVector i))) hφ hO.differentiableAt, hO.fderiv]
        rw [fderiv_apply_eq_hess f hf]
        rfl
    _ = ∑ i, ((fderiv ℝ (fderiv ℝ f) (O y)).flip (coordVector i)) (coordVector i) :=
        sum_bilin_comp_linearIsometryEquiv O (fderiv ℝ (fderiv ℝ f) (O y)).flip
    _ = ∑ i, fderiv ℝ (fun w => fderiv ℝ f w (coordVector i)) (O y) (coordVector i) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [fderiv_apply_eq_hess f hf]

-- ============================================================================
-- Шаг 5: линейность `laplaceS` по аргументу
-- ============================================================================

/-- Лапласиан конечной линейной комбинации. -/
theorem laplaceS_finset_sum {ι : Type*} (s : Finset ι) (c : ι → ℝ) (g : ι → X → ℝ)
    (hg : ∀ k ∈ s, ContDiff ℝ 2 (g k)) (x : X) :
    laplaceS (fun w => ∑ k ∈ s, c k * g k w) x = ∑ k ∈ s, c k * laplaceS (g k) x := by
  classical
  induction s using Finset.induction_on with
  | empty =>
      have h0 : (fun w => ∑ k ∈ (∅ : Finset ι), c k * g k w) = fun _ => (0 : ℝ) := by
        funext w
        simp
      rw [h0]
      simp [laplaceS]
  | insert a s ha ih =>
      have hsplit : (fun w => ∑ k ∈ insert a s, c k * g k w)
          = fun w => c a * g a w + ∑ k ∈ s, c k * g k w := by
        funext w
        rw [Finset.sum_insert ha]
      rw [hsplit]
      rw [laplaceS_add (fun w => c a * g a w) (fun w => ∑ k ∈ s, c k * g k w) x
        (contDiff_const.mul (hg a (Finset.mem_insert_self a s)))
        (ContDiff.sum fun k hk => contDiff_const.mul (hg k (Finset.mem_insert_of_mem hk)))]
      rw [laplaceS_const_mul (c a) (g a) x (hg a (Finset.mem_insert_self a s))]
      rw [ih (fun k hk => hg k (Finset.mem_insert_of_mem hk)), Finset.sum_insert ha]

/-- Гладкость проекции поля на фиксированный вектор. -/
theorem contDiff_inner_pull (u : X → V) (hu : ContDiff ℝ 2 u) (c : X) :
    ContDiff ℝ 2 (fun w => ⟪c, u w⟫_ℝ) := by
  have h : ContDiff ℝ 2 (fun w => ⟪u w, c⟫_ℝ) := ContDiff.inner ℝ hu contDiff_const
  rwa [show (fun w => ⟪u w, c⟫_ℝ) = (fun w => ⟪c, u w⟫_ℝ) from
    funext (fun w => real_inner_comm _ _)] at h

-- ============================================================================
-- Шаг 6: инвариантность векторного лапласиана
-- ============================================================================

/-- Компонента векторного лапласиана есть скалярный лапласиан проекции. -/
theorem laplaceV_apply_eq_laplaceS (u : X → V) (hu : ContDiff ℝ 2 u) (x : X) (k : Fin 3) :
    laplaceV u x k = laplaceS (fun w => ⟪coordVector k, u w⟫_ℝ) x := by
  have hcomp : laplaceV u x k
      = ∑ i, fderiv ℝ (fun y => fderiv ℝ u y (coordVector i) k) x (coordVector i) := by
    unfold laplaceV
    rw [WithLp.ofLp_sum, Finset.sum_apply, Finset.sum_eq_single k]
    · rw [PiLp.smul_apply, smul_eq_mul, coordVector_apply, ite_eq_left rfl, mul_one]
    · intro j _ hjk
      rw [PiLp.smul_apply, smul_eq_mul, coordVector_apply, ite_eq_right (fun h => hjk h.symm),
        mul_zero]
    · intro hk
      exact absurd (Finset.mem_univ k) hk
  rw [hcomp]
  unfold laplaceS
  refine Finset.sum_congr rfl fun i _ => ?_
  have hfun : (fun y => fderiv ℝ u y (coordVector i) k)
      = fun y => fderiv ℝ (fun w => ⟪coordVector k, u w⟫_ℝ) y (coordVector i) := by
    funext y
    have hc : DifferentiableAt ℝ u y := hu.differentiable (by norm_num) y
    have hinner : HasFDerivAt (fun w => ⟪coordVector k, u w⟫_ℝ)
        ((innerSL ℝ (coordVector k)).comp (fderiv ℝ u y)) y :=
      (innerSL ℝ (coordVector k)).hasFDerivAt.comp y hc.hasFDerivAt
    rw [hinner.fderiv]
    simp [inner_coordVector]
  rw [hfun]

/-- Векторный лапласиан ковариантен: `Δ (O⁻¹ ∘ u ∘ O) = O⁻¹ ∘ Δ u ∘ O`. -/
theorem laplaceV_pullO (O : X ≃ₗᵢ[ℝ] X) (u : X → V) (hu : ContDiff ℝ 2 u) (y : X) :
    laplaceV (pullO O u) y = O.symm (laplaceV u (O y)) := by
  apply withLp_ext_coord
  intro k
  have hu' : ContDiff ℝ 2 (pullO O u) := contDiff_pullO O hu
  rw [laplaceV_apply_eq_laplaceS (pullO O u) hu' y k]
  have hinner : ∀ w, ⟪coordVector k, pullO O u w⟫_ℝ = ⟪O (coordVector k), u (O w)⟫_ℝ := by
    intro w
    show ⟪coordVector k, O.symm (u (O w))⟫_ℝ = ⟪O (coordVector k), u (O w)⟫_ℝ
    rw [← LinearIsometryEquiv.inner_map_map O.symm (O (coordVector k)) (u (O w)),
      LinearIsometryEquiv.symm_apply_apply]
  rw [funext hinner]
  have hinnerCD : ContDiff ℝ 2 (fun w => ⟪O (coordVector k), u w⟫_ℝ) :=
    contDiff_inner_pull u hu (O (coordVector k))
  rw [laplaceS_comp_pull O (fun w => ⟪O (coordVector k), u w⟫_ℝ) hinnerCD y]
  have hlin : (fun w => ⟪O (coordVector k), u w⟫_ℝ)
      = fun w => ∑ k' : Fin 3, (O (coordVector k)) k' * ⟪coordVector k', u w⟫_ℝ := by
    funext w
    rw [inner_eq_sum_coord]
    refine Finset.sum_congr rfl fun k' _ => ?_
    rw [inner_coordVector]
  rw [hlin, laplaceS_finset_sum Finset.univ (fun k' => (O (coordVector k)) k')
    (fun k' w => ⟪coordVector k', u w⟫_ℝ) (fun k' _ => contDiff_inner_pull u hu (coordVector k')) (O y)]
  rw [show (O.symm (laplaceV u (O y))) k
      = ∑ k' : Fin 3, (O (coordVector k)) k' * laplaceV u (O y) k' from by
    rw [← inner_coordVector]
    have h := LinearIsometryEquiv.inner_map_map O.symm (O (coordVector k)) (laplaceV u (O y))
    rw [LinearIsometryEquiv.symm_apply_apply] at h
    rw [h, inner_eq_sum_coord]]
  refine Finset.sum_congr rfl fun k' _ => ?_
  rw [laplaceV_apply_eq_laplaceS u hu (O y) k']

-- ============================================================================
-- Шаг 6b: разложение `∇μ` по произвольному ортонормированному базису
-- ============================================================================

/-- Координата образа: `(O⁻¹ w) j = ⟪O eⱼ, w⟫`. -/
theorem symm_apply_eq_inner (O : X ≃ₗᵢ[ℝ] X) (w : X) (j : Fin 3) :
    O.symm w j = ⟪O (coordVector j), w⟫_ℝ := by
  rw [show O.symm w j = ⟪coordVector j, O.symm w⟫_ℝ from (inner_coordVector (O.symm w) j).symm]
  have h := LinearIsometryEquiv.inner_map_map O.symm (O (coordVector j)) w
  rwa [LinearIsometryEquiv.symm_apply_apply] at h

/-- Разложение градиента по повёрнутому базису: `∑ f'(O eⱼ) • O eⱼ = ∇f`. -/
theorem sum_fderiv_mul_linearIsometryEquiv (O : X ≃ₗᵢ[ℝ] X) (mu : X → ℝ) (y : X) :
    ∑ j, fderiv ℝ mu (O y) (O (coordVector j)) • O (coordVector j) = gradS mu (O y) := by
  have h := sum_inner_smul_coordVector (O.symm (gradS mu (O y)))
  have h2 : ∑ j, ⟪O.symm (gradS mu (O y)), coordVector j⟫_ℝ • O (coordVector j)
      = O (O.symm (gradS mu (O y))) := by
    conv_rhs => rw [← h]
    rw [map_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [map_smul]
  rw [LinearIsometryEquiv.apply_symm_apply] at h2
  rw [← h2]
  refine Finset.sum_congr rfl fun j _ => ?_
  have h1 : fderiv ℝ mu (O y) (O (coordVector j)) = ⟪O (coordVector j), gradS mu (O y)⟫_ℝ :=
    (inner_gradS (O (coordVector j)) mu (O y)).symm
  have h3 : ⟪O.symm (gradS mu (O y)), coordVector j⟫_ℝ
      = ⟪O (coordVector j), gradS mu (O y)⟫_ℝ := by
    have h := LinearIsometryEquiv.inner_map_map O.symm (gradS mu (O y)) (O (coordVector j))
    rw [LinearIsometryEquiv.symm_apply_apply] at h
    rw [h, real_inner_comm]
  rw [h1, h3]

/-- Разложение градиента по стандартному базису: `∑ f'(eⱼ) • eⱼ = ∇f`. -/
theorem sum_fderiv_mul_coordVector (mu : X → ℝ) (x : X) :
    ∑ j, fderiv ℝ mu x (coordVector j) • coordVector j = gradS mu x := by
  have h := sum_fderiv_mul_linearIsometryEquiv (LinearIsometryEquiv.refl ℝ X) mu x
  simpa using h

-- ============================================================================
-- Шаг 6c: `strainGradMul` через сопряжённый оператор
-- ============================================================================

/-- `strainGradMul` равен половине суммы `Du (∇μ) + Duᵀ (∇μ)`. -/
theorem strainGradMul_eq_half_add (u : X → V) (mu : X → ℝ) (x : X) :
    strainGradMul u mu x
      = (1 / 2 : ℝ) • ((fderiv ℝ u x) (gradS mu x)
          + (fderiv ℝ u x).adjoint (gradS mu x)) := by
  apply withLp_ext_coord
  intro k
  have hL : strainGradMul u mu x k
      = ∑ j, fderiv ℝ mu x (coordVector j)
          * ((coordDeriv u j x k + coordDeriv u k x j) / 2) := by
    unfold strainGradMul
    rw [WithLp.ofLp_sum, Finset.sum_apply]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [PiLp.smul_apply, smul_eq_mul]
  have hA : (fderiv ℝ u x) (gradS mu x)
      = ∑ j, fderiv ℝ mu x (coordVector j) • (fderiv ℝ u x) (coordVector j) := by
    rw [← sum_fderiv_mul_coordVector]
    rw [map_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [map_smul]
  have hB : (fderiv ℝ u x).adjoint (gradS mu x)
      = ∑ j, fderiv ℝ mu x (coordVector j) • (fderiv ℝ u x).adjoint (coordVector j) := by
    rw [← sum_fderiv_mul_coordVector]
    rw [map_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [map_smul]
  have hsumA : (∑ j, fderiv ℝ mu x (coordVector j) • (fderiv ℝ u x) (coordVector j)).ofLp k
      = ∑ j, fderiv ℝ mu x (coordVector j) * (coordDeriv u j x).ofLp k := by
    rw [WithLp.ofLp_sum, Finset.sum_apply]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [PiLp.smul_apply, smul_eq_mul]
    rfl
  have hsumB : (∑ j,
        fderiv ℝ mu x (coordVector j) • (fderiv ℝ u x).adjoint (coordVector j)).ofLp k
      = ∑ j, fderiv ℝ mu x (coordVector j) * (coordDeriv u k x).ofLp j := by
    rw [WithLp.ofLp_sum, Finset.sum_apply]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [PiLp.smul_apply, smul_eq_mul]
    congr 1
    rw [show ((fderiv ℝ u x).adjoint (coordVector j)).ofLp k
        = ⟪coordVector k, (fderiv ℝ u x).adjoint (coordVector j)⟫_ℝ from
      (inner_coordVector _ _).symm]
    rw [ContinuousLinearMap.adjoint_inner_right, real_inner_comm, inner_coordVector]
    rfl
  have hR : ((1 / 2 : ℝ) • ((fderiv ℝ u x) (gradS mu x)
        + (fderiv ℝ u x).adjoint (gradS mu x))) k
      = ∑ j, fderiv ℝ mu x (coordVector j)
          * ((coordDeriv u j x k + coordDeriv u k x j) / 2) := by
    rw [hA, hB, PiLp.smul_apply, smul_eq_mul, PiLp.add_apply, hsumA, hsumB,
      ← Finset.sum_add_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [hL, hR]

/-- Сопряжённый к перенесённому оператору: `(O⁻¹ T O)ᵀ = O⁻¹ Tᵀ O`. -/
theorem adjoint_comp_pullO (O : X ≃ₗᵢ[ℝ] X) (T : X →L[ℝ] X) :
    (O.symm.toContinuousLinearMap.comp (T.comp O.toContinuousLinearMap)).adjoint
      = O.symm.toContinuousLinearMap.comp (T.adjoint.comp O.toContinuousLinearMap) := by
  apply ContinuousLinearMap.ext
  intro z
  apply ext_inner_right ℝ
  intro v
  rw [ContinuousLinearMap.adjoint_inner_left]
  simp only [ContinuousLinearMap.comp_apply]
  change ⟪z, O.symm (T (O v))⟫_ℝ = ⟪O.symm (T.adjoint (O z)), v⟫_ℝ
  have h1 : ⟪z, O.symm (T (O v))⟫_ℝ = ⟪O z, T (O v)⟫_ℝ := by
    rw [← LinearIsometryEquiv.inner_map_map O z (O.symm (T (O v))),
      LinearIsometryEquiv.apply_symm_apply]
  have h2 : ⟪O.symm ((ContinuousLinearMap.adjoint T) (O z)), v⟫_ℝ
      = ⟪O z, T (O v)⟫_ℝ := by
    have h := LinearIsometryEquiv.inner_map_map O.symm
      ((ContinuousLinearMap.adjoint T) (O z)) (O v)
    rw [LinearIsometryEquiv.symm_apply_apply] at h
    rw [h, ContinuousLinearMap.adjoint_inner_left]
  rw [h1, h2]

/-- `strainGradMul` ковариантен: `(∑ ∂ⱼ(μ∘O) ε(O⁻¹uO)) = O⁻¹ (∑ ∂ⱼμ ε(u))`. -/
theorem strainGradMul_pullO (O : X ≃ₗᵢ[ℝ] X) (u : X → V) (hu : ContDiff ℝ 2 u)
    (mu : X → ℝ) (hm : ContDiff ℝ 1 mu) (y : X) :
    strainGradMul (pullO O u) (pushCoeff O mu) y
      = O.symm (strainGradMul u mu (O y)) := by
  have hu' : ContDiff ℝ 2 (pullO O u) := contDiff_pullO O hu
  rw [strainGradMul_eq_half_add u mu (O y)]
  rw [strainGradMul_eq_half_add (pullO O u) (pushCoeff O mu) y]
  rw [gradS_pushCoeff O mu y (hm.differentiable (by norm_num) (O y))]
  rw [fderiv_pullO O u y (hu.differentiable (by norm_num) (O y))]
  rw [adjoint_comp_pullO]
  simp only [ContinuousLinearMap.comp_apply]
  rw [← map_add, ← map_smul]
  have hbase : ∀ v : X, (LinearMap.toContinuousLinearMap (↑O.toLinearEquiv : X →ₗ[ℝ] X))
      (O.symm v) = v :=
    fun v => LinearIsometryEquiv.apply_symm_apply O v
  rw [hbase]
  have hcoe : ∀ w : X,
      (LinearMap.toContinuousLinearMap (↑O.symm.toLinearEquiv : X →ₗ[ℝ] X)) w = O.symm w :=
    fun w => rfl
  rw [hcoe]



/-- `gradDiv` ковариантен: `∇div (O⁻¹ ∘ u ∘ O) = O⁻¹ ∘ ∇div u ∘ O`. -/
theorem gradDiv_pullO (O : X ≃ₗᵢ[ℝ] X) (u : X → V) (hu : ContDiff ℝ 2 u) (y : X) :
    gradDiv (pullO O u) y = O.symm (gradDiv u (O y)) := by
  have hu' : ContDiff ℝ 2 (pullO O u) := contDiff_pullO O hu
  have h1 : divV (pullO O u) y = divV u (O y) :=
    divV_pullO O u y (hu.differentiable (by norm_num) (O y))
  have h2 : gradDiv (pullO O u) y = gradS (fun z => divV u (O z)) y := by
    show gradS (divV (pullO O u)) y = gradS (fun z => divV u (O z)) y
    rw [show divV (pullO O u) = fun z => divV u (O z) from
      funext (fun z => divV_pullO O u z (hu.differentiable (by norm_num) (O z)))]
  rw [h2]
  change gradS (pushCoeff O (divV u)) y = O.symm (gradDiv u (O y))
  rw [gradS_pushCoeff O (divV u) y (differentiableAt_divV u hu (O y))]
  rfl

/-- Оператор Ламэ с постоянными коэффициентами ковариантен относительно
ортогональных замен координат. -/
theorem divStress_const_pullO (O : X ≃ₗᵢ[ℝ] X) (lam mu : ℝ) (u : X → V)
    (hu : ContDiff ℝ 2 u) (y : X) :
    divStress (fun _ => lam) (fun _ => mu) (pullO O u) y
      = O.symm (divStress (fun _ => lam) (fun _ => mu) u (O y)) := by
  have hu' : ContDiff ℝ 2 (pullO O u) := contDiff_pullO O hu
  rw [lame_divStress_expansion (fun _ => lam) (fun _ => mu) (pullO O u) y hu'
      contDiff_const contDiff_const]
  rw [lame_divStress_expansion (fun _ => lam) (fun _ => mu) u (O y) hu
      contDiff_const contDiff_const]
  rw [strainGradMul_const, strainGradMul_const]
  simp only [gradS_of_const, smul_zero, add_zero]
  rw [laplaceV_pullO O u hu y, gradDiv_pullO O u hu y]
  simp only [map_add, map_smul]

/-- **Ковариантность оператора Ламэ**:
`divStress (λ∘O) (μ∘O) (O⁻¹ ∘ u ∘ O) = O⁻¹ ∘ divStress λ μ u ∘ O`
для любого ортогонального `O`. -/
theorem divStress_pullO (O : X ≃ₗᵢ[ℝ] X) (lam mu : X → ℝ) (u : X → V)
    (hu : ContDiff ℝ 2 u) (hl : ContDiff ℝ 1 lam) (hm : ContDiff ℝ 1 mu) (y : X) :
    divStress (pushCoeff O lam) (pushCoeff O mu) (pullO O u) y
      = O.symm (divStress lam mu u (O y)) := by
  have hu' : ContDiff ℝ 2 (pullO O u) := contDiff_pullO O hu
  have hl' : ContDiff ℝ 1 (pushCoeff O lam) := contDiff_pushCoeff O hl
  have hm' : ContDiff ℝ 1 (pushCoeff O mu) := contDiff_pushCoeff O hm
  rw [lame_divStress_expansion (pushCoeff O lam) (pushCoeff O mu) (pullO O u) y
    hu' hl' hm']
  rw [lame_divStress_expansion lam mu u (O y) hu hl hm]
  rw [laplaceV_pullO O u hu y, gradDiv_pullO O u hu y,
    divV_pullO O u y (hu.differentiable (by norm_num) (O y)),
    gradS_pushCoeff O lam y (hl.differentiable (by norm_num) (O y)),
    strainGradMul_pullO O u hu mu hm y]
  simp only [pushCoeff, map_add, map_smul]
  rw [show O.symm (2 • strainGradMul u mu (O y)) = 2 • O.symm (strainGradMul u mu (O y))
    from map_nsmul O.symm 2 _]

-- ============================================================================
-- Шаг 7b: перенос CGO-решения и слабое решение
-- ============================================================================

/-- Перенос поля `O ∘ u ∘ O⁻¹` после обратного переноса возвращает исходное поле. -/
theorem pullO_symm_comp (O : X ≃ₗᵢ[ℝ] X) (u : X → V) :
    pullO O (fun x => O (u (O.symm x))) = u := by
  funext z
  show O.symm (O (u (O.symm (O z)))) = u z
  rw [show O.symm (O z) = z from LinearIsometryEquiv.symm_apply_apply O z,
    show O.symm (O (u z)) = u z from LinearIsometryEquiv.symm_apply_apply O (u z)]

/-- Гладкость перенесённого поля `O ∘ u ∘ O⁻¹`. -/
theorem contDiff_symm_comp (O : X ≃ₗᵢ[ℝ] X) {n : ℕ∞} {u : X → V}
    (hu : ContDiff ℝ n u) : ContDiff ℝ n (fun x => O (u (O.symm x))) :=
  O.toContinuousLinearMap.contDiff.comp (hu.comp O.symm.toContinuousLinearMap.contDiff)

/-- **Перенос решения**: если `u` решает уравнение Ламэ в повёрнутых коэффициентах,
то `O ∘ u ∘ O⁻¹` решает уравнение в исходных коэффициентах. -/
theorem divStress_comp_linearIsometryEquiv (O : X ≃ₗᵢ[ℝ] X)
    (lam mu : X → ℝ) (u : X → V) (hu : ContDiff ℝ 2 u)
    (hl : ContDiff ℝ 1 lam) (hm : ContDiff ℝ 1 mu) (y : X) :
    divStress lam mu (fun x => O (u (O.symm x))) y
      = O (divStress (pushCoeff O lam) (pushCoeff O mu) u (O.symm y)) := by
  have hu' : ContDiff ℝ 2 (fun x => O (u (O.symm x))) := contDiff_symm_comp O hu
  have h := divStress_pullO O lam mu (fun x => O (u (O.symm x))) hu' hl hm (O.symm y)
  rw [pullO_symm_comp, LinearIsometryEquiv.apply_symm_apply] at h
  have h2 := congrArg (fun w => O w) h
  rw [LinearIsometryEquiv.apply_symm_apply] at h2
  exact h2.symm

/-- Обращение в нуль переносится: если `u` гармонична по Ламэ в повёрнутых
коэффициентах, то `O ∘ u ∘ O⁻¹` гармонична по Ламэ в исходных. -/
theorem divStress_comp_eq_zero (O : X ≃ₗᵢ[ℝ] X)
    (lam mu : X → ℝ) (u : X → V) (hu : ContDiff ℝ 2 u)
    (hl : ContDiff ℝ 1 lam) (hm : ContDiff ℝ 1 mu)
    (h0 : ∀ x, divStress (pushCoeff O lam) (pushCoeff O mu) u x = 0) (y : X) :
    divStress lam mu (fun x => O (u (O.symm x))) y = 0 := by
  rw [divStress_comp_linearIsometryEquiv O lam mu u hu hl hm y, h0]
  simp

/-- **Гладкое решение даёт комплексное слабое решение.** Пара гладких полей,
решающих уравнение Ламэ с нулевой правой частью, даёт `WeakSolutionC Ω K₀ G₀`. -/
theorem weakSolutionC_of_divStress_eq_zero
    (Ω : Set X) (hΩ : Domain Ω) (K0 G0 : X → ℝ)
    (hKG : Admissible Ω K0 G0)
    (u₁ u₂ : X → V) (h1 : ContDiff ℝ (⊤ : ℕ∞) u₁) (h2 : ContDiff ℝ (⊤ : ℕ∞) u₂)
    (hd1 : ∀ x ∈ Ω, divStress (lamFromBulk K0 G0) G0 u₁ x = 0)
    (hd2 : ∀ x ∈ Ω, divStress (lamFromBulk K0 G0) G0 u₂ x = 0) :
    WeakSolutionC Ω K0 G0
      ⟨toH1 Ω u₁ (memLp_of_contDiff_domain hΩ h1)
          (fun i => memLp_of_contDiff_domain hΩ (contDiff_coordDeriv_of_contDiff u₁ h1 i)) h1,
        toH1 Ω u₂ (memLp_of_contDiff_domain hΩ h2)
          (fun i => memLp_of_contDiff_domain hΩ (contDiff_coordDeriv_of_contDiff u₂ h2 i)) h2⟩ :=
  ⟨weakSolution_of_divStress_eq_zero Ω hΩ K0 G0 hKG u₁ h1
      (memLp_of_contDiff_domain hΩ h1)
      (fun i => memLp_of_contDiff_domain hΩ (contDiff_coordDeriv_of_contDiff u₁ h1 i)) hd1,
    weakSolution_of_divStress_eq_zero Ω hΩ K0 G0 hKG u₂ h2
      (memLp_of_contDiff_domain hΩ h2)
      (fun i => memLp_of_contDiff_domain hΩ (contDiff_coordDeriv_of_contDiff u₂ h2 i)) hd2⟩

/-- **Перенос CGO-решения.** Если `u` — гладкое решение повёрнутой задачи
`(K ∘ O, G ∘ O)`, то `O ∘ u ∘ O⁻¹` даёт комплексное слабое решение
`WeakSolutionC Ω K G` исходной задачи на `Ω` (вторая компонента нулевая). -/
theorem weakSolutionC_of_rotated_solution
    (Ω : Set X) (hΩ : Domain Ω) (O : X ≃ₗᵢ[ℝ] X)
    (K G : X → ℝ) (hKG : Admissible Ω K G)
    (hKtop : ContDiff ℝ (⊤ : ℕ∞) (lamFromBulk K G))
    (hGtop : ContDiff ℝ (⊤ : ℕ∞) G)
    (u : X → V) (hu : ContDiff ℝ (⊤ : ℕ∞) u)
    (h0 : ∀ x, divStress (pushCoeff O (lamFromBulk K G)) (pushCoeff O G) u x = 0) :
    WeakSolutionC Ω K G
      ⟨toH1 Ω (fun x => O (u (O.symm x)))
          (memLp_of_contDiff_domain hΩ (contDiff_symm_comp O hu))
          (fun i => memLp_of_contDiff_domain hΩ
            (contDiff_coordDeriv_of_contDiff _ (contDiff_symm_comp O hu) i))
          (contDiff_symm_comp O hu),
        toH1 Ω (fun _ => (0 : V)) (memLp_of_contDiff_domain hΩ contDiff_const)
          (fun i => memLp_of_contDiff_domain hΩ
            (contDiff_coordDeriv_of_contDiff _ contDiff_const i)) contDiff_const⟩ := by
  have hl : ContDiff ℝ 1 (lamFromBulk K G) := hKtop.of_le (m := 1) (WithTop.coe_le_coe.mpr le_top)
  have hm : ContDiff ℝ 1 G := hGtop.of_le (m := 1) (WithTop.coe_le_coe.mpr le_top)
  have hrot : ∀ y ∈ Ω, divStress (lamFromBulk K G) G
      (fun x => O (u (O.symm x))) y = 0 :=
    fun y _ => divStress_comp_eq_zero O (lamFromBulk K G) G u
      (hu.of_le (WithTop.coe_le_coe.mpr le_top)) hl hm h0 y
  refine ⟨weakSolution_of_divStress_eq_zero Ω hΩ K G hKG _ (contDiff_symm_comp O hu)
      (memLp_of_contDiff_domain hΩ (contDiff_symm_comp O hu))
      (fun i => memLp_of_contDiff_domain hΩ
        (contDiff_coordDeriv_of_contDiff _ (contDiff_symm_comp O hu) i)) hrot, ?_⟩
  exact weakSolution_of_divStress_eq_zero Ω hΩ K G hKG _ contDiff_const
    (memLp_of_contDiff_domain hΩ contDiff_const)
    (fun i => memLp_of_contDiff_domain hΩ
      (contDiff_coordDeriv_of_contDiff _ contDiff_const i))
    (fun x _ => by
      simp [divStress, stressTensor, divV, coordDeriv]
      funext k
      rfl)

-- ============================================================================
-- Шаг 8: выравнивание CGO-вектора поворотом
-- ============================================================================

/-- **Выравнивание единичного вектора.** Любой единичный вектор `w`
ортогональным преобразованием переводится в `e₂`. -/
theorem exists_linearIsometryEquiv_apply_unit (w : X) (hw : ‖w‖ = 1) :
    ∃ O : X ≃ₗᵢ[ℝ] X, O w = coordVector 2 := by
  have horth : Orthonormal ℝ (({0} : Set (Fin 3)).domRestrict (fun _ : Fin 3 => w)) := by
    rw [orthonormal_iff_ite]
    intro i j
    have hij : i = j := Subsingleton.elim i j
    subst hij
    rw [Set.domRestrict, real_inner_self_eq_norm_sq, hw]
    norm_num
  obtain ⟨b, hb⟩ := Orthonormal.exists_orthonormalBasis_extension_of_card_eq
    (𝕜 := ℝ) (E := X) (ι := Fin 3) (s := ({0} : Set (Fin 3)))
    (v := (fun _ : Fin 3 => w)) (by rw [finrank_euclideanSpace]) horth
  refine ⟨b.equiv stdONB (Equiv.swap 0 2), ?_⟩
  rw [show w = b 0 from (hb 0 (by simp)).symm]
  rw [OrthonormalBasis.equiv_apply_basis, stdONB_apply]
  rw [Equiv.swap_apply_left]

/-- **Выравнивание.** Любой ненулевой вектор `k` ортогональным преобразованием
переводится в `‖k‖ • e₂`: после поворота CGO-пара лежит в стандартной плоскости
`(e₀, e₁)` решётки `Z3` из `TorusCGOInvertibility.lean`. -/
theorem exists_linearIsometryEquiv_apply_eq_smul (k : X) (hk : k ≠ 0) :
    ∃ O : X ≃ₗᵢ[ℝ] X, O k = ‖k‖ • coordVector 2 := by
  have hk0 : (0 : ℝ) < ‖k‖ := norm_pos_iff.mpr hk
  set w : X := ‖k‖⁻¹ • k with hw
  have hwnorm : ‖w‖ = 1 := by
    rw [hw, norm_smul, Real.norm_eq_abs, abs_inv, abs_of_pos hk0,
      inv_mul_cancel₀ (ne_of_gt hk0)]
  obtain ⟨O, hO⟩ := exists_linearIsometryEquiv_apply_unit w hwnorm
  refine ⟨O, ?_⟩
  have hk_eq : k = ‖k‖ • w := by
    rw [hw, smul_smul, mul_inv_cancel₀ (ne_of_gt hk0), one_smul]
  conv_lhs => rw [hk_eq]
  rw [map_smul, hO]

/-- Обратная форма выравнивания: `O e₂ = k / ‖k‖`. -/
theorem exists_linearIsometryEquiv_apply_coord_eq (k : X) (hk : k ≠ 0) :
    ∃ O : X ≃ₗᵢ[ℝ] X, O (coordVector 2) = ‖k‖⁻¹ • k := by
  obtain ⟨O, hO⟩ := exists_linearIsometryEquiv_apply_eq_smul k hk
  refine ⟨O.symm, ?_⟩
  have h2 : ‖k‖ • O.symm (coordVector 2) = k := by
    rw [← map_smul, ← hO, LinearIsometryEquiv.symm_apply_apply]
  rw [eq_inv_smul_iff₀ (norm_ne_zero_iff.mpr hk)]
  exact h2

end

end Tev.L01.Continuum.Calderon
