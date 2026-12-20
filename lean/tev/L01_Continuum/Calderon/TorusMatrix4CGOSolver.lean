import Mathlib
import tev.L01_Continuum.Calderon.TorusCGOInvertibility
import tev.L01_Continuum.Calderon.TorusCGOSolver
import tev.L01_Continuum.Calderon.TorusDbarTransport

/-!
# Фаза C.4f: 4-компонентный матричный CGO-решатель и матричный перенос

Обобщение `TorusCGOSolver` и `TorusDbarTransport` на 4-компонентные поля
`(v, θ̃)` в гильбертовом пространстве `H4_Z3 = PiLp 2 (Fin 4 → ℓ²(ℤ³, ℂ))`.

Построены:

* `liftDiag4` — покомпонентный подъём скалярного оператора
  `T : H1_Z3 →L[ℂ] H1_Z3` на `H4_Z3` с сохранением оценки нормы;
* `cgoInverseOp4` (норма не больше `τ⁻¹`) и `cgoGradOp4` (норма не больше `4`),
  а также матричная теорема `cgo_matrix4_helmholtz_exists_unique` о существовании
  и единственности CGO-остатка с оценками `‖r‖ ≤ (2/τ) ‖rhs‖` и
  `‖cgoGradOp4 i (rhs - Q r)‖ ≤ 8 ‖rhs‖`;
* `dbarInverseOp` (норма не больше `2`), его 4-компонентный подъём
  `dbarInverseOp4` и матричная теорема переноса
  `dbar_matrix4_transport_exists_unique` при `‖B_plus‖ ≤ 1/4`.

Возмущённые операторы обратимы, потому что соответствующие сжимающие
множители меньше единицы (`M/τ ≤ 1/2` и `2 M_B ≤ 1/2`): отображения
`Φ r = T rhs - T (Q r)` и `Φ m = ∂̄⁻¹ rhs - ∂̄⁻¹ (B_plus m)` являются сжатиями,
и работает теорема Банаха о неподвижной точке.

Никаких `sorry` и пользовательских аксиом: всё выводится из Mathlib и ядра.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open scoped BigOperators ENNReal

/-- Одна компонента: `ℓ²(ℤ³, ℂ)`. -/
abbrev H1_Z3 := lp (fun _ : Z3 => ℂ) 2

/-- Четыре компоненты `(v, θ̃)`: `PiLp 2 (Fin 4 → ℓ²(ℤ³, ℂ))`. -/
abbrev H4_Z3 := PiLp 2 (fun _ : Fin 4 => H1_Z3)

-- ============================================================================
-- Покомпонентный подъём скалярных операторов
-- ============================================================================

/-- Покомпонентный линейный подъём: `(liftDiag4Lin T f) k = T (f k)`. -/
def liftDiag4Lin (T : H1_Z3 →L[ℂ] H1_Z3) : H4_Z3 →ₗ[ℂ] H4_Z3 where
  toFun f := WithLp.toLp 2 (fun k : Fin 4 => T (f k))
  map_add' f g := by
    apply PiLp.ext
    intro k
    simp
  map_smul' c f := by
    apply PiLp.ext
    intro k
    simp

/-- Действие `liftDiag4Lin` покомпонентно. -/
theorem liftDiag4Lin_apply (T : H1_Z3 →L[ℂ] H1_Z3) (f : H4_Z3) (k : Fin 4) :
    liftDiag4Lin T f k = T (f k) := rfl

/-- Оценка нормы покомпонентного подъёма: не больше `C`. -/
theorem liftDiag4Lin_norm_le (T : H1_Z3 →L[ℂ] H1_Z3) (C : ℝ) (hC : 0 ≤ C)
    (hT : ∀ f, ‖T f‖ ≤ C * ‖f‖) (f : H4_Z3) :
    ‖liftDiag4Lin T f‖ ≤ C * ‖f‖ := by
  have hsq : ‖liftDiag4Lin T f‖ ^ 2 ≤ (C * ‖f‖) ^ 2 := by
    calc ‖liftDiag4Lin T f‖ ^ 2
        = ∑ k : Fin 4, ‖liftDiag4Lin T f k‖ ^ 2 :=
          PiLp.norm_sq_eq_of_L2 (fun _ : Fin 4 => H1_Z3) (liftDiag4Lin T f)
      _ = ∑ k : Fin 4, ‖T (f k)‖ ^ 2 := rfl
      _ ≤ ∑ k : Fin 4, (C * ‖f k‖) ^ 2 :=
          Finset.sum_le_sum fun k _ => pow_le_pow_left₀ (norm_nonneg _) (hT (f k)) 2
      _ = C ^ 2 * ∑ k : Fin 4, ‖f k‖ ^ 2 := by
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun k _ => by ring
      _ = C ^ 2 * ‖f‖ ^ 2 := by
          rw [PiLp.norm_sq_eq_of_L2 (fun _ : Fin 4 => H1_Z3) f]
      _ = (C * ‖f‖) ^ 2 := by ring
  exact (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hC (norm_nonneg _))).mp hsq

/-- Покомпонентный подъём с явной константой оценки нормы. -/
def liftDiag4 (T : H1_Z3 →L[ℂ] H1_Z3) (C : ℝ) (hC : 0 ≤ C)
    (hT : ∀ f, ‖T f‖ ≤ C * ‖f‖) : H4_Z3 →L[ℂ] H4_Z3 :=
  (liftDiag4Lin T).mkContinuous C (liftDiag4Lin_norm_le T C hC hT)

/-- Действие `liftDiag4` покомпонентно. -/
theorem liftDiag4_apply (T : H1_Z3 →L[ℂ] H1_Z3) (C : ℝ) (hC : 0 ≤ C)
    (hT : ∀ f, ‖T f‖ ≤ C * ‖f‖) (f : H4_Z3) (k : Fin 4) :
    liftDiag4 T C hC hT f k = T (f k) := rfl

/-- Оценка нормы `liftDiag4`: не больше `C`. -/
theorem liftDiag4_norm_le (T : H1_Z3 →L[ℂ] H1_Z3) (C : ℝ) (hC : 0 ≤ C)
    (hT : ∀ f, ‖T f‖ ≤ C * ‖f‖) (f : H4_Z3) :
    ‖liftDiag4 T C hC hT f‖ ≤ C * ‖f‖ :=
  liftDiag4Lin_norm_le T C hC hT f

-- ============================================================================
-- 4-компонентные CGO-операторы
-- ============================================================================

/-- 4-компонентный обратный сдвинутый лапласиан: норма не больше `τ⁻¹`. -/
def cgoInverseOp4 (τ : ℝ) (hτ : 1 ≤ τ) : H4_Z3 →L[ℂ] H4_Z3 :=
  liftDiag4 (cgoInverseOp τ hτ) τ⁻¹ (inv_nonneg.mpr (by linarith))
    (fun f => cgoInverseOp_norm_le τ hτ f)

/-- Оценка нормы `cgoInverseOp4`: `‖cgoInverseOp4 τ f‖ ≤ τ⁻¹ ‖f‖`. -/
theorem cgoInverseOp4_norm_le (τ : ℝ) (hτ : 1 ≤ τ) (f : H4_Z3) :
    ‖cgoInverseOp4 τ hτ f‖ ≤ τ⁻¹ * ‖f‖ :=
  liftDiag4_norm_le (cgoInverseOp τ hτ) τ⁻¹ (inv_nonneg.mpr (by linarith))
    (fun f => cgoInverseOp_norm_le τ hτ f) f

/-- 4-компонентный градиентный оператор: норма не больше `4`. -/
def cgoGradOp4 (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) : H4_Z3 →L[ℂ] H4_Z3 :=
  liftDiag4 (cgoGradOp τ hτ i) 4 (by norm_num)
    (fun f => cgoGradOp_norm_le τ hτ i f)

/-- Оценка нормы `cgoGradOp4`: `‖cgoGradOp4 τ i f‖ ≤ 4 ‖f‖`. -/
theorem cgoGradOp4_norm_le (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) (f : H4_Z3) :
    ‖cgoGradOp4 τ hτ i f‖ ≤ 4 * ‖f‖ :=
  liftDiag4_norm_le (cgoGradOp τ hτ i) 4 (by norm_num)
    (fun f => cgoGradOp_norm_le τ hτ i f) f

-- ============================================================================
-- Матричная возмущённая задача Гельмгольца
-- ============================================================================

/-- Существование и единственность решения матричного уравнения
`r + T (Q r) = T rhs` при `‖Q‖ ≤ M` и `τ ≥ max 1 (2 M + 1)`, с оценками решения
и его CGO-градиента. -/
theorem cgo_matrix4_helmholtz_exists_unique
    (Q : H4_Z3 →L[ℂ] H4_Z3) (M τ : ℝ) (hM : 0 ≤ M) (hQ : ‖Q‖ ≤ M)
    (hτ : max 1 (2 * M + 1) ≤ τ) (rhs : H4_Z3) :
    ∃! r : H4_Z3, r + cgoInverseOp4 τ (le_trans (le_max_left _ _) hτ) (Q r)
        = cgoInverseOp4 τ (le_trans (le_max_left _ _) hτ) rhs ∧
      ‖r‖ ≤ (2 / τ) * ‖rhs‖ ∧
      ∀ i : Fin 3,
        ‖cgoGradOp4 τ (le_trans (le_max_left _ _) hτ) i (rhs - Q r)‖ ≤ 8 * ‖rhs‖ := by
  have hτ1 : 1 ≤ τ := le_trans (le_max_left _ _) hτ
  have hτ0 : 0 < τ := by linarith
  have h2M : 2 * M + 1 ≤ τ := le_trans (le_max_right _ _) hτ
  have hMτ_nonneg : 0 ≤ M / τ := div_nonneg hM (by linarith)
  have hMτ_lt_one : M / τ < 1 := by
    rw [div_lt_iff₀ hτ0]
    nlinarith
  have hMτ_le_half : M / τ ≤ 1 / 2 := by
    rw [div_le_iff₀ hτ0]
    nlinarith
  -- Сжатие `Φ r = T rhs - T (Q r)` с константой `M / τ`.
  have hlip : LipschitzWith ⟨M / τ, hMτ_nonneg⟩
      (fun r : H4_Z3 => cgoInverseOp4 τ hτ1 rhs - cgoInverseOp4 τ hτ1 (Q r)) := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    have hQxy : Q (x - y) = Q x - Q y := map_sub Q x y
    have hTsub : cgoInverseOp4 τ hτ1 (Q x - Q y) =
        cgoInverseOp4 τ hτ1 (Q x) - cgoInverseOp4 τ hτ1 (Q y) := map_sub _ _ _
    have hsub : (cgoInverseOp4 τ hτ1 rhs - cgoInverseOp4 τ hτ1 (Q x)) -
        (cgoInverseOp4 τ hτ1 rhs - cgoInverseOp4 τ hτ1 (Q y))
        = -(cgoInverseOp4 τ hτ1 (Q (x - y))) := by
      calc (cgoInverseOp4 τ hτ1 rhs - cgoInverseOp4 τ hτ1 (Q x)) -
            (cgoInverseOp4 τ hτ1 rhs - cgoInverseOp4 τ hτ1 (Q y))
          = cgoInverseOp4 τ hτ1 (Q y) - cgoInverseOp4 τ hτ1 (Q x) := sub_sub_sub_cancel_left _ _ _
        _ = -(cgoInverseOp4 τ hτ1 (Q x) - cgoInverseOp4 τ hτ1 (Q y)) := (neg_sub _ _).symm
        _ = -(cgoInverseOp4 τ hτ1 (Q x - Q y)) := by rw [hTsub]
        _ = -(cgoInverseOp4 τ hτ1 (Q (x - y))) := by rw [hQxy]
    calc dist (cgoInverseOp4 τ hτ1 rhs - cgoInverseOp4 τ hτ1 (Q x))
          (cgoInverseOp4 τ hτ1 rhs - cgoInverseOp4 τ hτ1 (Q y))
        = ‖(cgoInverseOp4 τ hτ1 rhs - cgoInverseOp4 τ hτ1 (Q x)) -
            (cgoInverseOp4 τ hτ1 rhs - cgoInverseOp4 τ hτ1 (Q y))‖ := dist_eq_norm _ _
      _ = ‖cgoInverseOp4 τ hτ1 (Q (x - y))‖ := by rw [hsub, norm_neg]
      _ ≤ τ⁻¹ * ‖Q (x - y)‖ := cgoInverseOp4_norm_le τ hτ1 (Q (x - y))
      _ ≤ τ⁻¹ * (M * ‖x - y‖) := by
          gcongr
          calc ‖Q (x - y)‖ ≤ ‖Q‖ * ‖x - y‖ := Q.le_opNorm _
            _ ≤ M * ‖x - y‖ := mul_le_mul_of_nonneg_right hQ (norm_nonneg _)
      _ = ((⟨M / τ, hMτ_nonneg⟩ : NNReal) : ℝ) * dist x y := by
          rw [dist_eq_norm]
          change τ⁻¹ * (M * ‖x - y‖) = (M / τ) * ‖x - y‖
          ring
  have hK_lt : (⟨M / τ, hMτ_nonneg⟩ : NNReal) < 1 := by
    refine NNReal.coe_lt_coe.mp ?_
    change (M / τ : ℝ) < (1 : ℝ)
    exact hMτ_lt_one
  have hct : ContractingWith ⟨M / τ, hMτ_nonneg⟩
      (fun r : H4_Z3 => cgoInverseOp4 τ hτ1 rhs - cgoInverseOp4 τ hτ1 (Q r)) :=
    ⟨hK_lt, hlip⟩
  obtain ⟨r, hrfix, -⟩ := hct.exists_fixedPoint (0 : H4_Z3) (edist_ne_top _ _)
  have hfix : cgoInverseOp4 τ hτ1 rhs - cgoInverseOp4 τ hτ1 (Q r) = r := by
    have h := hrfix.eq
    change cgoInverseOp4 τ hτ1 rhs - cgoInverseOp4 τ hτ1 (Q r) = r at h
    exact h
  have hr_eq : r = cgoInverseOp4 τ hτ1 rhs - cgoInverseOp4 τ hτ1 (Q r) := hfix.symm
  have heq : r + cgoInverseOp4 τ hτ1 (Q r) = cgoInverseOp4 τ hτ1 rhs :=
    eq_sub_iff_add_eq.mp hr_eq
  have hnorm : ‖r‖ ≤ (2 / τ) * ‖rhs‖ := by
    have h1 : ‖r‖ ≤ τ⁻¹ * ‖rhs‖ + (M / τ) * ‖r‖ := by
      calc ‖r‖ = ‖cgoInverseOp4 τ hτ1 rhs - cgoInverseOp4 τ hτ1 (Q r)‖ := congrArg norm hr_eq
        _ ≤ ‖cgoInverseOp4 τ hτ1 rhs‖ + ‖cgoInverseOp4 τ hτ1 (Q r)‖ := norm_sub_le _ _
        _ ≤ τ⁻¹ * ‖rhs‖ + τ⁻¹ * ‖Q r‖ := by
            gcongr
            · exact cgoInverseOp4_norm_le τ hτ1 rhs
            · exact cgoInverseOp4_norm_le τ hτ1 (Q r)
        _ ≤ τ⁻¹ * ‖rhs‖ + τ⁻¹ * (M * ‖r‖) := by
            gcongr
            calc ‖Q r‖ ≤ ‖Q‖ * ‖r‖ := Q.le_opNorm r
              _ ≤ M * ‖r‖ := mul_le_mul_of_nonneg_right hQ (norm_nonneg _)
        _ = τ⁻¹ * ‖rhs‖ + (M / τ) * ‖r‖ := by ring
    have hbase : (1 - M / τ) * ‖r‖ ≤ τ⁻¹ * ‖rhs‖ := by linarith
    have hhalf : (1 / 2 : ℝ) ≤ 1 - M / τ := by linarith
    have h2 : (1 / 2 : ℝ) * ‖r‖ ≤ τ⁻¹ * ‖rhs‖ := by
      calc (1 / 2 : ℝ) * ‖r‖ ≤ (1 - M / τ) * ‖r‖ := by gcongr
        _ ≤ τ⁻¹ * ‖rhs‖ := hbase
    have h3 : ‖r‖ ≤ 2 * (τ⁻¹ * ‖rhs‖) := by linarith
    calc ‖r‖ ≤ 2 * (τ⁻¹ * ‖rhs‖) := h3
      _ = (2 / τ) * ‖rhs‖ := by rw [inv_eq_one_div]; ring
  have hgrad : ∀ i : Fin 3,
      ‖cgoGradOp4 τ hτ1 i (rhs - Q r)‖ ≤ 8 * ‖rhs‖ := by
    intro i
    have hQr : ‖Q r‖ ≤ M * ‖r‖ :=
      (Q.le_opNorm r).trans (mul_le_mul_of_nonneg_right hQ (norm_nonneg _))
    have hMtr : M * ((2 / τ) * ‖rhs‖) ≤ ‖rhs‖ := by
      have hle : M * (2 / τ) ≤ 1 := by
        have h2 : 2 * M / τ ≤ 1 := by
          rw [div_le_iff₀ hτ0]
          nlinarith
        calc M * (2 / τ) = 2 * M / τ := by ring
          _ ≤ 1 := h2
      calc M * ((2 / τ) * ‖rhs‖) = (M * (2 / τ)) * ‖rhs‖ := by ring
        _ ≤ 1 * ‖rhs‖ := mul_le_mul_of_nonneg_right hle (norm_nonneg _)
        _ = ‖rhs‖ := one_mul _
    calc ‖cgoGradOp4 τ hτ1 i (rhs - Q r)‖ ≤ 4 * ‖rhs - Q r‖ := cgoGradOp4_norm_le τ hτ1 i _
      _ ≤ 4 * (‖rhs‖ + ‖Q r‖) := by gcongr; exact norm_sub_le _ _
      _ ≤ 4 * (‖rhs‖ + M * ‖r‖) := by gcongr
      _ ≤ 4 * (‖rhs‖ + M * ((2 / τ) * ‖rhs‖)) := by gcongr
      _ ≤ 8 * ‖rhs‖ := by nlinarith [hMtr, norm_nonneg rhs]
  refine ⟨r, ⟨heq, hnorm, hgrad⟩, fun r' hr' => ?_⟩
  have hfix' : Function.IsFixedPt
      (fun r : H4_Z3 => cgoInverseOp4 τ hτ1 rhs - cgoInverseOp4 τ hτ1 (Q r)) r' := by
    show cgoInverseOp4 τ hτ1 rhs - cgoInverseOp4 τ hτ1 (Q r') = r'
    exact (eq_sub_iff_add_eq.mpr hr'.1).symm
  exact hct.fixedPoint_unique' hfix' hrfix

-- ============================================================================
-- 4-компонентный оператор переноса `∂₀ + i ∂₁`
-- ============================================================================

/-- Умножение на обратный символ Коши — Римана: `(dbarInverseFun f) n = d(n)⁻¹ f n`. -/
def dbarInverseFun (f : H1_Z3) : H1_Z3 :=
  ⟨fun n => (dbarSymbol n)⁻¹ * f n, by
    apply memℓp_two_of_summable
    have hf : Summable fun n => ‖f n‖ ^ 2 := summable_norm_sq_of_memℓp (lp.memℓp f)
    refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_)
      (hf.mul_left ((2 : ℝ) ^ 2))
    have hc : ‖(dbarSymbol n)⁻¹‖ ≤ 2 := dbarSymbol_inv_norm_le_two n
    calc ‖(dbarSymbol n)⁻¹ * f n‖ ^ 2
        = ‖(dbarSymbol n)⁻¹‖ ^ 2 * ‖f n‖ ^ 2 := by rw [norm_mul, mul_pow]
      _ ≤ 2 ^ 2 * ‖f n‖ ^ 2 := by gcongr
  ⟩

/-- Умножение на обратный символ Коши — Римана как линейное отображение. -/
def dbarInverseLin : H1_Z3 →ₗ[ℂ] H1_Z3 where
  toFun := dbarInverseFun
  map_add' f g := by
    apply lp.ext
    funext n
    change (dbarSymbol n)⁻¹ * (f n + g n) =
      (dbarSymbol n)⁻¹ * f n + (dbarSymbol n)⁻¹ * g n
    ring
  map_smul' c f := by
    apply lp.ext
    funext n
    change (dbarSymbol n)⁻¹ * (c * f n) = c * ((dbarSymbol n)⁻¹ * f n)
    ring

/-- Оценка нормы умножения на обратный символ Коши — Римана: не больше `2`. -/
theorem dbarInverseFun_norm_le (f : H1_Z3) :
    ‖dbarInverseFun f‖ ≤ 2 * ‖f‖ := by
  have hp : 0 < ((2 : ℝ≥0∞)).toReal := by norm_num
  have h2 : ((2 : ℝ≥0∞)).toReal = 2 := by norm_num
  refine lp.norm_le_of_forall_sum_le (p := 2) (E := fun _ : Z3 => ℂ) (C := 2 * ‖f‖)
    hp (by positivity) ?_
  intro s
  simp only [h2, Real.rpow_two]
  calc ∑ n ∈ s, ‖(dbarSymbol n)⁻¹ * f n‖ ^ 2
      ≤ ∑ n ∈ s, (2 : ℝ) ^ 2 * ‖f n‖ ^ 2 := by
        refine Finset.sum_le_sum fun n _ => ?_
        have hc : ‖(dbarSymbol n)⁻¹‖ ≤ 2 := dbarSymbol_inv_norm_le_two n
        calc ‖(dbarSymbol n)⁻¹ * f n‖ ^ 2
            = ‖(dbarSymbol n)⁻¹‖ ^ 2 * ‖f n‖ ^ 2 := by rw [norm_mul, mul_pow]
          _ ≤ 2 ^ 2 * ‖f n‖ ^ 2 := by gcongr
    _ = 2 ^ 2 * ∑ n ∈ s, ‖f n‖ ^ 2 := by rw [Finset.mul_sum]
    _ ≤ 2 ^ 2 * ‖f‖ ^ 2 := by
        gcongr
        have h := lp.sum_rpow_le_norm_rpow hp f s
        simpa [h2, Real.rpow_two] using h
    _ = (2 * ‖f‖) ^ 2 := by ring

/-- Непрерывное линейное отображение «умножение на обратный символ Коши — Римана». -/
def dbarInverseOp : H1_Z3 →L[ℂ] H1_Z3 :=
  dbarInverseLin.mkContinuous 2 dbarInverseFun_norm_le

/-- Оценка нормы `dbarInverseOp`: `‖dbarInverseOp f‖ ≤ 2 ‖f‖`. -/
theorem dbarInverseOp_norm_le (f : H1_Z3) : ‖dbarInverseOp f‖ ≤ 2 * ‖f‖ :=
  dbarInverseFun_norm_le f

/-- 4-компонентный обратный оператор Коши — Римана: норма не больше `2`. -/
def dbarInverseOp4 : H4_Z3 →L[ℂ] H4_Z3 :=
  liftDiag4 dbarInverseOp 2 (by norm_num) dbarInverseOp_norm_le

/-- Оценка нормы `dbarInverseOp4`: `‖dbarInverseOp4 f‖ ≤ 2 ‖f‖`. -/
theorem dbarInverseOp4_norm_le (f : H4_Z3) : ‖dbarInverseOp4 f‖ ≤ 2 * ‖f‖ :=
  liftDiag4_norm_le dbarInverseOp 2 (by norm_num) dbarInverseOp_norm_le f

-- ============================================================================
-- Матричное уравнение переноса
-- ============================================================================

/-- Существование и единственность решения матричного уравнения переноса
`m + ∂̄⁻¹ (B_plus m) = ∂̄⁻¹ rhs` при `‖B_plus‖ ≤ M_B` и `M_B ≤ 1/4`, с оценкой
`‖m‖ ≤ 4 ‖rhs‖`. -/
theorem dbar_matrix4_transport_exists_unique
    (B_plus : H4_Z3 →L[ℂ] H4_Z3) (M_B : ℝ) (hB : ‖B_plus‖ ≤ M_B) (hMB : M_B ≤ 1 / 4)
    (rhs : H4_Z3) :
    ∃! m : H4_Z3, m + dbarInverseOp4 (B_plus m) = dbarInverseOp4 rhs ∧
      ‖m‖ ≤ 4 * ‖rhs‖ := by
  have hMB0 : 0 ≤ M_B := le_trans (norm_nonneg B_plus) hB
  have hK_nonneg : (0 : ℝ) ≤ 2 * M_B := by linarith
  have hK_le : 2 * M_B ≤ 1 / 2 := by linarith
  have hK_lt : 2 * M_B < 1 := by linarith
  -- Сжатие `Φ m = ∂̄⁻¹ rhs - ∂̄⁻¹ (B_plus m)` с константой `2 M_B`.
  have hlip : LipschitzWith ⟨2 * M_B, hK_nonneg⟩
      (fun m : H4_Z3 => dbarInverseOp4 rhs - dbarInverseOp4 (B_plus m)) := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    have hBxy : B_plus (x - y) = B_plus x - B_plus y := map_sub B_plus x y
    have hTsub : dbarInverseOp4 (B_plus x - B_plus y) =
        dbarInverseOp4 (B_plus x) - dbarInverseOp4 (B_plus y) := map_sub _ _ _
    have hsub : (dbarInverseOp4 rhs - dbarInverseOp4 (B_plus x)) -
        (dbarInverseOp4 rhs - dbarInverseOp4 (B_plus y))
        = -(dbarInverseOp4 (B_plus (x - y))) := by
      calc (dbarInverseOp4 rhs - dbarInverseOp4 (B_plus x)) -
            (dbarInverseOp4 rhs - dbarInverseOp4 (B_plus y))
          = dbarInverseOp4 (B_plus y) - dbarInverseOp4 (B_plus x) := sub_sub_sub_cancel_left _ _ _
        _ = -(dbarInverseOp4 (B_plus x) - dbarInverseOp4 (B_plus y)) := (neg_sub _ _).symm
        _ = -(dbarInverseOp4 (B_plus x - B_plus y)) := by rw [hTsub]
        _ = -(dbarInverseOp4 (B_plus (x - y))) := by rw [hBxy]
    calc dist (dbarInverseOp4 rhs - dbarInverseOp4 (B_plus x))
          (dbarInverseOp4 rhs - dbarInverseOp4 (B_plus y))
        = ‖(dbarInverseOp4 rhs - dbarInverseOp4 (B_plus x)) -
            (dbarInverseOp4 rhs - dbarInverseOp4 (B_plus y))‖ := dist_eq_norm _ _
      _ = ‖dbarInverseOp4 (B_plus (x - y))‖ := by rw [hsub, norm_neg]
      _ ≤ 2 * ‖B_plus (x - y)‖ := dbarInverseOp4_norm_le _
      _ ≤ 2 * (M_B * ‖x - y‖) := by
          gcongr
          calc ‖B_plus (x - y)‖ ≤ ‖B_plus‖ * ‖x - y‖ := B_plus.le_opNorm _
            _ ≤ M_B * ‖x - y‖ := mul_le_mul_of_nonneg_right hB (norm_nonneg _)
      _ = ((⟨2 * M_B, hK_nonneg⟩ : NNReal) : ℝ) * dist x y := by
          rw [dist_eq_norm]
          change 2 * (M_B * ‖x - y‖) = (2 * M_B) * ‖x - y‖
          ring
  have hK_lt' : (⟨2 * M_B, hK_nonneg⟩ : NNReal) < 1 := by
    refine NNReal.coe_lt_coe.mp ?_
    change (2 * M_B : ℝ) < (1 : ℝ)
    exact hK_lt
  have hct : ContractingWith ⟨2 * M_B, hK_nonneg⟩
      (fun m : H4_Z3 => dbarInverseOp4 rhs - dbarInverseOp4 (B_plus m)) :=
    ⟨hK_lt', hlip⟩
  obtain ⟨m, hmfix, -⟩ := hct.exists_fixedPoint (0 : H4_Z3) (edist_ne_top _ _)
  have hfix : dbarInverseOp4 rhs - dbarInverseOp4 (B_plus m) = m := by
    have h := hmfix.eq
    change dbarInverseOp4 rhs - dbarInverseOp4 (B_plus m) = m at h
    exact h
  have hm_eq : m = dbarInverseOp4 rhs - dbarInverseOp4 (B_plus m) := hfix.symm
  have heq : m + dbarInverseOp4 (B_plus m) = dbarInverseOp4 rhs :=
    eq_sub_iff_add_eq.mp hm_eq
  have hnorm : ‖m‖ ≤ 4 * ‖rhs‖ := by
    have h1 : ‖m‖ ≤ 2 * ‖rhs‖ + (2 * M_B) * ‖m‖ := by
      calc ‖m‖ = ‖dbarInverseOp4 rhs - dbarInverseOp4 (B_plus m)‖ := congrArg norm hm_eq
        _ ≤ ‖dbarInverseOp4 rhs‖ + ‖dbarInverseOp4 (B_plus m)‖ := norm_sub_le _ _
        _ ≤ 2 * ‖rhs‖ + 2 * ‖B_plus m‖ := by
            gcongr
            · exact dbarInverseOp4_norm_le rhs
            · exact dbarInverseOp4_norm_le (B_plus m)
        _ ≤ 2 * ‖rhs‖ + 2 * (M_B * ‖m‖) := by
            gcongr
            calc ‖B_plus m‖ ≤ ‖B_plus‖ * ‖m‖ := B_plus.le_opNorm m
              _ ≤ M_B * ‖m‖ := mul_le_mul_of_nonneg_right hB (norm_nonneg _)
        _ = 2 * ‖rhs‖ + (2 * M_B) * ‖m‖ := by ring
    have hbase : (1 - 2 * M_B) * ‖m‖ ≤ 2 * ‖rhs‖ := by linarith
    have hhalf : (1 / 2 : ℝ) ≤ 1 - 2 * M_B := by linarith
    have h2 : (1 / 2 : ℝ) * ‖m‖ ≤ 2 * ‖rhs‖ := by
      calc (1 / 2 : ℝ) * ‖m‖ ≤ (1 - 2 * M_B) * ‖m‖ := by gcongr
        _ ≤ 2 * ‖rhs‖ := hbase
    linarith
  refine ⟨m, ⟨heq, hnorm⟩, fun m' hm' => ?_⟩
  have hfix' : Function.IsFixedPt
      (fun m : H4_Z3 => dbarInverseOp4 rhs - dbarInverseOp4 (B_plus m)) m' := by
    show dbarInverseOp4 rhs - dbarInverseOp4 (B_plus m') = m'
    exact (eq_sub_iff_add_eq.mpr hm'.1).symm
  exact hct.fixedPoint_unique' hfix' hmfix

end

end Tev.L01.Continuum.Calderon
