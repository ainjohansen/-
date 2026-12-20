import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.TorusCGOInvertibility
import tev.L01_Continuum.Calderon.TorusFourierBridge
import tev.L01_Continuum.Calderon.TorusDbarTransport
import tev.L01_Continuum.Calderon.TorusWeightedL1CGO

/-!
# Фаза C.4h: CGO с дрейфом первого порядка в весовом `ℓ¹`

Поверх банахова модуля `WA1` из `TorusWeightedL1CGO.lean` строятся два
ограниченных оператора и решается уравнение CGO с дрейфом первого порядка:

* `cgoDivGradOpWA` — оператор `T_ζ ∘ ∂ᵢ` на `WA1` с оценкой нормы `≤ 4`
  (из `kVec_norm_le_four_cgoSymbol`), точный поточечный обратный к
  `Δ + 2 ζ·∇` на производных `∂ᵢ u`
  (`cgoDivGradOpWA_pde`);
* `dbarInverseWA` — умножение на обратный символ `(∂₀ + i ∂₁)⁻¹` с оценкой
  нормы `≤ 2`, и его покомпонентное продолжение на матрицы;
* `dbar_weighted_matrix4_transport` — `C²`-матрица переноса
  `M = I₄ + m` с `(∂₀ + i ∂₁) M + B₊ M = 0`;
* `cgo_weighted_matrix4_drift_c2_solution` — существование и единственность
  `C²`-остатка `R` для `(Δ + 2 ζ·∇ + A₁·∇ + M₀) R = F` с оценкой
  `‖R k x‖ ≤ (4/τ) ‖f‖_W`.

Никаких `sorry` и пользовательских аксиом: всё выводится из Mathlib и ядра.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.style.haveILetI false
-- Лимит heartbeat нужен всему файлу (тяжёлые CGO-доказательства), поэтому он задан
-- на уровне файла, а не на отдельном объявлении.
set_option linter.style.setOption false
set_option maxHeartbeats 16000000

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set
open Tev.L01.ElasticityBoundary
open scoped BigOperators ENNReal

-- ============================================================================
-- Шаг 1: оператор `T_ζ ∘ ∂ᵢ` на `WA1`
-- ============================================================================

/-- Множитель `(I kᵢ(n)) / p_ζ(n)`: символ оператора `T_ζ ∘ ∂ᵢ`. -/
def cgoDivGradMul (τ : ℝ) (i : Fin 3) (n : Z3) : ℂ :=
  (Complex.I * (kVec n i : ℂ)) / cgoSymbol τ n

/-- Оценка множителя: `‖(I kᵢ)/p_ζ‖ ≤ 4` при `τ ≥ 1`. -/
theorem norm_cgoDivGradMul_le (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) (n : Z3) :
    ‖cgoDivGradMul τ i n‖ ≤ 4 := by
  have hτ0 : (0 : ℝ) < τ := by linarith
  have hp : 0 < ‖cgoSymbol τ n‖ := lt_of_lt_of_le hτ0 (cgoSymbol_norm_ge_tau τ hτ n)
  have hki : |kVec n i| ≤ Real.sqrt (∑ j, kVec n j ^ 2) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt
      (Finset.single_le_sum (fun j _ => sq_nonneg (kVec n j)) (Finset.mem_univ i))
  have h4 : Real.sqrt (∑ j, kVec n j ^ 2) ≤ 4 * ‖cgoSymbol τ n‖ :=
    kVec_norm_le_four_cgoSymbol τ hτ n
  rw [cgoDivGradMul, norm_div, norm_mul, Complex.norm_I, one_mul, Complex.norm_real,
    Real.norm_eq_abs, div_le_iff₀ hp]
  nlinarith

/-- Умножение коэффициентов на `(I kᵢ)/p_ζ` сохраняет `ℓ¹`. -/
theorem memℓp_cgoDivGrad (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) (u : WA1) :
    Memℓp (fun n => cgoDivGradMul τ i n * u n) 1 := by
  refine memℓp_gen (p := 1) ?_
  have hu : Summable fun n => ‖u n‖ := by
    simpa using (lp.memℓp u).summable (p := (1 : ℝ≥0∞)) (by norm_num)
  refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_) (hu.mul_left 4)
  simp only [ENNReal.toReal_one, Real.rpow_one]
  calc ‖cgoDivGradMul τ i n * u n‖ = ‖cgoDivGradMul τ i n‖ * ‖u n‖ := norm_mul _ _
    _ ≤ 4 * ‖u n‖ := by
        gcongr
        exact norm_cgoDivGradMul_le τ hτ i n

/-- Диагональный оператор умножения на `(I kᵢ)/p_ζ` как линейное отображение. -/
def cgoDivGradLin (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) : WA1 →ₗ[ℂ] WA1 where
  toFun u := ⟨fun n => cgoDivGradMul τ i n * u n, memℓp_cgoDivGrad τ hτ i u⟩
  map_add' u v := by
    apply lp.ext
    funext n
    simp only [Pi.add_apply, lp.coeFn_add, mul_add]
  map_smul' c u := by
    apply lp.ext
    funext n
    simp only [Pi.smul_apply, lp.coeFn_smul, smul_eq_mul, RingHom.id_apply, mul_comm c,
      mul_assoc]

/-- Оценка нормы диагонального оператора: `‖(I kᵢ)/p_ζ · u‖ ≤ 4 ‖u‖`. -/
theorem norm_cgoDivGradLin_le (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) (u : WA1) :
    ‖cgoDivGradLin τ hτ i u‖ ≤ 4 * ‖u‖ := by
  have hu : Summable fun n => ‖u n‖ := by
    simpa using (lp.memℓp u).summable (p := (1 : ℝ≥0∞)) (by norm_num)
  rw [norm_WA1_eq_tsum, norm_WA1_eq_tsum]
  have hleft : Summable fun n => ‖cgoDivGradLin τ hτ i u n‖ := by
    refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => ?_) (hu.mul_left 4)
    show ‖cgoDivGradMul τ i n * u n‖ ≤ 4 * ‖u n‖
    calc ‖cgoDivGradMul τ i n * u n‖ = ‖cgoDivGradMul τ i n‖ * ‖u n‖ := norm_mul _ _
      _ ≤ 4 * ‖u n‖ := by
          gcongr
          exact norm_cgoDivGradMul_le τ hτ i n
  calc ∑' n, ‖cgoDivGradLin τ hτ i u n‖
      = ∑' n, ‖cgoDivGradMul τ i n * u n‖ := rfl
    _ ≤ ∑' n, 4 * ‖u n‖ := by
        refine hleft.tsum_le_tsum (fun n => ?_) (hu.mul_left 4)
        show ‖cgoDivGradMul τ i n * u n‖ ≤ 4 * ‖u n‖
        calc ‖cgoDivGradMul τ i n * u n‖ = ‖cgoDivGradMul τ i n‖ * ‖u n‖ := norm_mul _ _
          _ ≤ 4 * ‖u n‖ := by
              gcongr
              exact norm_cgoDivGradMul_le τ hτ i n
    _ = 4 * ∑' n, ‖u n‖ := tsum_mul_left

/-- Оператор `T_ζ ∘ ∂ᵢ` на `WA1` с оценкой нормы `≤ 4`. -/
def cgoDivGradOpWA (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) : WA1 →L[ℂ] WA1 :=
  (cgoDivGradLin τ hτ i).mkContinuous 4 (norm_cgoDivGradLin_le τ hτ i)

/-- Действие `cgoDivGradOpWA` на коэффициенты: умножение на `(I kᵢ)/p_ζ`. -/
theorem coeff_cgoDivGradOpWA (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) (u : WA1) (n : Z3) :
    coeff (cgoDivGradOpWA τ hτ i u) n = cgoDivGradMul τ i n * coeff u n := by
  show (wAnti n)⁻¹ * (cgoDivGradMul τ i n * u n)
    = cgoDivGradMul τ i n * ((wAnti n)⁻¹ * u n)
  ring

/-- Оценка нормы `T_ζ ∘ ∂ᵢ`: `‖cgoDivGradOpWA τ hτ i u‖ ≤ 4 ‖u‖`. -/
theorem norm_cgoDivGradOpWA_le (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) (u : WA1) :
    ‖cgoDivGradOpWA τ hτ i u‖ ≤ 4 * ‖u‖ :=
  norm_cgoDivGradLin_le τ hτ i u

/-- **Точный поточечный обратный**: `(Δ + 2 ζ·∇) (T_ζ ∂ᵢ u) = ∂ᵢ u` на всём `ℝ³`. -/
theorem cgoDivGradOpWA_pde (τ : ℝ) (hτ : 1 ≤ τ) (i : Fin 3) (u : WA1) (x : X) :
    laplaceC (evalCGOSeries (coeff (cgoDivGradOpWA τ hτ i u))) x
      + 2 * ∑ m, zetaCGO τ m
          * partialC m (evalCGOSeries (coeff (cgoDivGradOpWA τ hτ i u))) x
      = partialC i (evalCGOSeries (coeff u)) x := by
  have huW : WeightedSummable (coeff u) := weightedSummable_of_wAnti (summable_weight_coeff u)
  have hcW : WeightedSummable (coeff (cgoDivGradOpWA τ hτ i u)) :=
    weightedSummable_of_wAnti (summable_weight_coeff _)
  rw [laplaceC_add_grad_evalCGOSeries τ hcW x]
  have hcoef : (fun n => cgoSymbol τ n * coeff (cgoDivGradOpWA τ hτ i u) n)
      = fun n => Complex.I * (kVec n i : ℂ) * coeff u n := by
    funext n
    rw [coeff_cgoDivGradOpWA, cgoDivGradMul, div_eq_mul_inv]
    have hp : cgoSymbol τ n ≠ 0 := cgoSymbol_ne_zero τ hτ n
    calc cgoSymbol τ n * (Complex.I * (kVec n i : ℂ) * (cgoSymbol τ n)⁻¹ * coeff u n)
        = (cgoSymbol τ n * (cgoSymbol τ n)⁻¹) * (Complex.I * (kVec n i : ℂ)
            * coeff u n) := by ring
      _ = Complex.I * (kVec n i : ℂ) * coeff u n := by
          rw [mul_inv_cancel₀ hp, one_mul]
  rw [hcoef, partialC_evalCGOSeries huW i x]
  exact tsum_congr fun n => by ring

-- ============================================================================
-- Шаг 2: обращение `∂₀ + i ∂₁` на `WA1`
-- ============================================================================

theorem coeff_neg (u : WA1) : coeff (-u) = -coeff u :=
  map_neg coeffLin u

theorem coeff_sub (u v : WA1) : coeff (u - v) = coeff u - coeff v :=
  map_sub coeffLin u v

/-- Множитель `(d(n))⁻¹`: обратный символ оператора Коши — Римана `∂₀ + i ∂₁`. -/
def dbarInvMul (n : Z3) : ℂ := (dbarSymbol n)⁻¹

/-- Оценка обратного символа: `‖(d(n))⁻¹‖ ≤ 2`. -/
theorem norm_dbarInvMul_le (n : Z3) : ‖dbarInvMul n‖ ≤ 2 :=
  dbarSymbol_inv_norm_le_two n

/-- Умножение коэффициентов на `(d(n))⁻¹` сохраняет `ℓ¹`. -/
theorem memℓp_dbarInverse (u : WA1) : Memℓp (fun n => dbarInvMul n * u n) 1 := by
  refine memℓp_gen (p := 1) ?_
  have hu : Summable fun n => ‖u n‖ := by
    simpa using (lp.memℓp u).summable (p := (1 : ℝ≥0∞)) (by norm_num)
  refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_) (hu.mul_left 2)
  simp only [ENNReal.toReal_one, Real.rpow_one]
  calc ‖dbarInvMul n * u n‖ = ‖dbarInvMul n‖ * ‖u n‖ := norm_mul _ _
    _ ≤ 2 * ‖u n‖ := by
        gcongr
        exact norm_dbarInvMul_le n

/-- Диагональный оператор умножения на `(d(n))⁻¹`. -/
def dbarInverseLinWA : WA1 →ₗ[ℂ] WA1 where
  toFun u := ⟨fun n => dbarInvMul n * u n, memℓp_dbarInverse u⟩
  map_add' u v := by
    apply lp.ext
    funext n
    simp only [Pi.add_apply, lp.coeFn_add, mul_add]
  map_smul' c u := by
    apply lp.ext
    funext n
    simp only [Pi.smul_apply, lp.coeFn_smul, smul_eq_mul, RingHom.id_apply]
    ring

/-- Оценка нормы: `‖d⁻¹ · u‖ ≤ 2 ‖u‖`. -/
theorem norm_dbarInverseLin_le (u : WA1) : ‖dbarInverseLinWA u‖ ≤ 2 * ‖u‖ := by
  have hu : Summable fun n => ‖u n‖ := by
    simpa using (lp.memℓp u).summable (p := (1 : ℝ≥0∞)) (by norm_num)
  rw [norm_WA1_eq_tsum, norm_WA1_eq_tsum]
  have hleft : Summable fun n => ‖dbarInverseLinWA u n‖ := by
    refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => ?_) (hu.mul_left 2)
    show ‖dbarInvMul n * u n‖ ≤ 2 * ‖u n‖
    calc ‖dbarInvMul n * u n‖ = ‖dbarInvMul n‖ * ‖u n‖ := norm_mul _ _
      _ ≤ 2 * ‖u n‖ := by
          gcongr
          exact norm_dbarInvMul_le n
  calc ∑' n, ‖dbarInverseLinWA u n‖ = ∑' n, ‖dbarInvMul n * u n‖ := rfl
    _ ≤ ∑' n, 2 * ‖u n‖ := by
        refine hleft.tsum_le_tsum (fun n => ?_) (hu.mul_left 2)
        show ‖dbarInvMul n * u n‖ ≤ 2 * ‖u n‖
        calc ‖dbarInvMul n * u n‖ = ‖dbarInvMul n‖ * ‖u n‖ := norm_mul _ _
          _ ≤ 2 * ‖u n‖ := by
              gcongr
              exact norm_dbarInvMul_le n
    _ = 2 * ∑' n, ‖u n‖ := tsum_mul_left

/-- Обращение `∂₀ + i ∂₁` на `WA1` с оценкой нормы `≤ 2`. -/
def dbarInverseWA : WA1 →L[ℂ] WA1 :=
  dbarInverseLinWA.mkContinuous 2 norm_dbarInverseLin_le

/-- Действие `dbarInverseWA` на коэффициенты: умножение на `(d(n))⁻¹`. -/
theorem coeff_dbarInverseWA (u : WA1) (n : Z3) :
    coeff (dbarInverseWA u) n = (dbarSymbol n)⁻¹ * coeff u n := by
  show (wAnti n)⁻¹ * (dbarInvMul n * u n) = (dbarSymbol n)⁻¹ * ((wAnti n)⁻¹ * u n)
  rw [dbarInvMul]
  ring

/-- Оценка нормы `dbarInverseWA`: `‖dbarInverseWA u‖ ≤ 2 ‖u‖`. -/
theorem norm_dbarInverseWA_le (u : WA1) : ‖dbarInverseWA u‖ ≤ 2 * ‖u‖ :=
  norm_dbarInverseLin_le u

/-- Обращение `∂₀ + i ∂₁` покомпонентно на `WA4`. -/
def dbarInverseWA4 (v : WA4) : WA4 := fun k => dbarInverseWA (v k)

theorem norm_dbarInverseWA4_le (v : WA4) : ‖dbarInverseWA4 v‖ ≤ 2 * ‖v‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).mpr fun k => ?_
  calc ‖dbarInverseWA4 v k‖ = ‖dbarInverseWA (v k)‖ := rfl
    _ ≤ 2 * ‖v k‖ := norm_dbarInverseWA_le _
    _ ≤ 2 * ‖v‖ := by
        gcongr
        exact norm_le_pi_norm v k

/-- Обращение `∂₀ + i ∂₁` покомпонентно на матрицах `Fin 4 → Fin 4 → WA1`. -/
def dbarInverseMat (m : Fin 4 → Fin 4 → WA1) : Fin 4 → Fin 4 → WA1 :=
  fun k j => dbarInverseWA (m k j)

theorem norm_dbarInverseMat_le (m : Fin 4 → Fin 4 → WA1) : ‖dbarInverseMat m‖ ≤ 2 * ‖m‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).mpr fun k => ?_
  refine (pi_norm_le_iff_of_nonneg (by positivity)).mpr fun j => ?_
  calc ‖dbarInverseMat m k j‖ = ‖dbarInverseWA (m k j)‖ := rfl
    _ ≤ 2 * ‖m k j‖ := norm_dbarInverseWA_le _
    _ ≤ 2 * ‖m‖ := by
        gcongr
        exact le_trans (norm_le_pi_norm (m k) j) (norm_le_pi_norm m k)

theorem dbarInverseMat_sub (m m' : Fin 4 → Fin 4 → WA1) :
    dbarInverseMat m - dbarInverseMat m' = dbarInverseMat (m - m') := by
  funext k j
  exact (map_sub dbarInverseWA (m k j) (m' k j)).symm

theorem dbarInverseMat_zero : dbarInverseMat (0 : Fin 4 → Fin 4 → WA1) = 0 := by
  funext k j
  exact map_zero dbarInverseWA

-- ============================================================================
-- Шаг 3: `C²`-матрица переноса `M = I₄ + m`
-- ============================================================================

/-- Из периодической весовой суммируемости следует антипериодическая. -/
theorem summable_wAnti_of_wPer {c : Z3 → ℂ} (hc : Summable fun p => wPer p * ‖c p‖) :
    Summable fun n => wAnti n * ‖c n‖ := by
  have h0 : ∀ n, wAnti n ≤ wPer n * wAnti 0 := by
    intro n
    have h := wAnti_add_le_wPer_mul_wAnti n 0
    simpa using h
  refine Summable.of_nonneg_of_le
    (fun n => mul_nonneg (wAnti_nonneg n) (norm_nonneg _)) (fun n => ?_)
    (hc.mul_left (wAnti 0))
  calc wAnti n * ‖c n‖ ≤ (wPer n * wAnti 0) * ‖c n‖ :=
        mul_le_mul_of_nonneg_right (h0 n) (norm_nonneg _)
    _ = wAnti 0 * (wPer n * ‖c n‖) := by ring

/-- Свёртка с нулём равна нулю. -/
theorem convWA_zero (m : Z3 → ℂ) (hm : Summable fun p => wPer p * ‖m p‖) :
    convWA m hm (0 : WA1) = 0 := by
  apply lp.ext
  funext n
  show wAnti n * convPerAnti m (coeff (0 : WA1)) n = 0
  have h0 : coeff (0 : WA1) = 0 := map_zero coeffLin
  rw [h0]
  simp [convPerAnti]

/-- Матричное умножение на периодическую матрицу в `WA1`-компонентах. -/
def matMulWA (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖)
    (m : Fin 4 → Fin 4 → WA1) : Fin 4 → Fin 4 → WA1 :=
  fun k j => ∑ l, convWA (B k l) (hB k l) (m l j)

/-- Оценка матричного умножения: `‖B * m‖ ≤ C_B ‖m‖`. -/
theorem norm_matMulWA_le (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) (m : Fin 4 → Fin 4 → WA1) :
    ‖matMulWA B hB m‖ ≤ (∑ k, ∑ j, ∑' p, wPer p * ‖B k j p‖) * ‖m‖ := by
  have hC : 0 ≤ ∑ k, ∑ j, ∑' p, wPer p * ‖B k j p‖ :=
    Finset.sum_nonneg fun k _ => Finset.sum_nonneg fun j _ =>
      tsum_nonneg fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _)
  refine (pi_norm_le_iff_of_nonneg (mul_nonneg hC (norm_nonneg m))).mpr fun k => ?_
  refine (pi_norm_le_iff_of_nonneg (mul_nonneg hC (norm_nonneg m))).mpr fun j => ?_
  calc ‖matMulWA B hB m k j‖ = ‖∑ l, convWA (B k l) (hB k l) (m l j)‖ := rfl
    _ ≤ ∑ l, ‖convWA (B k l) (hB k l) (m l j)‖ := norm_sum_le _ _
    _ ≤ ∑ l, (∑' p, wPer p * ‖B k l p‖) * ‖m l j‖ :=
        Finset.sum_le_sum fun l _ => norm_convWA_le (B k l) (hB k l) (m l j)
    _ ≤ ∑ l, (∑' p, wPer p * ‖B k l p‖) * ‖m‖ := by
        refine Finset.sum_le_sum fun l _ => ?_
        gcongr
        · exact tsum_nonneg fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _)
        · exact le_trans (norm_le_pi_norm (m l) j) (norm_le_pi_norm m l)
    _ = (∑ l, ∑' p, wPer p * ‖B k l p‖) * ‖m‖ := by rw [Finset.sum_mul]
    _ ≤ (∑ k, ∑ j, ∑' p, wPer p * ‖B k j p‖) * ‖m‖ := by
        apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
        exact Finset.single_le_sum
          (f := fun k => ∑ j, ∑' p, wPer p * ‖B k j p‖)
          (fun k _ => Finset.sum_nonneg fun j _ =>
            tsum_nonneg fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _))
          (Finset.mem_univ k)

theorem matMulWA_sub (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) (m m' : Fin 4 → Fin 4 → WA1) :
    matMulWA B hB m - matMulWA B hB m' = matMulWA B hB (m - m') := by
  funext k j
  rw [Pi.sub_apply, Pi.sub_apply]
  have h1 : matMulWA B hB m k j - matMulWA B hB m' k j
      = ∑ l, (convWA (B k l) (hB k l) (m l j) - convWA (B k l) (hB k l) (m' l j)) := by
    rw [matMulWA, matMulWA, ← Finset.sum_sub_distrib]
  rw [h1]
  show (∑ l, (convWA (B k l) (hB k l) (m l j) - convWA (B k l) (hB k l) (m' l j)))
    = ∑ l, convWA (B k l) (hB k l) ((m - m') l j)
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [convWA_sub]
  rfl

theorem matMulWA_zero (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) :
    matMulWA B hB (0 : Fin 4 → Fin 4 → WA1) = 0 := by
  funext k j
  simp only [matMulWA]
  apply Finset.sum_eq_zero
  intro l _
  have h0 : (0 : Fin 4 → Fin 4 → WA1) l j = 0 := rfl
  rw [h0, convWA_zero]

/-- Банахова неподвижная точка для `x + K x = b` при `K` липшицевом с константой `1/2`. -/
theorem exists_unique_add_eq_of_lipschitz_half {E : Type*} [NormedAddCommGroup E]
    [CompleteSpace E] (K : E → E) (hK : LipschitzWith ⟨1 / 2, by norm_num⟩ K) (b : E) :
    ∃! x : E, x + K x = b := by
  have hLip : LipschitzWith ⟨1 / 2, by norm_num⟩ (fun x : E => b - K x) := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    have h : dist (b - K x) (b - K y) = dist (K x) (K y) := by
      rw [dist_eq_norm, dist_eq_norm]
      have h' : (b - K x) - (b - K y) = -(K x - K y) := by abel
      rw [h', norm_neg]
    rw [h]
    exact hK.dist_le_mul x y
  have hk : (⟨1 / 2, by norm_num⟩ : NNReal) < 1 := by
    have h : ((⟨1 / 2, by norm_num⟩ : NNReal) : ℝ) < ((1 : NNReal) : ℝ) := by norm_num
    exact NNReal.coe_lt_coe.mp h
  have hct : ContractingWith ⟨1 / 2, by norm_num⟩ (fun x : E => b - K x) := ⟨hk, hLip⟩
  obtain ⟨x, hxfix, -⟩ := hct.exists_fixedPoint (0 : E) (edist_ne_top _ _)
  have hx : b - K x = x := hxfix.eq
  have hxe : x + K x = b := eq_sub_iff_add_eq.mp hx.symm
  refine ⟨x, hxe, fun x' hx' => ?_⟩
  have hfix' : Function.IsFixedPt (fun x : E => b - K x) x' := by
    show b - K x' = x'
    exact (eq_sub_iff_add_eq.mpr hx').symm
  exact hct.fixedPoint_unique' hfix' hxfix

/-- Оценка решения: `‖x‖ ≤ 2 ‖b‖` при `K 0 = 0` и липшицевости `K` с константой `1/2`. -/
theorem norm_le_two_norm_of_add_eq {E : Type*} [NormedAddCommGroup E]
    (K : E → E) (hK : LipschitzWith ⟨1 / 2, by norm_num⟩ K) (hK0 : K 0 = 0)
    {x b : E} (hx : x + K x = b) : ‖x‖ ≤ 2 * ‖b‖ := by
  have hKx : ‖K x‖ ≤ (1 / 2) * ‖x‖ := by
    have h := hK.dist_le_mul x 0
    rw [hK0, dist_eq_norm, dist_eq_norm, sub_zero, sub_zero] at h
    norm_num at h
    exact h
  have hxb : x = b - K x := eq_sub_iff_add_eq.mpr hx
  have h1 : ‖x‖ ≤ ‖b‖ + 1 / 2 * ‖x‖ := by
    have h2 : ‖x‖ = ‖b - K x‖ := congrArg norm hxb
    calc ‖x‖ = ‖b - K x‖ := h2
      _ ≤ ‖b‖ + ‖K x‖ := norm_sub_le _ _
      _ ≤ ‖b‖ + 1 / 2 * ‖x‖ := by linarith
  linarith

/-- Линейность ряда: `∑ (-cₙ) wₙ = -∑ cₙ wₙ`. -/
theorem evalCGOSeries_neg {a : Z3 → ℂ} (ha : Summable fun n => ‖a n‖) (x : X) :
    evalCGOSeries (-a) x = -evalCGOSeries a x := by
  have h := (summable_term ha x).hasSum.neg
  rw [evalCGOSeries, evalCGOSeries, ← h.tsum_eq]
  exact tsum_congr fun n => by simp only [Pi.neg_apply]; ring

/-- Линейность ряда: `∑ (cₙ + dₙ) wₙ = ∑ cₙ wₙ + ∑ dₙ wₙ`. -/
theorem evalCGOSeries_add {a b : Z3 → ℂ} (ha : Summable fun n => ‖a n‖)
    (hb : Summable fun n => ‖b n‖) (x : X) :
    evalCGOSeries (a + b) x = evalCGOSeries a x + evalCGOSeries b x := by
  rw [evalCGOSeries, evalCGOSeries, evalCGOSeries,
    ← Summable.tsum_add (summable_term ha x) (summable_term hb x)]
  exact tsum_congr fun n => by simp only [Pi.add_apply]; ring

/-- Прибавление константы не меняет частную производную. -/
theorem partialC_const_add_shift (i : Fin 3) (c : ℂ) {f : X → ℂ}
    (hf : DifferentiableAt ℝ f x) :
    partialC i (fun y => c + f y) x = partialC i f x := by
  have hfun : (fun y : X => c + f y) = ((fun _ : X => c) + f) := rfl
  simp only [partialC]
  rw [hfun, fderiv_add (differentiableAt_const _) hf]
  simp

/-- Правило произведения для частной производной. -/
theorem partialC_mul_shift (i : Fin 3) {a b : X → ℂ} (ha : DifferentiableAt ℝ a x)
    (hb : DifferentiableAt ℝ b x) :
    partialC i (fun y => a y * b y) x = a x * partialC i b x + b x * partialC i a x := by
  simp only [partialC]
  rw [fderiv_fun_mul ha hb]
  simp [smul_eq_mul]

/-- Матрица `M = I₄ + m` как функция: `M k j x = δ_{k j} + ∑ m k j n exp (i kₙ·x)`. -/
def transportMatrix (m : Fin 4 → Fin 4 → WA1) (k j : Fin 4) (x : X) : ℂ :=
  (if k = j then 1 else 0) + evalCGOSeries (coeff (m k j)) x

/-- Периодические коэффициенты как элемент `WA1`. -/
def perToWA1 (B : Z3 → ℂ) (hB : Summable fun p => wPer p * ‖B p‖) : WA1 :=
  toWA1 B (summable_wAnti_of_wPer hB)

theorem coeff_perToWA1 (B : Z3 → ℂ) (hB : Summable fun p => wPer p * ‖B p‖) :
    coeff (perToWA1 B hB) = B :=
  coeff_toWA1 B _

theorem norm_perToWA1 (B : Z3 → ℂ) (hB : Summable fun p => wPer p * ‖B p‖) :
    ‖perToWA1 B hB‖ = ∑' p, wAnti p * ‖B p‖ := by
  rw [perToWA1, ← normWeight_coeff, coeff_toWA1]
  rfl

/-- Матрица периодических коэффициентов как элемент матричного пространства. -/
def perMat (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) : Fin 4 → Fin 4 → WA1 :=
  fun k j => perToWA1 (B k j) (hB k j)

theorem norm_perMat_le (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) :
    ‖perMat B hB‖ ≤ ∑ k, ∑ j, ∑' p, wAnti p * ‖B k j p‖ := by
  have h0 : 0 ≤ ∑ k, ∑ j, ∑' p, wAnti p * ‖B k j p‖ :=
    Finset.sum_nonneg fun k _ => Finset.sum_nonneg fun j _ =>
      tsum_nonneg fun p => mul_nonneg (wAnti_nonneg p) (norm_nonneg _)
  refine (pi_norm_le_iff_of_nonneg h0).mpr fun k => ?_
  refine (pi_norm_le_iff_of_nonneg h0).mpr fun j => ?_
  rw [show perMat B hB k j = perToWA1 (B k j) (hB k j) from rfl, norm_perToWA1]
  exact (Finset.single_le_sum (f := fun j => ∑' p, wAnti p * ‖B k j p‖)
    (fun j _ => tsum_nonneg fun p => mul_nonneg (wAnti_nonneg p) (norm_nonneg _))
    (Finset.mem_univ j)).trans
    (Finset.single_le_sum (f := fun k => ∑ j, ∑' p, wAnti p * ‖B k j p‖)
      (fun k _ => Finset.sum_nonneg fun j _ =>
        tsum_nonneg fun p => mul_nonneg (wAnti_nonneg p) (norm_nonneg _))
      (Finset.mem_univ k))

/-- Сжимающее отображение переноса липшицево с константой `1/2`. -/
theorem lipschitz_dbarInverse_matMul (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖)
    (hCper : (∑ k, ∑ j, ∑' p, wPer p * ‖B k j p‖) ≤ 1 / 4) :
    LipschitzWith ⟨1 / 2, by norm_num⟩
      (fun m : Fin 4 → Fin 4 → WA1 => dbarInverseMat (matMulWA B hB m)) := by
  apply LipschitzWith.of_dist_le_mul
  intro x y
  have hsub : dbarInverseMat (matMulWA B hB x) - dbarInverseMat (matMulWA B hB y)
      = dbarInverseMat (matMulWA B hB (x - y)) := by
    rw [dbarInverseMat_sub, matMulWA_sub]
  have h1 : ‖dbarInverseMat (matMulWA B hB (x - y))‖ ≤ (1 / 2) * ‖x - y‖ := by
    calc ‖dbarInverseMat (matMulWA B hB (x - y))‖
        ≤ 2 * ‖matMulWA B hB (x - y)‖ := norm_dbarInverseMat_le _
      _ ≤ 2 * ((∑ k, ∑ j, ∑' p, wPer p * ‖B k j p‖) * ‖x - y‖) := by
          gcongr
          exact norm_matMulWA_le B hB (x - y)
      _ ≤ 2 * ((1 / 4) * ‖x - y‖) := by
          apply mul_le_mul_of_nonneg_left _ (by norm_num : (0 : ℝ) ≤ 2)
          exact mul_le_mul_of_nonneg_right hCper (norm_nonneg _)
      _ = (1 / 2) * ‖x - y‖ := by ring
  calc dist (dbarInverseMat (matMulWA B hB x)) (dbarInverseMat (matMulWA B hB y))
      = ‖dbarInverseMat (matMulWA B hB x) - dbarInverseMat (matMulWA B hB y)‖ := dist_eq_norm _ _
    _ = ‖dbarInverseMat (matMulWA B hB (x - y))‖ := by rw [hsub]
    _ ≤ (1 / 2) * ‖x - y‖ := h1
    _ = (⟨1 / 2, by norm_num⟩ : NNReal) * dist x y := by
        rw [dist_eq_norm]

/-- Отображение переноса обращается в нуль в нуле. -/
theorem dbarInverse_matMul_zero (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) :
    (fun m : Fin 4 → Fin 4 → WA1 => dbarInverseMat (matMulWA B hB m)) 0 = 0 := by
  show dbarInverseMat (matMulWA B hB 0) = 0
  rw [matMulWA_zero, dbarInverseMat_zero]

/-- **Неподвижная точка матричного переноса.** -/
theorem dbar_weighted_matrix4_fixed
    (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖)
    (hCper : (∑ k, ∑ j, ∑' p, wPer p * ‖B k j p‖) ≤ 1 / 4) :
    ∃! m : Fin 4 → Fin 4 → WA1,
      m + dbarInverseMat (matMulWA B hB m) = -dbarInverseMat (perMat B hB) :=
  exists_unique_add_eq_of_lipschitz_half _
    (lipschitz_dbarInverse_matMul B hB hCper) _

/-- **Оценка матричного переноса:** `‖m‖ ≤ 1`. -/
theorem dbar_weighted_matrix4_norm
    (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖)
    (hCper : (∑ k, ∑ j, ∑' p, wPer p * ‖B k j p‖) ≤ 1 / 4)
    (hCanti : (∑ k, ∑ j, ∑' p, wAnti p * ‖B k j p‖) ≤ 1 / 4)
    {m : Fin 4 → Fin 4 → WA1}
    (hm : m + dbarInverseMat (matMulWA B hB m) = -dbarInverseMat (perMat B hB)) :
    ‖m‖ ≤ 1 := by
  have h := norm_le_two_norm_of_add_eq _
    (lipschitz_dbarInverse_matMul B hB hCper) (dbarInverse_matMul_zero B hB) hm
  calc ‖m‖ ≤ 2 * ‖-dbarInverseMat (perMat B hB)‖ := h
    _ = 2 * ‖dbarInverseMat (perMat B hB)‖ := by rw [norm_neg]
    _ ≤ 2 * (2 * ‖perMat B hB‖) := by
        gcongr
        exact norm_dbarInverseMat_le _
    _ ≤ 2 * (2 * (∑ k, ∑ j, ∑' p, wAnti p * ‖B k j p‖)) := by
        gcongr
        exact norm_perMat_le B hB
    _ ≤ 2 * (2 * (1 / 4)) := by gcongr
    _ = 1 := by norm_num

/-- **Поточечное уравнение переноса** для неподвижной точки. -/
theorem dbar_weighted_matrix4_pde
    (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖)
    {m : Fin 4 → Fin 4 → WA1}
    (hm : m + dbarInverseMat (matMulWA B hB m) = -dbarInverseMat (perMat B hB))
    (k j : Fin 4) (x : X) :
    partialC 0 (transportMatrix m k j) x
      + Complex.I * partialC 1 (transportMatrix m k j) x
      + evalCGOSeries (B k j) x
      + ∑ l, evalPerSeries (B k l) x * evalCGOSeries (coeff (m l j)) x = 0 := by
  have hcoef : coeff (m k j)
      = dbarInverseCoeff (fun n => -(B k j n + coeff (matMulWA B hB m k j) n)) := by
    funext n
    have h1 := congrFun (congrFun hm k) j
    have h2 : m k j + dbarInverseWA ((matMulWA B hB m) k j)
        = -dbarInverseWA (perMat B hB k j) := by
      simpa only [Pi.add_apply, Pi.neg_apply, dbarInverseMat] using h1
    have h3 := congrArg (fun w : WA1 => coeff w n) h2
    rw [coeff_add, Pi.add_apply, coeff_dbarInverseWA, coeff_neg, Pi.neg_apply,
      coeff_dbarInverseWA, perMat, coeff_perToWA1] at h3
    rw [dbarInverseCoeff]
    linear_combination h3
  have hc : WeightedSummable (fun n => -(B k j n + coeff (matMulWA B hB m k j) n)) := by
    rw [WeightedSummable]
    have hB' : Summable fun n => wAnti n * ‖B k j n‖ := summable_wAnti_of_wPer (hB k j)
    have hM' : Summable fun n => wAnti n * ‖coeff (matMulWA B hB m k j) n‖ :=
      summable_weight_coeff _
    refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_) (hB'.add hM')
    have hw : (1 + kSq n) ^ 2 ≤ wAnti n := by
      rw [wAnti]
      exact le_mul_of_one_le_left (sq_nonneg _) (by norm_num)
    calc (1 + kSq n) ^ 2 * ‖-(B k j n + coeff (matMulWA B hB m k j) n)‖
        ≤ wAnti n * ‖-(B k j n + coeff (matMulWA B hB m k j) n)‖ :=
          mul_le_mul_of_nonneg_right hw (norm_nonneg _)
      _ = wAnti n * ‖B k j n + coeff (matMulWA B hB m k j) n‖ := by rw [norm_neg]
      _ ≤ wAnti n * (‖B k j n‖ + ‖coeff (matMulWA B hB m k j) n‖) :=
          mul_le_mul_of_nonneg_left (norm_add_le _ _) (wAnti_nonneg n)
      _ = wAnti n * ‖B k j n‖ + wAnti n * ‖coeff (matMulWA B hB m k j) n‖ := by ring
  have hdbar := dbar_evalCGOSeries_eq (c := fun n =>
    -(B k j n + coeff (matMulWA B hB m k j) n)) hc x
  rw [← hcoef] at hdbar
  have hBsum : Summable fun n => ‖B k j n‖ :=
    summable_norm_of_weight (summable_wAnti_of_wPer (hB k j))
  have hMsum : Summable fun n => ‖coeff (matMulWA B hB m k j) n‖ := summable_coeff _
  have hconv : evalCGOSeries (coeff (matMulWA B hB m k j)) x
      = ∑ l, evalPerSeries (B k l) x * evalCGOSeries (coeff (m l j)) x := by
    have hcoeffM : coeff (matMulWA B hB m k j)
        = ∑ l, convPerAnti (B k l) (coeff (m l j)) := by
      simp only [matMulWA]
      rw [coeff_sum]
      exact Finset.sum_congr rfl fun l _ => by rw [convWA, coeff_toWA1]
    rw [hcoeffM, evalCGOSeries_finsetSum]
    · exact Finset.sum_congr rfl fun l _ =>
        evalCGOSeries_convPerAnti (B k l) (hB k l) (coeff (m l j))
          (summable_weight_coeff _) x
    · intro l _
      exact summable_norm_of_weight (summable_weight_conv (B k l) (hB k l)
        (coeff (m l j)) (summable_weight_coeff _)).1
  have hcEval : evalCGOSeries (fun n =>
      -(B k j n + coeff (matMulWA B hB m k j) n)) x
      = -evalCGOSeries (B k j) x
        - ∑ l, evalPerSeries (B k l) x * evalCGOSeries (coeff (m l j)) x := by
    have hfun : (fun n => -(B k j n + coeff (matMulWA B hB m k j) n))
        = -(fun n => B k j n + coeff (matMulWA B hB m k j) n) := rfl
    have hBMsum : Summable fun n =>
        ‖B k j n + coeff (matMulWA B hB m k j) n‖ :=
      Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => norm_add_le _ _)
        (hBsum.add hMsum)
    have hconv' : evalCGOSeries (fun n => coeff (matMulWA B hB m k j) n) x
        = ∑ l, evalPerSeries (B k l) x * evalCGOSeries (coeff (m l j)) x := hconv
    have hsum' : (fun n => B k j n + coeff (matMulWA B hB m k j) n)
        = B k j + coeff (matMulWA B hB m k j) := rfl
    rw [hfun, evalCGOSeries_neg hBMsum x, hsum', evalCGOSeries_add hBsum hMsum x,
      hconv']
    ring
  rw [hcEval] at hdbar
  have hdiff : DifferentiableAt ℝ (evalCGOSeries (coeff (m k j))) x :=
    differentiable_evalCGOSeries
      (weightedSummable_of_wAnti (summable_weight_coeff (m k j))) x
  unfold transportMatrix
  rw [partialC_const_add_shift 0 _ hdiff, partialC_const_add_shift 1 _ hdiff]
  rw [show partialC 0 (evalCGOSeries (coeff (m k j))) x
      + Complex.I * partialC 1 (evalCGOSeries (coeff (m k j))) x
      = -evalCGOSeries (B k j) x
        - ∑ l, evalPerSeries (B k l) x * evalCGOSeries (coeff (m l j)) x
      from hdbar]
  ring

/-- **Матричный `∂̄`-перенос.** Для периодической матрицы `B₊` с малой весовой нормой
существует единственная матрица `m` в `WA4×4` с `m + dbar⁻¹(B₊ m) = -dbar⁻¹ B₊`,
`‖m‖ ≤ 1`, и `M = I₄ + m` класса `C²` поточечно удовлетворяет
`(∂₀ + i ∂₁) M + B₊ M = 0`. -/
theorem dbar_weighted_matrix4_transport
    (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖)
    (hCper : (∑ k, ∑ j, ∑' p, wPer p * ‖B k j p‖) ≤ 1 / 4)
    (hCanti : (∑ k, ∑ j, ∑' p, wAnti p * ‖B k j p‖) ≤ 1 / 4) :
    ∃! m : Fin 4 → Fin 4 → WA1,
      (m + dbarInverseMat (matMulWA B hB m) = -dbarInverseMat (perMat B hB)) ∧
      ‖m‖ ≤ 1 ∧
      (∀ k j, WeightedSummable (coeff (m k j))) ∧
      (∀ k j, ContDiff ℝ 2 (evalCGOSeries (coeff (m k j)))) ∧
      (∀ k j (x : X), partialC 0 (transportMatrix m k j) x
        + Complex.I * partialC 1 (transportMatrix m k j) x
        + evalCGOSeries (B k j) x
        + ∑ l, evalPerSeries (B k l) x * evalCGOSeries (coeff (m l j)) x = 0) := by
  obtain ⟨m, hm, huniq⟩ := dbar_weighted_matrix4_fixed B hB hCper
  exact ⟨m,
    ⟨hm, dbar_weighted_matrix4_norm B hB hCper hCanti hm,
      fun k j => weightedSummable_of_wAnti (summable_weight_coeff (m k j)),
      fun k j => evalCGOSeries_contDiff_two
        (weightedSummable_of_wAnti (summable_weight_coeff (m k j))),
      fun k j x => dbar_weighted_matrix4_pde B hB hm k j x⟩,
    fun m' hm' => huniq m' hm'.1⟩

-- ============================================================================
-- Шаг 4: производная периодического ряда
-- ============================================================================

/-- Из периодической весовой суммируемости следует обычная. -/
theorem summable_norm_of_wPer {c : Z3 → ℂ} (hc : Summable fun p => wPer p * ‖c p‖) :
    Summable fun p => ‖c p‖ := by
  refine Summable.of_nonneg_of_le (fun p => norm_nonneg _) (fun p => ?_) hc
  nth_rewrite 1 [← one_mul ‖c p‖]
  exact mul_le_mul_of_nonneg_right (one_le_wPer p) (norm_nonneg _)

/-- Сдвиг фазы, переводящий антипериодические волны в периодические:
`exp (-(I/2) x₀)`. -/
def eShift (x : X) : ℂ := Complex.exp (-(Complex.I * (1 / 2 : ℂ)) * (x 0 : ℂ))

/-- Скалярное произведение через `k`-вектор: `p·x = k·x - x₀/2`. -/
theorem kDot_eq_sum_pVec_add_half (p : Z3) (x : X) :
    kDot p x = (∑ i, pVec p i * x i) + x 0 / 2 := by
  rw [kDot, Fin.sum_univ_three, Fin.sum_univ_three]
  simp only [kVec_zero, kVec_one, kVec_two, pVec_zero, pVec_one, pVec_two]
  ring

/-- Периодическая волна есть антипериодическая, умноженная на сдвиг фазы. -/
theorem pWave_eq_cgoWave_mul_eShift (p : Z3) (x : X) :
    pWave p x = cgoWave p x * eShift x := by
  rw [pWave, cgoWave, eShift, kDot_eq_sum_pVec_add_half, ← Complex.exp_add]
  congr 1
  push_cast
  ring

/-- Ряд периодических коэффициентов через антипериодический ряд. -/
theorem evalPerSeries_eq_mul_eShift (c : Z3 → ℂ) (_hc : Summable fun p => ‖c p‖) (x : X) :
    evalPerSeries c x = evalCGOSeries c x * eShift x := by
  rw [evalPerSeries, evalCGOSeries, ← tsum_mul_right]
  exact tsum_congr fun p => by rw [pWave_eq_cgoWave_mul_eShift]; ring

/-- `-(I/2) x₀` как непрерывное линейное отображение. -/
def phaseCLM : X →L[ℝ] ℂ :=
  -(Complex.I * (1 / 2 : ℂ)) • (Complex.ofRealCLM.comp (EuclideanSpace.proj 0))

theorem eShift_eq_exp : eShift = fun x => Complex.exp (phaseCLM x) := by
  funext x
  rw [eShift, phaseCLM]
  simp [smul_eq_mul]

/-- Производная сдвига фазы. -/
theorem hasFDerivAt_eShift (x : X) :
    HasFDerivAt eShift (eShift x • phaseCLM) x := by
  have h := (Complex.hasStrictFDerivAt_exp_real (phaseCLM x)).hasFDerivAt.comp x
    phaseCLM.hasFDerivAt
  have hx : Complex.exp (phaseCLM x) = eShift x := by rw [eShift_eq_exp]
  have hcomp : (Complex.exp (phaseCLM x) • (1 : ℂ →L[ℝ] ℂ)).comp phaseCLM
      = eShift x • phaseCLM := by
    rw [hx]
    ext v
    simp [smul_apply]
  rw [hcomp] at h
  have hfun : (Complex.exp ∘ ⇑phaseCLM) = eShift := by
    funext y
    rw [Function.comp_apply, eShift_eq_exp]
  rwa [hfun] at h

/-- Частная производная сдвига фазы. -/
theorem partialC_eShift (i : Fin 3) (x : X) :
    partialC i eShift x
      = eShift x * (-(Complex.I * (1 / 2 : ℂ)) * ((if i = 0 then 1 else 0 : ℝ) : ℂ)) := by
  have h := (hasFDerivAt_eShift x).fderiv
  simp only [partialC]
  rw [h]
  simp only [smul_apply, phaseCLM, ContinuousLinearMap.comp_apply,
    Complex.ofRealCLM_apply, EuclideanSpace.coe_proj, smul_eq_mul]
  rw [show ((coordVector i : X) 0) = (if i = 0 then 1 else 0 : ℝ) from by
    simp [coordVector, eq_comm]]

/-- Дифференцируемость периодического ряда. -/
theorem differentiableAt_evalPerSeries {c : Z3 → ℂ}
    (hc : Summable fun p => wPer p * ‖c p‖) (x : X) :
    DifferentiableAt ℝ (evalPerSeries c) x := by
  have hdecomp : evalPerSeries c = fun y => evalCGOSeries c y * eShift y := by
    funext y
    exact evalPerSeries_eq_mul_eShift c (summable_norm_of_wPer hc) y
  rw [hdecomp]
  exact ((evalCGOSeries_hasFDerivAt
    (weightedSummable_of_wAnti (summable_wAnti_of_wPer hc)) x).differentiableAt).mul
    (hasFDerivAt_eShift x).differentiableAt

/-- Модуль координаты периодического вектора мажорируется `k`-весом. -/
theorem abs_pVec_le_one_add_kSq (n : Z3) (i : Fin 3) : |pVec n i| ≤ 1 + kSq n := by
  have hk : |kVec n i| ≤ Real.sqrt (kSq n) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt
      (Finset.single_le_sum (fun j _ => sq_nonneg (kVec n j)) (Finset.mem_univ i))
  have h2 : Real.sqrt (kSq n) + 1 / 2 ≤ 1 + kSq n := by
    have hs0 : 0 ≤ Real.sqrt (kSq n) := Real.sqrt_nonneg _
    have hs2 : Real.sqrt (kSq n) ^ 2 = kSq n := Real.sq_sqrt (kSq_nonneg n)
    nlinarith
  have h1 : |pVec n i| ≤ |kVec n i| + 1 / 2 := by
    have hshift : pVec n i = kVec n i - (if i = 0 then 1 / 2 else 0) := by
      fin_cases i <;>
        simp [kVec_zero, kVec_one, kVec_two, pVec_zero, pVec_one, pVec_two]
    rw [hshift]
    calc |kVec n i - (if i = 0 then 1 / 2 else 0)|
        ≤ |kVec n i| + |(if i = 0 then 1 / 2 else 0)| := abs_sub _ _
      _ ≤ |kVec n i| + 1 / 2 := by
          gcongr
          split_ifs <;> norm_num
  linarith

/-- Модуль координаты периодического вектора мажорируется весом. -/
theorem abs_pVec_le_one_add (p : Z3) (i : Fin 3) :
    |pVec p i| ≤ 1 + ∑ k, pVec p k ^ 2 := by
  have h1 : |pVec p i| ≤ pVec p i ^ 2 + 1 := by
    nlinarith [abs_nonneg (pVec p i), sq_abs (pVec p i)]
  have h2 : pVec p i ^ 2 ≤ ∑ k, pVec p k ^ 2 :=
    Finset.single_le_sum (fun k _ => sq_nonneg (pVec p k)) (Finset.mem_univ i)
  linarith

/-- Производная периодического ряда: `∂ᵢ` соответствует умножению коэффициентов
на `I pᵢ`. -/
theorem partialC_evalPerSeries {c : Z3 → ℂ} (hc : Summable fun p => wPer p * ‖c p‖)
    (i : Fin 3) (x : X) :
    partialC i (evalPerSeries c) x
      = evalPerSeries (fun p => Complex.I * (pVec p i : ℂ) * c p) x := by
  have hnorm : Summable fun p => ‖c p‖ := summable_norm_of_wPer hc
  have hw : WeightedSummable c := weightedSummable_of_wAnti (summable_wAnti_of_wPer hc)
  have hdecomp : evalPerSeries c = fun y => evalCGOSeries c y * eShift y := by
    funext y
    exact evalPerSeries_eq_mul_eShift c hnorm y
  have hc' : Summable fun p => ‖Complex.I * (pVec p i : ℂ) * c p‖ := by
    refine Summable.of_nonneg_of_le (fun p => norm_nonneg _) (fun p => ?_) hc
    rw [norm_mul, norm_mul, Complex.norm_I, one_mul, Complex.norm_real, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_right
      ((abs_pVec_le_one_add p i).trans (by
        have h0 : (0 : ℝ) ≤ ∑ k, pVec p k ^ 2 :=
          Finset.sum_nonneg fun k _ => sq_nonneg _
        unfold wPer
        nlinarith))
      (norm_nonneg _)
  have hdecomp2 : evalPerSeries (fun p => Complex.I * (pVec p i : ℂ) * c p)
      = fun y => evalCGOSeries (fun p => Complex.I * (pVec p i : ℂ) * c p) y * eShift y := by
    funext y
    exact evalPerSeries_eq_mul_eShift _ (by
      simpa only [norm_mul, Complex.norm_I, one_mul, Complex.norm_real, Real.norm_eq_abs]
        using hc') y
  rw [hdecomp, hdecomp2, partialC_mul_shift i
    (evalCGOSeries_hasFDerivAt hw x).differentiableAt (hasFDerivAt_eShift x).differentiableAt,
    partialC_evalCGOSeries hw i x, partialC_eShift i x]
  have hS : evalCGOSeries c x = ∑' n, c n * cgoWave n x := rfl
  have hsum0 : Summable fun n => c n * cgoWave n x := summable_term hnorm x
  have hsum1 : Summable fun n => c n * cgoWave n x * Complex.I * (kVec n i : ℂ) := by
    have hW : Summable fun n => (1 + kSq n) ^ 2 * ‖c n‖ := hw
    refine Summable.of_norm_bounded hW fun n => ?_
    simp only [norm_mul, norm_cgoWave, Complex.norm_I, mul_one, Complex.norm_real,
      Real.norm_eq_abs]
    calc ‖c n‖ * |kVec n i| ≤ ‖c n‖ * (1 + kSq n) := by
          gcongr
          exact abs_kVec_le_one_add_kSq n i
      _ ≤ (1 + kSq n) ^ 2 * ‖c n‖ := by
          rw [mul_comm ‖c n‖]
          exact mul_le_mul_of_nonneg_right (by nlinarith [one_le_one_add_kSq n]) (norm_nonneg _)
  have hsum2 : Summable fun n =>
      c n * cgoWave n x * Complex.I * (pVec n i : ℂ) := by
    have hW : Summable fun n => (1 + kSq n) ^ 2 * ‖c n‖ := hw
    refine Summable.of_norm_bounded hW fun n => ?_
    simp only [norm_mul, norm_cgoWave, Complex.norm_I, mul_one, Complex.norm_real,
      Real.norm_eq_abs]
    calc ‖c n‖ * |pVec n i| ≤ ‖c n‖ * (1 + kSq n) := by
          gcongr
          exact abs_pVec_le_one_add_kSq n i
      _ ≤ (1 + kSq n) ^ 2 * ‖c n‖ := by
          rw [mul_comm ‖c n‖]
          exact mul_le_mul_of_nonneg_right (by nlinarith [one_le_one_add_kSq n]) (norm_nonneg _)
  have hsum3 : Summable fun n => c n * cgoWave n x *
      (-(Complex.I * (1 / 2 : ℂ)) * ((if i = 0 then 1 else 0 : ℝ) : ℂ)) :=
    hsum0.mul_right _
  have hmain : (∑' n, c n * cgoWave n x) *
        (-(Complex.I * (1 / 2 : ℂ)) * ((if i = 0 then 1 else 0 : ℝ) : ℂ))
      + ∑' n, c n * cgoWave n x * Complex.I * (kVec n i : ℂ)
      = evalCGOSeries (fun p => Complex.I * (pVec p i : ℂ) * c p) x := by
    rw [← tsum_mul_right, ← Summable.tsum_add hsum3 hsum1]
    rw [show evalCGOSeries (fun p => Complex.I * (pVec p i : ℂ) * c p) x
        = ∑' n, c n * cgoWave n x * Complex.I * (pVec n i : ℂ) from
      tsum_congr fun n => by ring]
    refine tsum_congr fun n => ?_
    have hk : kVec n i = pVec n i + (if i = 0 then (1 / 2 : ℝ) else 0) := by
      fin_cases i <;>
        simp [kVec_zero, kVec_one, kVec_two, pVec_zero, pVec_one, pVec_two]
    rw [hk]
    push_cast
    split_ifs <;> push_cast <;> ring
  beta_reduce
  calc evalCGOSeries c x *
        (eShift x * (-(Complex.I * (1 / 2 : ℂ)) * ((if i = 0 then 1 else 0 : ℝ) : ℂ)))
      + eShift x * ∑' n, c n * cgoWave n x * Complex.I * (kVec n i : ℂ)
      = ((∑' n, c n * cgoWave n x) *
          (-(Complex.I * (1 / 2 : ℂ)) * ((if i = 0 then 1 else 0 : ℝ) : ℂ))
        + ∑' n, c n * cgoWave n x * Complex.I * (kVec n i : ℂ)) * eShift x := by
        rw [hS]
        ring
    _ = evalCGOSeries (fun p => Complex.I * (pVec p i : ℂ) * c p) x * eShift x := by
        rw [hmain]

/-- Правило произведения для произведения периодического и антипериодического рядов. -/
theorem partialC_evalPerSeries_mul {A : Z3 → ℂ}
    (hA : Summable fun p => wPer p * ‖A p‖) {c : Z3 → ℂ}
    (hc : Summable fun n => wAnti n * ‖c n‖) (i : Fin 3) (x : X) :
    partialC i (fun y => evalPerSeries A y * evalCGOSeries c y) x
      = evalPerSeries (fun p => Complex.I * (pVec p i : ℂ) * A p) x * evalCGOSeries c x
        + evalPerSeries A x * partialC i (evalCGOSeries c) x := by
  rw [partialC_mul_shift i (differentiableAt_evalPerSeries hA x)
    (evalCGOSeries_hasFDerivAt (weightedSummable_of_wAnti hc) x).differentiableAt,
    partialC_evalPerSeries hA i x]
  ring

-- ============================================================================
-- Шаг 5: CGO-решатель с дрейфом первого порядка
-- ============================================================================

/-- Суммарная весовая норма дрейфа: `∑ i ∑ k ∑ j ∑' p, wPer p ‖A i k j p‖`. -/
def coefSum3 (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ) : ℝ :=
  ∑ i, ∑ k, ∑ j, ∑' p, wPer p * ‖A i k j p‖

theorem coefSum3_nonneg (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ) : 0 ≤ coefSum3 A :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ =>
    tsum_nonneg fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _)

theorem weight_le_coefSum3 (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ) (i : Fin 3) (k j : Fin 4) :
    (∑' p, wPer p * ‖A i k j p‖) ≤ coefSum3 A := by
  have hrow : ∀ i' : Fin 3, (∑ k, ∑ j, ∑' p, wPer p * ‖A i' k j p‖) ≤ coefSum3 A := fun i' =>
    Finset.single_le_sum (f := fun i' => ∑ k, ∑ j, ∑' p, wPer p * ‖A i' k j p‖)
      (fun _ _ => Finset.sum_nonneg fun k _ => Finset.sum_nonneg fun j _ =>
        tsum_nonneg fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _))
      (Finset.mem_univ i')
  exact (Finset.single_le_sum (f := fun j => ∑' p, wPer p * ‖A i k j p‖)
    (fun _ _ => tsum_nonneg fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _))
    (Finset.mem_univ j)).trans
    ((Finset.single_le_sum (f := fun k => ∑ j, ∑' p, wPer p * ‖A i k j p‖)
      (fun _ _ => Finset.sum_nonneg fun j _ =>
        tsum_nonneg fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _))
      (Finset.mem_univ k)).trans (hrow i))

/-- Дрейфовая часть: `∑ i T_ζ (∂ᵢ (Aᵢ ·))`. -/
def driftOpWA (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (τ : ℝ) (hτ : 1 ≤ τ) (R : WA4) : WA4 :=
  fun k => ∑ i, cgoDivGradOpWA τ hτ i (∑ j, convWA (A i k j) (hA i k j) (R j))

/-- Сжимающее отображение правой части с дрейфом первого порядка и потенциалом. -/
def driftK (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (M₀ : Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖)
    (hM₀ : ∀ k j, Summable fun p => wPer p * ‖M₀ k j p‖)
    (τ : ℝ) (hτ : 1 ≤ τ) (R : WA4) : WA4 :=
  driftOpWA A hA τ hτ R
    - TW τ hτ (fun k => ∑ i, ∑ j, convWA (dA i k j) (hdA i k j) (R j))
    + TW τ hτ (Mop M₀ hM₀ R)

theorem norm_sum_convWA_le (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖) (i : Fin 3) (k : Fin 4)
    (R : WA4) :
    ‖∑ j, convWA (A i k j) (hA i k j) (R j)‖
      ≤ (∑ j, ∑' p, wPer p * ‖A i k j p‖) * ‖R‖ := by
  calc ‖∑ j, convWA (A i k j) (hA i k j) (R j)‖
      ≤ ∑ j, ‖convWA (A i k j) (hA i k j) (R j)‖ := norm_sum_le _ _
    _ ≤ ∑ j, (∑' p, wPer p * ‖A i k j p‖) * ‖R j‖ :=
        Finset.sum_le_sum fun j _ => norm_convWA_le _ _ _
    _ ≤ ∑ j, (∑' p, wPer p * ‖A i k j p‖) * ‖R‖ := by
        refine Finset.sum_le_sum fun j _ => ?_
        gcongr
        · exact tsum_nonneg fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _)
        · exact norm_le_pi_norm R j
    _ = (∑ j, ∑' p, wPer p * ‖A i k j p‖) * ‖R‖ := by rw [Finset.sum_mul]

theorem norm_driftOpWA_le (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (τ : ℝ) (hτ : 1 ≤ τ) (R : WA4) :
    ‖driftOpWA A hA τ hτ R‖ ≤ 4 * coefSum3 A * ‖R‖ := by
  have hC : 0 ≤ coefSum3 A := coefSum3_nonneg A
  refine (pi_norm_le_iff_of_nonneg
    (mul_nonneg (mul_nonneg (by norm_num) hC) (norm_nonneg R))).mpr fun k => ?_
  calc ‖driftOpWA A hA τ hτ R k‖
      = ‖∑ i, cgoDivGradOpWA τ hτ i (∑ j, convWA (A i k j) (hA i k j) (R j))‖ := rfl
    _ ≤ ∑ i, ‖cgoDivGradOpWA τ hτ i (∑ j, convWA (A i k j) (hA i k j) (R j))‖ :=
        norm_sum_le _ _
    _ ≤ ∑ i, 4 * ‖∑ j, convWA (A i k j) (hA i k j) (R j)‖ :=
        Finset.sum_le_sum fun i _ => norm_cgoDivGradOpWA_le τ hτ i _
    _ ≤ ∑ i, 4 * ((∑ j, ∑' p, wPer p * ‖A i k j p‖) * ‖R‖) := by
        refine Finset.sum_le_sum fun i _ => ?_
        gcongr
        exact norm_sum_convWA_le A hA i k R
    _ = 4 * (∑ i, ∑ j, ∑' p, wPer p * ‖A i k j p‖) * ‖R‖ := by
        rw [← Finset.mul_sum, ← Finset.sum_mul]
        ring
    _ ≤ 4 * coefSum3 A * ‖R‖ := by
        apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
        apply mul_le_mul_of_nonneg_left _ (by norm_num)
        exact Finset.sum_le_sum fun i _ =>
          Finset.single_le_sum (f := fun k' => ∑ j, ∑' p, wPer p * ‖A i k' j p‖)
            (fun _ _ => Finset.sum_nonneg fun j _ =>
              tsum_nonneg fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _))
            (Finset.mem_univ k)

theorem norm_driftK_le (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖)
    (M₀ : Fin 4 → Fin 4 → Z3 → ℂ)
    (hM₀ : ∀ k j, Summable fun p => wPer p * ‖M₀ k j p‖)
    (τ : ℝ) (hτ : 1 ≤ τ) (R : WA4) :
    ‖driftK A dA M₀ hA hdA hM₀ τ hτ R‖
      ≤ (4 * coefSum3 A + τ⁻¹ * coefSum3 dA + τ⁻¹ * coefSum M₀) * ‖R‖ := by
  have h1 : ‖driftK A dA M₀ hA hdA hM₀ τ hτ R‖
      ≤ ‖driftOpWA A hA τ hτ R‖
        + ‖TW τ hτ (fun k => ∑ i, ∑ j, convWA (dA i k j) (hdA i k j) (R j))‖
        + ‖TW τ hτ (Mop M₀ hM₀ R)‖ := by
    unfold driftK
    calc ‖driftOpWA A hA τ hτ R
          - TW τ hτ (fun k => ∑ i, ∑ j, convWA (dA i k j) (hdA i k j) (R j))
          + TW τ hτ (Mop M₀ hM₀ R)‖
        ≤ ‖driftOpWA A hA τ hτ R
            - TW τ hτ (fun k => ∑ i, ∑ j, convWA (dA i k j) (hdA i k j) (R j))‖
          + ‖TW τ hτ (Mop M₀ hM₀ R)‖ := norm_add_le _ _
      _ ≤ (‖driftOpWA A hA τ hτ R‖
            + ‖TW τ hτ (fun k => ∑ i, ∑ j, convWA (dA i k j) (hdA i k j) (R j))‖)
          + ‖TW τ hτ (Mop M₀ hM₀ R)‖ := by
          gcongr
          exact norm_sub_le _ _
      _ = _ := by ring
  have h2 : ‖TW τ hτ (fun k => ∑ i, ∑ j, convWA (dA i k j) (hdA i k j) (R j))‖
      ≤ τ⁻¹ * coefSum3 dA * ‖R‖ := by
    calc ‖TW τ hτ (fun k => ∑ i, ∑ j, convWA (dA i k j) (hdA i k j) (R j))‖
        ≤ τ⁻¹ * ‖(fun k => ∑ i, ∑ j, convWA (dA i k j) (hdA i k j) (R j))‖ :=
          norm_TW_le τ hτ _
      _ ≤ τ⁻¹ * (coefSum3 dA * ‖R‖) := by
          gcongr
          refine (pi_norm_le_iff_of_nonneg
            (mul_nonneg (coefSum3_nonneg dA) (norm_nonneg R))).mpr fun k => ?_
          calc ‖∑ i, ∑ j, convWA (dA i k j) (hdA i k j) (R j)‖
              ≤ ∑ i, ‖∑ j, convWA (dA i k j) (hdA i k j) (R j)‖ := norm_sum_le _ _
            _ ≤ ∑ i, (∑ j, ∑' p, wPer p * ‖dA i k j p‖) * ‖R‖ := by
                refine Finset.sum_le_sum fun i _ => ?_
                exact norm_sum_convWA_le dA hdA i k R
            _ = (∑ i, ∑ j, ∑' p, wPer p * ‖dA i k j p‖) * ‖R‖ := by
                rw [Finset.sum_mul]
            _ ≤ coefSum3 dA * ‖R‖ := by
                apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
                exact Finset.sum_le_sum fun i _ =>
                  Finset.single_le_sum
                    (f := fun k' => ∑ j, ∑' p, wPer p * ‖dA i k' j p‖)
                    (fun _ _ => Finset.sum_nonneg fun j _ =>
                      tsum_nonneg fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _))
                    (Finset.mem_univ k)
      _ = τ⁻¹ * coefSum3 dA * ‖R‖ := by ring
  have h3 : ‖TW τ hτ (Mop M₀ hM₀ R)‖ ≤ τ⁻¹ * coefSum M₀ * ‖R‖ := by
    calc ‖TW τ hτ (Mop M₀ hM₀ R)‖ ≤ τ⁻¹ * ‖Mop M₀ hM₀ R‖ := norm_TW_le τ hτ _
      _ ≤ τ⁻¹ * (coefSum M₀ * ‖R‖) := by
          gcongr
          exact norm_Mop_le M₀ hM₀ R
      _ = τ⁻¹ * coefSum M₀ * ‖R‖ := by ring
  calc ‖driftK A dA M₀ hA hdA hM₀ τ hτ R‖
      ≤ ‖driftOpWA A hA τ hτ R‖
        + ‖TW τ hτ (fun k => ∑ i, ∑ j, convWA (dA i k j) (hdA i k j) (R j))‖
        + ‖TW τ hτ (Mop M₀ hM₀ R)‖ := h1
    _ ≤ 4 * coefSum3 A * ‖R‖ + τ⁻¹ * coefSum3 dA * ‖R‖ + τ⁻¹ * coefSum M₀ * ‖R‖ := by
        linarith [norm_driftOpWA_le A hA τ hτ R, h2, h3]
    _ = (4 * coefSum3 A + τ⁻¹ * coefSum3 dA + τ⁻¹ * coefSum M₀) * ‖R‖ := by ring

theorem driftOpWA_sub (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (τ : ℝ) (hτ : 1 ≤ τ) (R R' : WA4) :
    driftOpWA A hA τ hτ R - driftOpWA A hA τ hτ R' = driftOpWA A hA τ hτ (R - R') := by
  funext k
  rw [Pi.sub_apply]
  have h1 : driftOpWA A hA τ hτ R k - driftOpWA A hA τ hτ R' k
      = ∑ i, (cgoDivGradOpWA τ hτ i (∑ j, convWA (A i k j) (hA i k j) (R j))
        - cgoDivGradOpWA τ hτ i (∑ j, convWA (A i k j) (hA i k j) (R' j))) := by
    rw [driftOpWA, driftOpWA, ← Finset.sum_sub_distrib]
  rw [h1]
  show (∑ i, (cgoDivGradOpWA τ hτ i (∑ j, convWA (A i k j) (hA i k j) (R j))
        - cgoDivGradOpWA τ hτ i (∑ j, convWA (A i k j) (hA i k j) (R' j))))
      = ∑ i, cgoDivGradOpWA τ hτ i (∑ j, convWA (A i k j) (hA i k j) ((R - R') j))
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← map_sub]
  congr 1
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun j _ => by rw [convWA_sub]; rfl

theorem twDrift_sub (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖)
    (τ : ℝ) (hτ : 1 ≤ τ) (R R' : WA4) :
    TW τ hτ (fun k => ∑ i, ∑ j, convWA (dA i k j) (hdA i k j) (R j))
      - TW τ hτ (fun k => ∑ i, ∑ j, convWA (dA i k j) (hdA i k j) (R' j))
      = TW τ hτ (fun k => ∑ i, ∑ j, convWA (dA i k j) (hdA i k j) ((R - R') j)) := by
  rw [TW_sub]
  congr 1
  funext k
  rw [Pi.sub_apply]
  have h1 : (∑ i, ∑ j, convWA (dA i k j) (hdA i k j) (R j))
      - (∑ i, ∑ j, convWA (dA i k j) (hdA i k j) (R' j))
      = ∑ i, ((∑ j, convWA (dA i k j) (hdA i k j) (R j))
        - (∑ j, convWA (dA i k j) (hdA i k j) (R' j))) := by
    rw [← Finset.sum_sub_distrib]
  rw [h1]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun j _ => by rw [convWA_sub]; rfl

theorem driftK_sub (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖)
    (M₀ : Fin 4 → Fin 4 → Z3 → ℂ)
    (hM₀ : ∀ k j, Summable fun p => wPer p * ‖M₀ k j p‖)
    (τ : ℝ) (hτ : 1 ≤ τ) (R R' : WA4) :
    driftK A dA M₀ hA hdA hM₀ τ hτ R - driftK A dA M₀ hA hdA hM₀ τ hτ R'
      = driftK A dA M₀ hA hdA hM₀ τ hτ (R - R') := by
  have h1 : driftK A dA M₀ hA hdA hM₀ τ hτ R - driftK A dA M₀ hA hdA hM₀ τ hτ R'
      = (driftOpWA A hA τ hτ R - driftOpWA A hA τ hτ R')
        - (TW τ hτ (fun k => ∑ i, ∑ j, convWA (dA i k j) (hdA i k j) (R j))
          - TW τ hτ (fun k => ∑ i, ∑ j, convWA (dA i k j) (hdA i k j) (R' j)))
        + (TW τ hτ (Mop M₀ hM₀ R) - TW τ hτ (Mop M₀ hM₀ R')) := by
    unfold driftK
    abel
  rw [h1, driftOpWA_sub, twDrift_sub, TW_sub, Mop_sub]
  unfold driftK
  abel

theorem lipschitz_driftK (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖)
    (M₀ : Fin 4 → Fin 4 → Z3 → ℂ)
    (hM₀ : ∀ k j, Summable fun p => wPer p * ‖M₀ k j p‖)
    (τ : ℝ) (hτ : 1 ≤ τ) (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ) :
    LipschitzWith ⟨1 / 2, by norm_num⟩ (driftK A dA M₀ hA hdA hM₀ τ hτ) := by
  have hτ0 : (0 : ℝ) < τ := by linarith
  have hcont : 4 * coefSum3 A + τ⁻¹ * coefSum3 dA + τ⁻¹ * coefSum M₀ ≤ 1 / 2 := by
    have hτinv : τ * τ⁻¹ = 1 := mul_inv_cancel₀ hτ0.ne'
    have h2 : 4 * (coefSum3 dA + coefSum M₀) ≤ τ := by linarith
    have h1 : τ⁻¹ * (coefSum3 dA + coefSum M₀) ≤ 1 / 4 := by
      nlinarith [mul_nonneg (inv_nonneg.mpr hτ0.le) (coefSum3_nonneg dA),
        mul_nonneg (inv_nonneg.mpr hτ0.le) (coefSum_nonneg M₀), h2, hτinv]
    have h3 : 4 * coefSum3 A + τ⁻¹ * coefSum3 dA + τ⁻¹ * coefSum M₀
        = 4 * coefSum3 A + τ⁻¹ * (coefSum3 dA + coefSum M₀) := by ring
    rw [h3]
    linarith
  apply LipschitzWith.of_dist_le_mul
  intro x y
  have hsub : driftK A dA M₀ hA hdA hM₀ τ hτ x - driftK A dA M₀ hA hdA hM₀ τ hτ y
      = driftK A dA M₀ hA hdA hM₀ τ hτ (x - y) := driftK_sub A hA dA hdA M₀ hM₀ τ hτ x y
  have h1 : ‖driftK A dA M₀ hA hdA hM₀ τ hτ (x - y)‖ ≤ (1 / 2) * ‖x - y‖ := by
    calc ‖driftK A dA M₀ hA hdA hM₀ τ hτ (x - y)‖
        ≤ (4 * coefSum3 A + τ⁻¹ * coefSum3 dA + τ⁻¹ * coefSum M₀) * ‖x - y‖ :=
          norm_driftK_le A hA dA hdA M₀ hM₀ τ hτ (x - y)
      _ ≤ (1 / 2) * ‖x - y‖ := by
          apply mul_le_mul_of_nonneg_right hcont (norm_nonneg _)
  calc dist (driftK A dA M₀ hA hdA hM₀ τ hτ x) (driftK A dA M₀ hA hdA hM₀ τ hτ y)
      = ‖driftK A dA M₀ hA hdA hM₀ τ hτ x - driftK A dA M₀ hA hdA hM₀ τ hτ y‖ := dist_eq_norm _ _
    _ = ‖driftK A dA M₀ hA hdA hM₀ τ hτ (x - y)‖ := by rw [hsub]
    _ ≤ (1 / 2) * ‖x - y‖ := h1
    _ = (⟨1 / 2, by norm_num⟩ : NNReal) * dist x y := by
        rw [dist_eq_norm]

theorem cgoInvWA_zero (τ : ℝ) (hτ : 1 ≤ τ) : cgoInvWA τ hτ (0 : WA1) = 0 := by
  have h := cgoInvWA_sub τ hτ (0 : WA1) 0
  simpa using h.symm

theorem TW_zero (τ : ℝ) (hτ : 1 ≤ τ) : TW τ hτ (0 : WA4) = 0 := by
  funext k
  exact cgoInvWA_zero τ hτ

theorem Mop_zero (M : Fin 4 → Fin 4 → Z3 → ℂ)
    (hM : ∀ k j, Summable fun p => wPer p * ‖M k j p‖) :
    Mop M hM (0 : WA4) = 0 := by
  funext k
  simp only [Mop]
  apply Finset.sum_eq_zero
  intro j _
  rw [show (0 : WA4) j = 0 from rfl, convWA_zero]

theorem driftK_zero (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖)
    (M₀ : Fin 4 → Fin 4 → Z3 → ℂ)
    (hM₀ : ∀ k j, Summable fun p => wPer p * ‖M₀ k j p‖)
    (τ : ℝ) (hτ : 1 ≤ τ) :
    driftK A dA M₀ hA hdA hM₀ τ hτ 0 = 0 := by
  have h1 : driftOpWA A hA τ hτ (0 : WA4) = 0 := by
    funext k
    simp only [driftOpWA]
    apply Finset.sum_eq_zero
    intro i _
    have hi : (∑ j, convWA (A i k j) (hA i k j) ((0 : WA4) j)) = 0 := by
      apply Finset.sum_eq_zero
      intro j _
      rw [show (0 : WA4) j = 0 from rfl, convWA_zero]
    rw [hi, map_zero]
  have h2 : (fun k => ∑ i, ∑ j, convWA (dA i k j) (hdA i k j) ((0 : WA4) j)) = 0 := by
    funext k
    apply Finset.sum_eq_zero
    intro i _
    apply Finset.sum_eq_zero
    intro j _
    rw [show (0 : WA4) j = 0 from rfl, convWA_zero]
  unfold driftK
  rw [h1, h2, TW_zero, Mop_zero, TW_zero]
  simp

/-- `I kᵢ u` под рядом: `∑ I kᵢ cₙ wₙ = ∂ᵢ ∑ cₙ wₙ`. -/
theorem evalCGOSeries_IkMul (v : WA1) (i : Fin 3) (x : X) :
    evalCGOSeries (fun n => Complex.I * (kVec n i : ℂ) * coeff v n) x
      = partialC i (evalCGOSeries (coeff v)) x := by
  rw [partialC_evalCGOSeries (weightedSummable_of_wAnti (summable_weight_coeff v)) i x]
  exact tsum_congr fun n => by ring

/-- **Сжимающая неподвижная точка для CGO-задачи с дрейфом.** -/
theorem drift_fixed_point (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖)
    (M₀ : Fin 4 → Fin 4 → Z3 → ℂ)
    (hM₀ : ∀ k j, Summable fun p => wPer p * ‖M₀ k j p‖)
    (τ : ℝ) (hτ1 : 1 ≤ τ) (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ) (f : WA4) :
    ∃! R : WA4, R + driftK A dA M₀ hA hdA hM₀ τ hτ1 R = TW τ hτ1 f :=
  exists_unique_add_eq_of_lipschitz_half _
    (lipschitz_driftK A hA dA hdA M₀ hM₀ τ hτ1 hAsmall hτbig) _

theorem drift_solution_norm (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖)
    (M₀ : Fin 4 → Fin 4 → Z3 → ℂ)
    (hM₀ : ∀ k j, Summable fun p => wPer p * ‖M₀ k j p‖)
    (τ : ℝ) (hτ1 : 1 ≤ τ) (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ) (f : WA4) {R : WA4}
    (hR : R + driftK A dA M₀ hA hdA hM₀ τ hτ1 R = TW τ hτ1 f) :
    ‖R‖ ≤ (4 / τ) * ‖f‖ := by
  have hτ0 : (0 : ℝ) < τ := by linarith
  have h := norm_le_two_norm_of_add_eq _
    (lipschitz_driftK A hA dA hdA M₀ hM₀ τ hτ1 hAsmall hτbig)
    (driftK_zero A hA dA hdA M₀ hM₀ τ hτ1) hR
  have h2 : ‖TW τ hτ1 f‖ ≤ τ⁻¹ * ‖f‖ := norm_TW_le τ hτ1 f
  calc ‖R‖ ≤ 2 * ‖TW τ hτ1 f‖ := h
    _ ≤ 2 * (τ⁻¹ * ‖f‖) := by gcongr
    _ = (2 * τ⁻¹) * ‖f‖ := by ring
    _ ≤ (4 * τ⁻¹) * ‖f‖ := by
        apply mul_le_mul_of_nonneg_right _ (norm_nonneg f)
        have h0 : 0 ≤ τ⁻¹ := inv_nonneg.mpr hτ0.le
        nlinarith
    _ = (4 / τ) * ‖f‖ := by rw [div_eq_mul_inv]


-- ============================================================================
-- Шаг 6: главная теорема о CGO-решении с дрейфом
-- ============================================================================

/-- Оценка модуля CGO-символа сверху: `‖p_ζ(n)‖ ≤ (1 + 4τ) (1 + |k|²)` при `τ ≥ 0`. -/
theorem norm_cgoSymbol_le (τ : ℝ) (hτ : 0 ≤ τ) (n : Z3) :
    ‖cgoSymbol τ n‖ ≤ (1 + 4 * τ) * (1 + kSq n) := by
  have hksq : (0 : ℝ) ≤ kSq n := kSq_nonneg n
  have hζ : ‖cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ))‖ ≤ 2 * τ * (1 + kSq n) := by
    have hζsum : ∑ i : Fin 3, ‖zetaCGO τ i‖ = 2 * τ := by
      rw [Fin.sum_univ_three]
      simp only [zetaCGO_zero, zetaCGO_one, zetaCGO_two, norm_mul, Complex.norm_I, one_mul,
        Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hτ, norm_zero]
      ring
    have hdot : cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ))
        = ∑ i : Fin 3, zetaCGO τ i * (kVec n i : ℂ) := rfl
    rw [hdot]
    calc ‖∑ i : Fin 3, zetaCGO τ i * (kVec n i : ℂ)‖
        ≤ ∑ i : Fin 3, ‖zetaCGO τ i * (kVec n i : ℂ)‖ := norm_sum_le _ _
      _ ≤ ∑ i : Fin 3, ‖zetaCGO τ i‖ * (1 + kSq n) := by
          refine Finset.sum_le_sum fun i _ => ?_
          rw [norm_mul, Complex.norm_real, Real.norm_eq_abs]
          exact mul_le_mul_of_nonneg_left (abs_kVec_le_one_add_kSq n i) (norm_nonneg _)
      _ = (∑ i : Fin 3, ‖zetaCGO τ i‖) * (1 + kSq n) := by rw [Finset.sum_mul]
      _ = 2 * τ * (1 + kSq n) := by rw [hζsum]
  have hsym : cgoSymbol τ n
      = -((kSq n : ℂ)) + 2 * Complex.I * cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ)) := by
    rw [cgoSymbol, sum_kVec_sq_complex]
  rw [hsym]
  calc ‖-((kSq n : ℂ)) + 2 * Complex.I * cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ))‖
      ≤ ‖(kSq n : ℂ)‖ + ‖2 * Complex.I * cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ))‖ := by
        rw [← norm_neg (kSq n : ℂ)]
        exact norm_add_le _ _
    _ = kSq n + 2 * ‖cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ))‖ := by
        simp only [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hksq, norm_mul,
          Complex.norm_I, Complex.norm_ofNat]
        ring
    _ ≤ kSq n + 2 * (2 * τ * (1 + kSq n)) := by
        have := hζ
        nlinarith
    _ ≤ (1 + 4 * τ) * (1 + kSq n) := by nlinarith

/-- Умножение на CGO-символ сохраняет весовую суммируемость (по норме). -/
theorem summable_norm_cgoSymbol_mul {c : Z3 → ℂ} (hc : WeightedSummable c)
    (τ : ℝ) (hτ : 1 ≤ τ) :
    Summable fun n => ‖cgoSymbol τ n * c n‖ := by
  have hτ0 : 0 ≤ τ := by linarith
  refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_)
    ((weightedSummable_one_add_kSq hc).mul_left (1 + 4 * τ))
  rw [norm_mul]
  calc ‖cgoSymbol τ n‖ * ‖c n‖ ≤ ((1 + 4 * τ) * (1 + kSq n)) * ‖c n‖ := by
        gcongr
        exact norm_cgoSymbol_le τ hτ0 n
    _ = (1 + 4 * τ) * ((1 + kSq n) * ‖c n‖) := by ring

/-- Разность двух умножений на CGO-символ суммируема по норме. -/
theorem summable_norm_cgoSymbol_mul_sub {c1 c2 : Z3 → ℂ}
    (h1 : WeightedSummable c1) (h2 : WeightedSummable c2) (τ : ℝ) (hτ : 1 ≤ τ) :
    Summable fun n => ‖cgoSymbol τ n * c1 n - cgoSymbol τ n * c2 n‖ := by
  refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => ?_)
    ((summable_norm_cgoSymbol_mul h1 τ hτ).add (summable_norm_cgoSymbol_mul h2 τ hτ))
  calc ‖cgoSymbol τ n * c1 n - cgoSymbol τ n * c2 n‖
      = ‖cgoSymbol τ n * (c1 n - c2 n)‖ := by ring_nf
    _ ≤ ‖cgoSymbol τ n * c1 n‖ + ‖cgoSymbol τ n * c2 n‖ := by
        have h : cgoSymbol τ n * (c1 n - c2 n)
            = cgoSymbol τ n * c1 n - cgoSymbol τ n * c2 n := by ring
        rw [h]
        exact norm_sub_le _ _

/-- Умножение на `I kᵢ` сохраняет `ℓ¹`-суммируемость норм. -/
theorem summable_norm_kVec_mul {c : Z3 → ℂ} (hc : WeightedSummable c) (i : Fin 3) :
    Summable fun n => ‖Complex.I * (kVec n i : ℂ) * c n‖ := by
  refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_)
    (weightedSummable_one_add_kSq hc)
  rw [norm_mul, norm_mul, Complex.norm_I, one_mul, Complex.norm_real, Real.norm_eq_abs]
  calc |kVec n i| * ‖c n‖ ≤ (1 + kSq n) * ‖c n‖ := by
        gcongr
        exact abs_kVec_le_one_add_kSq n i
    _ = (1 + kSq n) * ‖c n‖ := rfl

/-- Свёртка с периодическим ядром даёт `ℓ¹`-суммируемую норму. -/
theorem summable_norm_convPerAnti (B : Z3 → ℂ)
    (hB : Summable fun p => wPer p * ‖B p‖) (c : Z3 → ℂ)
    (hc : Summable fun n => wAnti n * ‖c n‖) :
    Summable fun n => ‖convPerAnti B c n‖ := by
  have h := (summable_weight_conv B hB c hc).1
  refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => ?_) h
  nth_rewrite 1 [← one_mul ‖convPerAnti B c n‖]
  exact mul_le_mul_of_nonneg_right (one_le_wAnti n) (norm_nonneg _)

/-- Конечная сумма суммируемых функций суммируема. -/
theorem summable_finset_sum {ι β : Type*} (s : Finset ι) {F : ι → β → ℝ}
    (hF : ∀ i ∈ s, Summable (F i)) : Summable fun n => ∑ i ∈ s, F i n := by
  classical
  induction s using Finset.induction with
  | empty => simp
  | insert a s ha ih =>
      simp only [Finset.sum_insert ha]
      exact (hF a (Finset.mem_insert_self a s)).add
        (ih fun i hi => hF i (Finset.mem_insert_of_mem hi))



/-- Скалярное тождество: `(Δ + 2ζ·∇) (T_ζ g) = g` поточечно. -/
theorem laplaceC_add_grad_cgoInvWA (τ : ℝ) (hτ : 1 ≤ τ) (g : WA1) (x : X) :
    laplaceC (evalCGOSeries (coeff (cgoInvWA τ hτ g))) x
      + 2 * ∑ m, zetaCGO τ m * partialC m (evalCGOSeries (coeff (cgoInvWA τ hτ g))) x
      = evalCGOSeries (coeff g) x := by
  have hc : WeightedSummable (coeff (cgoInvWA τ hτ g)) :=
    weightedSummable_of_wAnti (summable_weight_coeff _)
  rw [laplaceC_add_grad_evalCGOSeries τ hc x, evalCGOSeries, evalCGOSeries]
  refine tsum_congr fun n => ?_
  rw [coeff_cgoInvWA]
  have hp := cgoSymbol_ne_zero τ hτ n
  show cgoSymbol τ n * ((cgoSymbol τ n)⁻¹ * coeff g n) * cgoWave n x
      = coeff g n * cgoWave n x
  rw [← mul_assoc, mul_inv_cancel₀ hp, one_mul]

/-- Суммируемость норм `I kᵢ · coeff`. -/
theorem summable_norm_Ik_mul (v : WA1) (i : Fin 3) :
    Summable fun n => ‖Complex.I * (kVec n i : ℂ) * coeff v n‖ :=
  summable_norm_kVec_mul (weightedSummable_of_wAnti (summable_weight_coeff v)) i

/-- Норма разности двух суммируемых по норме функций суммируема. -/
theorem Summable.sub_norm {F G : Z3 → ℂ} (hF : Summable fun n => ‖F n‖)
    (hG : Summable fun n => ‖G n‖) : Summable fun n => ‖F n - G n‖ :=
  Summable.of_nonneg_of_le (fun _ => norm_nonneg _) (fun _ => norm_sub_le _ _) (hF.add hG)

/-- Умноженное покомпонентное тождество неподвижной точки:
`p_ζ(n) · coeff(R k) n = coeff(f k) n - ∑ i ∑ j I kᵢ(n) · (Aᵢⱼ Rⱼ) n
+ (dA R) n - (M₀ R) n` в коэффициентах `convPerAnti`. -/
theorem cgoSymbol_mul_coeff_drift_solution
    (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖)
    (M₀ : Fin 4 → Fin 4 → Z3 → ℂ)
    (hM₀ : ∀ k j, Summable fun p => wPer p * ‖M₀ k j p‖)
    (τ : ℝ) (hτ : 1 ≤ τ) {R f : WA4}
    (hR : R + driftK A dA M₀ hA hdA hM₀ τ hτ R = TW τ hτ f) (k : Fin 4) (n : Z3) :
    cgoSymbol τ n * coeff (R k) n
      = coeff (f k) n
        - ∑ i, ∑ j, Complex.I * (kVec n i : ℂ)
          * convPerAnti (A i k j) (coeff (R j)) n
        + ∑ i, ∑ j, convPerAnti (dA i k j) (coeff (R j)) n
        - ∑ j, convPerAnti (M₀ k j) (coeff (R j)) n := by
  have h1 : R k + driftK A dA M₀ hA hdA hM₀ τ hτ R k = TW τ hτ f k :=
    congrArg (fun w : WA4 => w k) hR
  have h := congrArg (fun w : WA1 => coeff w n) h1
  simp only [driftK, driftOpWA, TW, Mop, Pi.add_apply, Pi.sub_apply, coeff_add, coeff_sub,
    coeff_sum, Finset.sum_apply, coeff_cgoDivGradOpWA, coeff_cgoInvWA, cgoDivGradMul,
    div_eq_mul_inv, convWA, coeff_toWA1] at h
  have hp := cgoSymbol_ne_zero τ hτ n
  have hmul := congrArg (fun z => cgoSymbol τ n * z) h
  have hpk : ∀ (i : Fin 3) (j : Fin 4),
      cgoSymbol τ n * ((Complex.I * (kVec n i : ℂ) * (cgoSymbol τ n)⁻¹)
        * convPerAnti (A i k j) (coeff (R j)) n)
      = Complex.I * (kVec n i : ℂ) * convPerAnti (A i k j) (coeff (R j)) n := by
    intro i j
    calc cgoSymbol τ n * ((Complex.I * (kVec n i : ℂ) * (cgoSymbol τ n)⁻¹)
          * convPerAnti (A i k j) (coeff (R j)) n)
        = (cgoSymbol τ n * (cgoSymbol τ n)⁻¹)
            * (Complex.I * (kVec n i : ℂ)
              * convPerAnti (A i k j) (coeff (R j)) n) := by ring
      _ = Complex.I * (kVec n i : ℂ) * convPerAnti (A i k j) (coeff (R j)) n := by
          rw [mul_inv_cancel₀ hp, one_mul]
  have hY : ∀ (i : Fin 3) (j : Fin 4), cgoSymbol τ n
      * ((cgoSymbol τ n)⁻¹ * convPerAnti (dA i k j) (coeff (R j)) n)
      = convPerAnti (dA i k j) (coeff (R j)) n := by
    intro i j
    rw [← mul_assoc, mul_inv_cancel₀ hp, one_mul]
  have hZ : ∀ j : Fin 4, cgoSymbol τ n
      * ((cgoSymbol τ n)⁻¹ * convPerAnti (M₀ k j) (coeff (R j)) n)
      = convPerAnti (M₀ k j) (coeff (R j)) n := by
    intro j
    rw [← mul_assoc, mul_inv_cancel₀ hp, one_mul]
  have hF : cgoSymbol τ n * ((cgoSymbol τ n)⁻¹ * coeff (f k) n) = coeff (f k) n := by
    rw [← mul_assoc, mul_inv_cancel₀ hp, one_mul]
  simp only [mul_add, mul_sub, Finset.mul_sum, hpk, hY, hZ, hF] at hmul
  linear_combination hmul

/-- Суммируемость норм `I kᵢ · (B R)`. -/
theorem summable_norm_Ik_mul_conv (B : Z3 → ℂ) (hB : Summable fun p => wPer p * ‖B p‖)
    (R : WA1) (i : Fin 3) :
    Summable fun n => ‖Complex.I * (kVec n i : ℂ) * convPerAnti B (coeff R) n‖ := by
  have hw : Summable fun n => wAnti n * ‖convPerAnti B (coeff R) n‖ :=
    (summable_weight_conv B hB (coeff R) (summable_weight_coeff R)).1
  refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => ?_) hw
  have hk : (1 + kSq n) ≤ wAnti n := by
    rw [wAnti]
    nlinarith [kSq_nonneg n]
  calc ‖Complex.I * (kVec n i : ℂ) * convPerAnti B (coeff R) n‖
      = ‖convPerAnti B (coeff R) n‖ * |kVec n i| := by
        rw [mul_comm, norm_mul, norm_mul, Complex.norm_I, one_mul, Complex.norm_real,
          Real.norm_eq_abs]
    _ ≤ ‖convPerAnti B (coeff R) n‖ * (1 + kSq n) := by
        gcongr
        exact abs_kVec_le_one_add_kSq n i
    _ ≤ ‖convPerAnti B (coeff R) n‖ * wAnti n := by
        gcongr
    _ = wAnti n * ‖convPerAnti B (coeff R) n‖ := by rw [mul_comm]

/-- Тождество для пары: `∑ I kᵢ (B R) = ∂ᵢ (B·R)`. -/
theorem evalCGOSeries_Ik_mul_conv (B : Z3 → ℂ) (hB : Summable fun p => wPer p * ‖B p‖)
    (R : WA1) (i : Fin 3) (x : X) :
    evalCGOSeries (fun n => Complex.I * (kVec n i : ℂ) * convPerAnti B (coeff R) n) x
      = partialC i (fun y => evalPerSeries B y * evalCGOSeries (coeff R) y) x := by
  have h1 : evalCGOSeries (fun n => Complex.I * (kVec n i : ℂ) * convPerAnti B (coeff R) n) x
      = partialC i (evalCGOSeries (convPerAnti B (coeff R))) x := by
    have hv := evalCGOSeries_IkMul (toWA1 (convPerAnti B (coeff R))
      (summable_weight_conv B hB (coeff R) (summable_weight_coeff R)).1) i x
    rwa [coeff_toWA1] at hv
  rw [h1]
  congr 1
  funext y
  exact evalCGOSeries_convPerAnti B hB (coeff R) (summable_weight_coeff R) y

/-- Ряд дрейфовой части через `partialC` от произведений. -/
theorem evalCGOSeries_driftOp (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (R : WA4) (k : Fin 4) (x : X) :
    evalCGOSeries (fun n => ∑ i, ∑ j, Complex.I * (kVec n i : ℂ)
        * convPerAnti (A i k j) (coeff (R j)) n) x
      = ∑ i, ∑ j, partialC i (fun y => evalPerSeries (A i k j) y
          * evalCGOSeries (coeff (R j)) y) x := by
  rw [show (fun n => ∑ i, ∑ j, Complex.I * (kVec n i : ℂ)
        * convPerAnti (A i k j) (coeff (R j)) n)
      = ∑ i, fun n => ∑ j, Complex.I * (kVec n i : ℂ)
          * convPerAnti (A i k j) (coeff (R j)) n from by
    funext n
    rw [Finset.sum_apply]]
  rw [evalCGOSeries_finsetSum]
  · refine Finset.sum_congr rfl fun i _ => ?_
    rw [show (fun n => ∑ j, Complex.I * (kVec n i : ℂ)
          * convPerAnti (A i k j) (coeff (R j)) n)
        = ∑ j, fun n => Complex.I * (kVec n i : ℂ)
            * convPerAnti (A i k j) (coeff (R j)) n from by
      funext n
      rw [Finset.sum_apply]]
    rw [evalCGOSeries_finsetSum]
    · exact Finset.sum_congr rfl fun j _ =>
        evalCGOSeries_Ik_mul_conv (A i k j) (hA i k j) (R j) i x
    · intro j _
      exact summable_norm_Ik_mul_conv (A i k j) (hA i k j) (R j) i
  · intro i _
    refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => norm_sum_le _ _) ?_
    exact summable_finset_sum Finset.univ fun j _ =>
      summable_norm_Ik_mul_conv (A i k j) (hA i k j) (R j) i

/-- Ряд второй части дрейфа. -/
theorem evalCGOSeries_dA_mat (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖) (R : WA4) (x : X) :
    evalCGOSeries (fun n => ∑ i, ∑ j, convPerAnti (dA i k j) (coeff (R j)) n) x
      = ∑ i, ∑ j, evalPerSeries (dA i k j) x * evalCGOSeries (coeff (R j)) x := by
  rw [show (fun n => ∑ i, ∑ j, convPerAnti (dA i k j) (coeff (R j)) n)
      = ∑ i, fun n => ∑ j, convPerAnti (dA i k j) (coeff (R j)) n from by
    funext n
    rw [Finset.sum_apply]]
  rw [evalCGOSeries_finsetSum]
  · refine Finset.sum_congr rfl fun i _ => ?_
    rw [show (fun n => ∑ j, convPerAnti (dA i k j) (coeff (R j)) n)
        = ∑ j, fun n => convPerAnti (dA i k j) (coeff (R j)) n from by
      funext n
      rw [Finset.sum_apply]]
    rw [evalCGOSeries_finsetSum]
    · exact Finset.sum_congr rfl fun j _ =>
        evalCGOSeries_convPerAnti (dA i k j) (hdA i k j) (coeff (R j))
          (summable_weight_coeff _) x
    · intro j _
      exact summable_norm_of_weight
        (summable_weight_conv (dA i k j) (hdA i k j) (coeff (R j))
          (summable_weight_coeff _)).1
  · intro i _
    refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => norm_sum_le _ _) ?_
    exact summable_finset_sum Finset.univ fun j _ =>
      summable_norm_convPerAnti (dA i k j) (hdA i k j) (coeff (R j))
        (summable_weight_coeff _)

/-- Ряд потенциальной части. -/
theorem evalCGOSeries_M0_mat (M₀ : Fin 4 → Fin 4 → Z3 → ℂ)
    (hM₀ : ∀ k j, Summable fun p => wPer p * ‖M₀ k j p‖) (R : WA4) (k : Fin 4) (x : X) :
    evalCGOSeries (fun n => ∑ j, convPerAnti (M₀ k j) (coeff (R j)) n) x
      = ∑ j, evalPerSeries (M₀ k j) x * evalCGOSeries (coeff (R j)) x := by
  rw [show (fun n => ∑ j, convPerAnti (M₀ k j) (coeff (R j)) n)
      = ∑ j, fun n => convPerAnti (M₀ k j) (coeff (R j)) n from by
    funext n
    rw [Finset.sum_apply]]
  rw [evalCGOSeries_finsetSum]
  · exact Finset.sum_congr rfl fun j _ =>
      evalCGOSeries_convPerAnti (M₀ k j) (hM₀ k j) (coeff (R j))
        (summable_weight_coeff _) x
  · intro j _
    exact summable_norm_of_weight
      (summable_weight_conv (M₀ k j) (hM₀ k j) (coeff (R j))
        (summable_weight_coeff _)).1

/-- Правило произведения в сумме по дрейфу. -/
theorem sum_partialC_evalPerSeries_mul
    (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hderiv : ∀ i k j (x : X),
      partialC i (evalPerSeries (A i k j)) x = evalPerSeries (dA i k j) x)
    (R : WA4) (k : Fin 4) (x : X) :
    ∑ i, ∑ j, partialC i (fun y => evalPerSeries (A i k j) y
          * evalCGOSeries (coeff (R j)) y) x
      = ∑ i, ∑ j, evalPerSeries (A i k j) x
          * partialC i (evalCGOSeries (coeff (R j))) x
        + ∑ i, ∑ j, evalPerSeries (dA i k j) x * evalCGOSeries (coeff (R j)) x := by
  have hprod : ∀ i j, partialC i (fun y => evalPerSeries (A i k j) y
        * evalCGOSeries (coeff (R j)) y) x
      = evalPerSeries (A i k j) x * partialC i (evalCGOSeries (coeff (R j))) x
        + evalPerSeries (dA i k j) x * evalCGOSeries (coeff (R j)) x := by
    intro i j
    rw [partialC_mul_shift i (differentiableAt_evalPerSeries (hA i k j) x)
      (evalCGOSeries_hasFDerivAt
        (weightedSummable_of_wAnti (summable_weight_coeff (R j))) x).differentiableAt,
      hderiv i k j x]
    ring
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => hprod i j

/-- `(Δ + 2ζ·∇) R_k` через три части дрейфа. -/
theorem laplaceC_add_grad_drift_solution
    (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖)
    (M₀ : Fin 4 → Fin 4 → Z3 → ℂ)
    (hM₀ : ∀ k j, Summable fun p => wPer p * ‖M₀ k j p‖)
    (τ : ℝ) (hτ : 1 ≤ τ) {R f : WA4}
    (hR : R + driftK A dA M₀ hA hdA hM₀ τ hτ R = TW τ hτ f) (k : Fin 4) (x : X) :
    laplaceC (evalCGOSeries (coeff (R k))) x
      + 2 * ∑ m, zetaCGO τ m * partialC m (evalCGOSeries (coeff (R k))) x
      = evalCGOSeries (coeff (f k)) x
        - evalCGOSeries (fun n => ∑ i, ∑ j, Complex.I * (kVec n i : ℂ)
            * convPerAnti (A i k j) (coeff (R j)) n) x
        + evalCGOSeries (fun n => ∑ i, ∑ j,
            convPerAnti (dA i k j) (coeff (R j)) n) x
        - evalCGOSeries (fun n => ∑ j, convPerAnti (M₀ k j) (coeff (R j)) n) x := by
  have hW : WeightedSummable (coeff (R k)) :=
    weightedSummable_of_wAnti (summable_weight_coeff (R k))
  rw [laplaceC_add_grad_evalCGOSeries τ hW x]
  have hcoef : ∀ n, cgoSymbol τ n * coeff (R k) n
      = coeff (f k) n
        - ∑ i, ∑ j, Complex.I * (kVec n i : ℂ)
          * convPerAnti (A i k j) (coeff (R j)) n
        + ∑ i, ∑ j, convPerAnti (dA i k j) (coeff (R j)) n
        - ∑ j, convPerAnti (M₀ k j) (coeff (R j)) n :=
    cgoSymbol_mul_coeff_drift_solution A hA dA hdA M₀ hM₀ τ hτ hR k
  have hsumA : Summable fun n => ‖∑ i, ∑ j, Complex.I * (kVec n i : ℂ)
      * convPerAnti (A i k j) (coeff (R j)) n‖ := by
    refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => norm_sum_le _ _) ?_
    refine summable_finset_sum Finset.univ fun i _ => ?_
    refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => norm_sum_le _ _) ?_
    exact summable_finset_sum Finset.univ fun j _ =>
      summable_norm_Ik_mul_conv (A i k j) (hA i k j) (R j) i
  have hsumD : Summable fun n => ‖∑ i, ∑ j,
      convPerAnti (dA i k j) (coeff (R j)) n‖ := by
    refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => norm_sum_le _ _) ?_
    refine summable_finset_sum Finset.univ fun i _ => ?_
    refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => norm_sum_le _ _) ?_
    exact summable_finset_sum Finset.univ fun j _ =>
      summable_norm_convPerAnti (dA i k j) (hdA i k j) (coeff (R j))
        (summable_weight_coeff _)
  have hsumM : Summable fun n => ‖∑ j, convPerAnti (M₀ k j) (coeff (R j)) n‖ := by
    refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => norm_sum_le _ _) ?_
    exact summable_finset_sum Finset.univ fun j _ =>
      summable_norm_convPerAnti (M₀ k j) (hM₀ k j) (coeff (R j)) (summable_weight_coeff _)
  have hcoef' : (fun n => cgoSymbol τ n * coeff (R k) n)
      = ((fun n => coeff (f k) n)
          - (fun n => ∑ i, ∑ j, Complex.I * (kVec n i : ℂ)
              * convPerAnti (A i k j) (coeff (R j)) n))
        + ((fun n => ∑ i, ∑ j, convPerAnti (dA i k j) (coeff (R j)) n)
          - (fun n => ∑ j, convPerAnti (M₀ k j) (coeff (R j)) n)) := by
    funext n
    have := hcoef n
    simp only [Pi.add_apply, Pi.sub_apply]
    linear_combination this
  rw [hcoef']
  rw [evalCGOSeries_add (a := (fun n => coeff (f k) n)
        - (fun n => ∑ i, ∑ j, Complex.I * (kVec n i : ℂ)
            * convPerAnti (A i k j) (coeff (R j)) n))
      (b := (fun n => ∑ i, ∑ j, convPerAnti (dA i k j) (coeff (R j)) n)
        - (fun n => ∑ j, convPerAnti (M₀ k j) (coeff (R j)) n))
      (Summable.sub_norm (summable_coeff _) hsumA)
      (Summable.sub_norm hsumD hsumM) x,
    evalCGOSeries_sub (a := fun n => coeff (f k) n)
      (b := fun n => ∑ i, ∑ j, Complex.I * (kVec n i : ℂ)
          * convPerAnti (A i k j) (coeff (R j)) n) (summable_coeff _) hsumA x,
    evalCGOSeries_sub (a := fun n => ∑ i, ∑ j,
        convPerAnti (dA i k j) (coeff (R j)) n)
      (b := fun n => ∑ j, convPerAnti (M₀ k j) (coeff (R j)) n) hsumD hsumM x]
  ring

/-- **Главная теорема.** Для гладкого периодического дрейфа `A` с производной
`dA = ∂ᵢ A`, потенциала нулевого порядка `M₀` и
`τ ≥ max 1 (4 (C_dA + C_M₀) + 1)` при `4 C_A ≤ 1/4` существует единственный
`C²`-остаток `R`, поточечно решающий `(Δ + 2 ζ·∇ + A·∇ + M₀) R = F`
с оценкой `‖R k x‖ ≤ (4/τ) ‖f‖_W`. -/
theorem cgo_weighted_matrix4_drift_c2_solution
    (A : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hA : ∀ i k j, Summable fun p => wPer p * ‖A i k j p‖)
    (dA : Fin 3 → Fin 4 → Fin 4 → Z3 → ℂ)
    (hdA : ∀ i k j, Summable fun p => wPer p * ‖dA i k j p‖)
    (hderiv : ∀ i k j (x : X),
      partialC i (evalPerSeries (A i k j)) x = evalPerSeries (dA i k j) x)
    (M₀ : Fin 4 → Fin 4 → Z3 → ℂ)
    (hM₀ : ∀ k j, Summable fun p => wPer p * ‖M₀ k j p‖)
    (τ : ℝ) (hτ : max 1 (4 * (coefSum3 dA + coefSum M₀) + 1) ≤ τ)
    (hAsmall : 4 * coefSum3 A ≤ 1 / 4)
    (f : WA4) :
    ∃! R : WA4,
      (R + driftK A dA M₀ hA hdA hM₀ τ (le_trans (le_max_left _ _) hτ) R
        = TW τ (le_trans (le_max_left _ _) hτ) f) ∧
      ‖R‖ ≤ (4 / τ) * ‖f‖ ∧
      (∀ k, WeightedSummable (coeff (R k))) ∧
      (∀ k, ContDiff ℝ 2 (evalCGOSeries (coeff (R k)))) ∧
      (∀ k (x : X), laplaceC (evalCGOSeries (coeff (R k))) x
        + 2 * ∑ m, zetaCGO τ m * partialC m (evalCGOSeries (coeff (R k))) x
        + ∑ i, ∑ j, evalPerSeries (A i k j) x
            * partialC i (evalCGOSeries (coeff (R j))) x
        + ∑ j, evalPerSeries (M₀ k j) x * evalCGOSeries (coeff (R j)) x
        = evalCGOSeries (coeff (f k)) x) ∧
      (∀ k (x : X), ‖evalCGOSeries (coeff (R k)) x‖ ≤ (4 / τ) * ‖f‖) := by
  have hτ1 : 1 ≤ τ := le_trans (le_max_left _ _) hτ
  have hτbig : 4 * (coefSum3 dA + coefSum M₀) + 1 ≤ τ := le_trans (le_max_right _ _) hτ
  obtain ⟨R, hR, huniq⟩ := drift_fixed_point A hA dA hdA M₀ hM₀ τ hτ1 hAsmall hτbig f
  have hRnorm : ‖R‖ ≤ (4 / τ) * ‖f‖ :=
    drift_solution_norm A hA dA hdA M₀ hM₀ τ hτ1 hAsmall hτbig f hR
  refine ⟨R, ⟨hR, hRnorm, fun k => weightedSummable_of_wAnti (summable_weight_coeff (R k)),
    fun k => evalCGOSeries_contDiff_two
      (weightedSummable_of_wAnti (summable_weight_coeff (R k))), fun k x => ?_,
    fun k x => ?_⟩, fun R' hR' => huniq R' hR'.1⟩
  · have hL := laplaceC_add_grad_drift_solution A hA dA hdA M₀ hM₀ τ hτ1 hR k x
    rw [hL]
    rw [evalCGOSeries_driftOp A hA R k x]
    rw [evalCGOSeries_dA_mat dA hdA R x]
    rw [evalCGOSeries_M0_mat M₀ hM₀ R k x]
    have hpr := sum_partialC_evalPerSeries_mul A hA dA hderiv R k x
    rw [hpr]
    ring
  · calc ‖evalCGOSeries (coeff (R k)) x‖
        ≤ ∑' n, ‖coeff (R k) n‖ := norm_evalCGOSeries_le (summable_coeff (R k)) x
      _ ≤ ‖R k‖ := tsum_norm_coeff_le (R k)
      _ ≤ ‖R‖ := norm_le_pi_norm R k
      _ ≤ (4 / τ) * ‖f‖ := hRnorm

end

end Tev.L01.Continuum.Calderon
