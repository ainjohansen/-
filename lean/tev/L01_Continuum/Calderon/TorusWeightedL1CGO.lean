import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.TorusCGOInvertibility
import tev.L01_Continuum.Calderon.TorusFourierBridge
import tev.L01_Continuum.Calderon.TorusMatrix4CGOSolver

/-!
# Фаза C.4g: взвешенные ℓ¹-пространства и `C²`-решение матричной CGO-задачи

Здесь строится банахов модуль взвешенных коэффициентов, в котором ряд Неймана для
4-компонентного CGO-остатка сходится прямо, без теорем вложения Соболева.

* `pVec`, `wPer`, `wAnti` — периодический и антипериодический веса
  `4 (1 + ∑ xᵢ²)²` и мультипликативное неравенство
  `wAnti (p + n) ≤ wPer p * wAnti n`;
* `WA1 := ℓ¹(ℤ³, ℂ)` с масштабированными коэффициентами `coeff u n = wAnti n⁻¹ * u n`
  (весовая норма `∑ wAnti n ‖c n‖` совпадает с нормой в `ℓ¹`);
* `convPerAnti` — свёртка периодических и антипериодических коэффициентов с оценкой
  нормы `‖m * u‖ ≤ (∑ wPer p ‖m p‖) ‖u‖` и точным поточечным равенством
  `evalCGOSeries (m * u) x = evalPerSeries m x * evalCGOSeries u x`;
* `cgoInvWA` — умножение на обратный CGO-символ с оценкой нормы `τ⁻¹`;
* главная теорема `cgo_weighted_matrix4_c2_solution`: для гладкой периодической
  матрицы `M` и `τ ≥ max 1 (2 C_M + 1)` существует и единственно `r` в банаховом
  модуле с `r + T_ζ(M r) = T_ζ(f)`, и соответствующая функция `R k x` класса `C²`
  поточечно удовлетворяет уравнению `(Δ + 2 ζ·∇ + M) R = F` на всём `ℝ³` с
  равномерной оценкой `‖R k x‖ ≤ (2/τ) ‖f‖`.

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
set_option maxHeartbeats 4000000

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set
open Tev.L01.ElasticityBoundary
open scoped BigOperators ENNReal

-- ============================================================================
-- Шаг 1: веса и мультипликативное неравенство
-- ============================================================================

/-- Периодический волновой вектор как функция `Fin 3 → ℝ`. -/
def pVec (p : Z3) : Fin 3 → ℝ :=
  @Fin.cases 2 (fun _ => ℝ) (p.1 : ℝ)
    (@Fin.cases 1 (fun _ => ℝ) (p.2.1 : ℝ) (fun _ => (p.2.2 : ℝ)))

@[simp] theorem pVec_zero (p : Z3) : pVec p 0 = (p.1 : ℝ) := rfl
@[simp] theorem pVec_one (p : Z3) : pVec p 1 = (p.2.1 : ℝ) := rfl
@[simp] theorem pVec_two (p : Z3) : pVec p 2 = (p.2.2 : ℝ) := rfl

/-- Покоординатное сложение: `p + k` в `pVec`-`kVec`-обозначениях. -/
theorem pVec_add_kVec (p n : Z3) (i : Fin 3) :
    pVec p i + kVec n i = kVec (p.1 + n.1, p.2.1 + n.2.1, p.2.2 + n.2.2) i := by
  fin_cases i
  · simp; ring
  · simp
  · simp

/-- Периодический вес `4 (1 + ‖p‖²)²`. -/
def wPer (p : Z3) : ℝ := 4 * (1 + ∑ i, pVec p i ^ 2) ^ 2

/-- Антипериодический вес `4 (1 + ‖k(n)‖²)²`. -/
def wAnti (n : Z3) : ℝ := 4 * (1 + kSq n) ^ 2

theorem wPer_pos (p : Z3) : 0 < wPer p := by
  unfold wPer
  have h : (0 : ℝ) ≤ ∑ i, pVec p i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  nlinarith [sq_nonneg (1 + ∑ i, pVec p i ^ 2)]

theorem wPer_nonneg (p : Z3) : 0 ≤ wPer p := (wPer_pos p).le

theorem wAnti_pos (n : Z3) : 0 < wAnti n := by
  unfold wAnti
  have h : (0 : ℝ) ≤ kSq n := kSq_nonneg n
  nlinarith [sq_nonneg (1 + kSq n)]

theorem wAnti_nonneg (n : Z3) : 0 ≤ wAnti n := (wAnti_pos n).le

theorem one_le_wPer (p : Z3) : 1 ≤ wPer p := by
  have h := wPer_pos p
  have h4 : (4 : ℝ) ≤ wPer p := by
    unfold wPer
    have h1 : (1 : ℝ) ≤ (1 + ∑ i, pVec p i ^ 2) ^ 2 := by
      have h0 : (0 : ℝ) ≤ ∑ i, pVec p i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
      nlinarith
    linarith
  linarith

theorem one_le_wAnti (n : Z3) : 1 ≤ wAnti n := by
  have h4 : (4 : ℝ) ≤ wAnti n := by
    unfold wAnti
    have h1 : (1 : ℝ) ≤ (1 + kSq n) ^ 2 := by
      have h0 : (0 : ℝ) ≤ kSq n := kSq_nonneg n
      nlinarith
    linarith
  linarith

/-- Мультипликативное неравенство весов: `wAnti (p + n) ≤ wPer p * wAnti n`. -/
theorem wAnti_add_le_wPer_mul_wAnti (p n : Z3) :
    wAnti (p.1 + n.1, p.2.1 + n.2.1, p.2.2 + n.2.2) ≤ wPer p * wAnti n := by
  have hA : (0 : ℝ) ≤ ∑ i, pVec p i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hB : (0 : ℝ) ≤ kSq n := kSq_nonneg n
  have hS : kSq (p.1 + n.1, p.2.1 + n.2.1, p.2.2 + n.2.2)
      = ∑ i, (pVec p i + kVec n i) ^ 2 := by
    unfold kSq
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← pVec_add_kVec p n i]
  have hle : ∑ i, (pVec p i + kVec n i) ^ 2 ≤ 2 * (∑ i, pVec p i ^ 2) + 2 * kSq n := by
    have hk : ∑ i : Fin 3, kVec n i ^ 2 = kSq n := rfl
    calc ∑ i, (pVec p i + kVec n i) ^ 2
        ≤ ∑ i, (2 * pVec p i ^ 2 + 2 * kVec n i ^ 2) := by
          refine Finset.sum_le_sum fun i _ => ?_
          nlinarith [sq_nonneg (pVec p i - kVec n i)]
      _ = 2 * (∑ i, pVec p i ^ 2) + 2 * kSq n := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hk]
  calc wAnti (p.1 + n.1, p.2.1 + n.2.1, p.2.2 + n.2.2)
      = 4 * (1 + ∑ i, (pVec p i + kVec n i) ^ 2) ^ 2 := by rw [wAnti, hS]
    _ ≤ 4 * (2 * (1 + ∑ i, pVec p i ^ 2) * (1 + kSq n)) ^ 2 := by
        gcongr
        have : 1 + ∑ i, (pVec p i + kVec n i) ^ 2
            ≤ 1 + (2 * (∑ i, pVec p i ^ 2) + 2 * kSq n) := by linarith
        have h2 : 1 + (2 * (∑ i, pVec p i ^ 2) + 2 * kSq n)
            ≤ 2 * (1 + ∑ i, pVec p i ^ 2) * (1 + kSq n) := by
          nlinarith [mul_nonneg hA hB]
        linarith
    _ = wPer p * wAnti n := by
        rw [wPer, wAnti]
        ring

-- ============================================================================
-- Шаг 2: взвешенное ℓ¹-пространство как `ℓ¹` в масштабированных координатах
-- ============================================================================

/-- Весовое `ℓ¹`-пространство; элемент `u` отвечает коэффициентам `coeff u`. -/
abbrev WA1 := lp (fun _ : Z3 => ℂ) 1

/-- Норма в `ℓ¹` равна сумме модулей коэффициентов. -/
theorem norm_WA1_eq_tsum (u : WA1) : ‖u‖ = ∑' n, ‖u n‖ := by
  have hp : 0 < ((1 : ℝ≥0∞)).toReal := by simp
  rw [lp.norm_eq_tsum_rpow hp]
  simp

/-- Весовая норма коэффициентов: `∑ wAnti n ‖c n‖`. -/
def normWeight (c : Z3 → ℂ) : ℝ := ∑' n, wAnti n * ‖c n‖

/-- Настоящие (немасштабированные) коэффициенты элемента `WA1`. -/
def coeff (u : WA1) : Z3 → ℂ := fun n => (wAnti n)⁻¹ * u n

theorem coeff_apply (u : WA1) (n : Z3) : coeff u n = (wAnti n)⁻¹ * u n := rfl

/-- Масштабирование возвращает исходный элемент `ℓ¹`. -/
theorem wAnti_mul_coeff (u : WA1) (n : Z3) : wAnti n * coeff u n = u n := by
  rw [coeff_apply, ← mul_assoc, ← Complex.ofReal_mul, mul_inv_cancel₀ (wAnti_pos n).ne',
    Complex.ofReal_one, one_mul]

/-- Упаковка коэффициентов с конечной весовой нормой в `WA1`. -/
def toWA1 (c : Z3 → ℂ) (hc : Summable fun n => wAnti n * ‖c n‖) : WA1 where
  val := fun n => wAnti n * c n
  property := by
    apply memℓp_gen
    simpa only [ENNReal.toReal_one, Real.rpow_one, norm_mul, Complex.norm_real,
      Real.norm_eq_abs, abs_of_nonneg (wAnti_nonneg _)] using hc

theorem coeff_toWA1 (c : Z3 → ℂ) (hc : Summable fun n => wAnti n * ‖c n‖) :
    coeff (toWA1 c hc) = c := by
  funext n
  rw [coeff_apply]
  change ↑((wAnti n)⁻¹) * (↑(wAnti n) * c n) = c n
  rw [← mul_assoc, ← Complex.ofReal_mul, inv_mul_cancel₀ (wAnti_pos n).ne',
    Complex.ofReal_one, one_mul]

/-- Масштабированные коэффициенты элемента `ℓ¹` суммируемы с весом. -/
theorem summable_weight_coeff (u : WA1) : Summable fun n => wAnti n * ‖coeff u n‖ := by
  have h : (fun n => wAnti n * ‖coeff u n‖) = fun n => ‖u n‖ := by
    funext n
    rw [coeff_apply, norm_mul, Complex.norm_real, Real.norm_eq_abs,
      abs_of_nonneg (inv_nonneg.mpr (wAnti_nonneg n)), ← mul_assoc,
      mul_inv_cancel₀ (wAnti_pos n).ne', one_mul]
  rw [h]
  simpa using (lp.memℓp u).summable (by norm_num : (0 : ℝ) < ((1 : ℝ≥0∞)).toReal)

/-- Весовая норма коэффициентов совпадает с нормой в `ℓ¹`. -/
theorem normWeight_coeff (u : WA1) : normWeight (coeff u) = ‖u‖ := by
  rw [normWeight, norm_WA1_eq_tsum]
  refine tsum_congr fun n => ?_
  rw [coeff_apply, norm_mul, Complex.norm_real, Real.norm_eq_abs,
    abs_of_nonneg (inv_nonneg.mpr (wAnti_nonneg n)), ← mul_assoc,
    mul_inv_cancel₀ (wAnti_pos n).ne', one_mul]

theorem toWA1_coeff (u : WA1) :
    toWA1 (coeff u) (summable_weight_coeff u) = u := by
  apply lp.ext
  funext n
  exact wAnti_mul_coeff u n

/-- Немасштабированные коэффициенты элемента `ℓ¹` суммируемы. -/
theorem summable_coeff (u : WA1) : Summable fun n => ‖coeff u n‖ := by
  refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => ?_)
    (summable_weight_coeff u)
  nth_rewrite 1 [← one_mul ‖coeff u n‖]
  exact mul_le_mul_of_nonneg_right (one_le_wAnti n) (norm_nonneg _)

/-- Сумма модулей коэффициентов не превосходит нормы в `ℓ¹`. -/
theorem tsum_norm_coeff_le (u : WA1) : ∑' n, ‖coeff u n‖ ≤ ‖u‖ := by
  rw [← normWeight_coeff u]
  exact (summable_coeff u).tsum_le_tsum (fun n => by
    nth_rewrite 1 [← one_mul ‖coeff u n‖]
    exact mul_le_mul_of_nonneg_right (one_le_wAnti n) (norm_nonneg _))
    (summable_weight_coeff u)

/-- `coeff` как линейное отображение. -/
def coeffLin : WA1 →ₗ[ℂ] (Z3 → ℂ) where
  toFun := coeff
  map_add' u v := by
    funext n
    simp only [coeff, Pi.add_apply, lp.coeFn_add]
    ring
  map_smul' c u := by
    funext n
    simp only [coeff, Pi.smul_apply, lp.coeFn_smul, RingHom.id_apply, smul_eq_mul]
    ring

-- ============================================================================
-- Шаг 3: свёртка периодических и антипериодических коэффициентов
-- ============================================================================

/-- Свёртка коэффициентов: `(m * c) n = ∑ p, m p * c (n - p)`. -/
def convPerAnti (m : Z3 → ℂ) (c : Z3 → ℂ) : Z3 → ℂ := fun n => ∑' p, m p * c (n - p)

/-- При `a b ≥ 0` внутренняя сумма свёртки суммируема. -/
theorem summable_inner_reals {a b : Z3 → ℝ} (ha : Summable a) (hb : Summable b)
    (ha0 : ∀ p, 0 ≤ a p) (hb0 : ∀ q, 0 ≤ b q) (n : Z3) :
    Summable fun p => a p * b (n - p) := by
  refine Summable.of_nonneg_of_le (fun p => mul_nonneg (ha0 p) (hb0 _)) (fun p => ?_)
    (ha.mul_right (∑' q, b q))
  exact mul_le_mul_of_nonneg_left (by
    simpa using hb.sum_le_tsum {n - p} fun q _ => hb0 q) (ha0 p)

/-- Свёртка неотрицательных суммируемых последовательностей суммируема, и её сумма
не превосходит произведения сумм. -/
theorem summable_convolution_le {a b : Z3 → ℝ} (ha : Summable a) (hb : Summable b)
    (ha0 : ∀ p, 0 ≤ a p) (hb0 : ∀ q, 0 ≤ b q) :
    (Summable fun n => ∑' p, a p * b (n - p)) ∧
      (∑' n, ∑' p, a p * b (n - p)) ≤ (∑' p, a p) * (∑' q, b q) := by
  have hinner : ∀ n, Summable fun p => a p * b (n - p) :=
    fun n => summable_inner_reals ha hb ha0 hb0 n
  have hnonneg : ∀ n, 0 ≤ ∑' p, a p * b (n - p) :=
    fun n => tsum_nonneg fun p => mul_nonneg (ha0 p) (hb0 _)
  have hbound : ∀ s : Finset Z3,
      ∑ n ∈ s, (∑' p, a p * b (n - p)) ≤ (∑' p, a p) * (∑' q, b q) := by
    intro s
    rw [← Summable.tsum_finsetSum (fun n _ => hinner n)]
    have h1 : ∀ p, ∑ n ∈ s, a p * b (n - p) = a p * ∑ n ∈ s, b (n - p) := by
      intro p
      rw [Finset.mul_sum]
    simp only [h1]
    have hstep : ∀ p, a p * ∑ n ∈ s, b (n - p) ≤ a p * (∑' q, b q) := by
      intro p
      refine mul_le_mul_of_nonneg_left ?_ (ha0 p)
      rw [← Finset.sum_image]
      · exact hb.sum_le_tsum _ fun q _ => hb0 q
      · intro x _ y _ hxy
        simp only at hxy
        rw [sub_eq_add_neg] at hxy
        exact add_right_cancel hxy
    calc ∑' p, a p * ∑ n ∈ s, b (n - p)
        ≤ ∑' p, a p * (∑' q, b q) := by
          refine (Summable.of_nonneg_of_le
            (fun p => mul_nonneg (ha0 p) (Finset.sum_nonneg fun n _ => hb0 _))
            hstep (ha.mul_right _)).tsum_le_tsum hstep (ha.mul_right _)
      _ = (∑' p, a p) * (∑' q, b q) := tsum_mul_right
  exact ⟨summable_of_sum_le hnonneg hbound, Real.tsum_le_of_sum_le hnonneg hbound⟩

/-- Мультипликативное неравенство весов вдоль свёртки: `wAnti n ≤ wPer p * wAnti (n - p)`. -/
theorem wAnti_le_wPer_mul_wAnti_sub (p n : Z3) :
    wAnti n ≤ wPer p * wAnti (n - p) := by
  have h := wAnti_add_le_wPer_mul_wAnti p (n - p)
  have hpn : p + (n - p) = n := by abel
  calc wAnti n = wAnti (p + (n - p)) := by rw [hpn]
    _ ≤ wPer p * wAnti (n - p) := h

/-- Внутренняя свёртка `m * c` суммируема при весовых условиях. -/
theorem summable_inner_conv (m : Z3 → ℂ) (hm : Summable fun p => wPer p * ‖m p‖)
    (c : Z3 → ℂ) (hc : Summable fun n => wAnti n * ‖c n‖) (n : Z3) :
    Summable fun p => m p * c (n - p) := by
  have hW0 : 0 ≤ ∑' q, wAnti q * ‖c q‖ :=
    tsum_nonneg fun q => mul_nonneg (wAnti_nonneg q) (norm_nonneg _)
  have hWle : ∀ q, wAnti q * ‖c q‖ ≤ ∑' q, wAnti q * ‖c q‖ := fun q => by
    simpa using hc.sum_le_tsum {q} fun q' _ => mul_nonneg (wAnti_nonneg q') (norm_nonneg _)
  refine Summable.of_norm_bounded (hm.mul_right (∑' q, wAnti q * ‖c q‖)) (fun p => ?_)
  have h2 : ‖c (n - p)‖ ≤ wAnti (n - p) * ‖c (n - p)‖ := by
    nth_rewrite 1 [← one_mul ‖c (n - p)‖]
    exact mul_le_mul_of_nonneg_right (one_le_wAnti _) (norm_nonneg _)
  have h1 : ‖m p‖ ≤ wPer p * ‖m p‖ := by
    nth_rewrite 1 [← one_mul ‖m p‖]
    exact mul_le_mul_of_nonneg_right (one_le_wPer p) (norm_nonneg _)
  rw [norm_mul]
  calc ‖m p‖ * ‖c (n - p)‖
      ≤ (wPer p * ‖m p‖) * (wAnti (n - p) * ‖c (n - p)‖) :=
        mul_le_mul h1 h2 (norm_nonneg _) (mul_nonneg (wPer_nonneg p) (norm_nonneg _))
    _ ≤ (wPer p * ‖m p‖) * ∑' q, wAnti q * ‖c q‖ :=
        mul_le_mul_of_nonneg_left (hWle _) (mul_nonneg (wPer_nonneg p) (norm_nonneg _))

/-- Весовая оценка свёртки: `∑ wAnti n ‖(m * c) n‖ ≤ (∑ wPer p ‖m p‖) (∑ wAnti n ‖c n‖)`. -/
theorem summable_weight_conv (m : Z3 → ℂ) (hm : Summable fun p => wPer p * ‖m p‖)
    (c : Z3 → ℂ) (hc : Summable fun n => wAnti n * ‖c n‖) :
    (Summable fun n => wAnti n * ‖convPerAnti m c n‖) ∧
      (∑' n, wAnti n * ‖convPerAnti m c n‖) ≤
        (∑' p, wPer p * ‖m p‖) * (∑' n, wAnti n * ‖c n‖) := by
  have ha0 : ∀ p, 0 ≤ wPer p * ‖m p‖ := fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _)
  have hb0 : ∀ q, 0 ≤ wAnti q * ‖c q‖ := fun q => mul_nonneg (wAnti_nonneg q) (norm_nonneg _)
  have hreal := summable_convolution_le hm hc ha0 hb0
  have hpoint : ∀ n, wAnti n * ‖convPerAnti m c n‖
      ≤ ∑' p, (wPer p * ‖m p‖) * (wAnti (n - p) * ‖c (n - p)‖) := by
    intro n
    have hinner := summable_inner_conv m hm c hc n
    calc wAnti n * ‖convPerAnti m c n‖
        ≤ wAnti n * ∑' p, ‖m p * c (n - p)‖ :=
          mul_le_mul_of_nonneg_left (norm_tsum_le_tsum_norm hinner.norm) (wAnti_nonneg n)
      _ = ∑' p, wAnti n * ‖m p * c (n - p)‖ := tsum_mul_left.symm
      _ ≤ ∑' p, (wPer p * ‖m p‖) * (wAnti (n - p) * ‖c (n - p)‖) := by
          refine (hinner.norm.mul_left _).tsum_le_tsum (fun p => ?_)
            (summable_inner_reals hm hc ha0 hb0 n)
          rw [norm_mul]
          calc wAnti n * (‖m p‖ * ‖c (n - p)‖)
              ≤ (wPer p * wAnti (n - p)) * (‖m p‖ * ‖c (n - p)‖) :=
                mul_le_mul_of_nonneg_right (wAnti_le_wPer_mul_wAnti_sub p n) (by positivity)
            _ = (wPer p * ‖m p‖) * (wAnti (n - p) * ‖c (n - p)‖) := by ring
  have hmain : Summable fun n => wAnti n * ‖convPerAnti m c n‖ :=
    Summable.of_nonneg_of_le (fun n => mul_nonneg (wAnti_nonneg n) (norm_nonneg _)) hpoint
      hreal.1
  refine ⟨hmain, ?_⟩
  calc (∑' n, wAnti n * ‖convPerAnti m c n‖)
      ≤ ∑' n, ∑' p, (wPer p * ‖m p‖) * (wAnti (n - p) * ‖c (n - p)‖) :=
        hmain.tsum_le_tsum hpoint hreal.1
    _ ≤ (∑' p, wPer p * ‖m p‖) * (∑' q, wAnti q * ‖c q‖) := hreal.2

-- ============================================================================
-- Шаг 4: свёртка как оператор на `WA1` и её норма
-- ============================================================================

/-- Свёртка с весово суммируемым ядром как оператор на `WA1`. -/
def convWA (m : Z3 → ℂ) (hm : Summable fun p => wPer p * ‖m p‖) (u : WA1) : WA1 :=
  toWA1 (convPerAnti m (coeff u))
    (summable_weight_conv m hm (coeff u) (summable_weight_coeff u)).1

/-- Оценка нормы свёртки: `‖m * u‖ ≤ (∑ wPer p ‖m p‖) ‖u‖`. -/
theorem norm_convWA_le (m : Z3 → ℂ) (hm : Summable fun p => wPer p * ‖m p‖)
    (u : WA1) : ‖convWA m hm u‖ ≤ (∑' p, wPer p * ‖m p‖) * ‖u‖ := by
  have h := (summable_weight_conv m hm (coeff u) (summable_weight_coeff u)).2
  rw [← normWeight_coeff u, ← normWeight_coeff (convWA m hm u)]
  have hcoe : coeff (convWA m hm u) = convPerAnti m (coeff u) := by
    rw [convWA, coeff_toWA1]
  rw [hcoe]
  exact h

/-- Свёртка линейна по второму аргументу на `WA1`. -/
theorem convWA_sub (m : Z3 → ℂ) (hm : Summable fun p => wPer p * ‖m p‖) (u v : WA1) :
    convWA m hm u - convWA m hm v = convWA m hm (u - v) := by
  apply lp.ext
  funext n
  rw [lp.coeFn_sub]
  show wAnti n * convPerAnti m (coeff u) n - wAnti n * convPerAnti m (coeff v) n
    = wAnti n * convPerAnti m (coeff (u - v)) n
  have hcoeff : coeff (u - v) = coeff u - coeff v := by
    funext q
    rw [coeff_apply, Pi.sub_apply, coeff_apply, coeff_apply, lp.coeFn_sub, Pi.sub_apply]
    ring
  rw [hcoeff]
  have hcv : convPerAnti m (coeff u - coeff v) n
      = convPerAnti m (coeff u) n - convPerAnti m (coeff v) n := by
    rw [convPerAnti, convPerAnti, convPerAnti,
      ← Summable.tsum_sub (summable_inner_conv m hm (coeff u) (summable_weight_coeff u) n)
        (summable_inner_conv m hm (coeff v) (summable_weight_coeff v) n)]
    refine tsum_congr fun p => ?_
    simp only [Pi.sub_apply]
    ring
  rw [hcv]
  ring

-- ============================================================================
-- Шаг 5: поточечное произведение рядов
-- ============================================================================

/-- Плоская волна периодической решётки `exp (I p·x)`. -/
def pWave (p : Z3) (x : X) : ℂ :=
  Complex.exp (Complex.I * ((∑ i : Fin 3, pVec p i * x i : ℝ) : ℂ))

/-- Ряд Фурье периодических коэффициентов. -/
def evalPerSeries (m : Z3 → ℂ) (x : X) : ℂ := ∑' p, m p * pWave p x

theorem norm_pWave (p : Z3) (x : X) : ‖pWave p x‖ = 1 := by
  rw [pWave, mul_comm, Complex.norm_exp_ofReal_mul_I]

/-- Скалярное произведение распадается вдоль `n = p + (n - p)`. -/
theorem kDot_eq_pVec_add (p n : Z3) (x : X) :
    kDot n x = ∑ i, pVec p i * x i + kDot (n - p) x := by
  unfold kDot
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h := pVec_add_kVec p (n - p) i
  have hpn : (p.1 + (n - p).1, p.2.1 + (n - p).2.1, p.2.2 + (n - p).2.2) = n := by
    have h' : p + (n - p) = n := by abel
    exact h'
  rw [hpn] at h
  rw [← h]
  ring

/-- Плоская волна антипериодического сечения распадается в произведение. -/
theorem cgoWave_eq_pWave_mul (p n : Z3) (x : X) :
    cgoWave n x = pWave p x * cgoWave (n - p) x := by
  simp only [cgoWave, pWave]
  rw [kDot_eq_pVec_add p, ← Complex.exp_add]
  congr 1
  push_cast
  ring

/-- Точное поточечное произведение рядов: свёртка коэффициентов отвечает
произведению функций. -/
theorem evalCGOSeries_convPerAnti (m : Z3 → ℂ) (hm : Summable fun p => wPer p * ‖m p‖)
    (c : Z3 → ℂ) (hc : Summable fun n => wAnti n * ‖c n‖) (x : X) :
    evalCGOSeries (convPerAnti m c) x = evalPerSeries m x * evalCGOSeries c x := by
  have hm1 : Summable fun p => ‖m p‖ := by
    refine Summable.of_nonneg_of_le (fun p => norm_nonneg _) (fun p => ?_) hm
    nth_rewrite 1 [← one_mul ‖m p‖]
    exact mul_le_mul_of_nonneg_right (one_le_wPer p) (norm_nonneg _)
  have hc1 : Summable fun n => ‖c n‖ := by
    refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => ?_) hc
    nth_rewrite 1 [← one_mul ‖c n‖]
    exact mul_le_mul_of_nonneg_right (one_le_wAnti n) (norm_nonneg _)
  have hreal := summable_convolution_le hm1 hc1 (fun p => norm_nonneg _) (fun q => norm_nonneg _)
  have hjointNorm : Summable fun q : Z3 × Z3 => ‖m q.2‖ * ‖c (q.1 - q.2)‖ := by
    rw [summable_prod_of_nonneg
      (f := fun q : Z3 × Z3 => ‖m q.2‖ * ‖c (q.1 - q.2)‖) (fun q => by positivity)]
    exact ⟨fun n => summable_inner_reals hm1 hc1 (fun _ => norm_nonneg _)
      (fun _ => norm_nonneg _) n, hreal.1⟩
  have hjoint : Summable fun q : Z3 × Z3 => m q.2 * c (q.1 - q.2) * cgoWave q.1 x := by
    refine Summable.of_norm_bounded hjointNorm (fun q => ?_)
    simp only [norm_mul, norm_cgoWave, mul_one]
    exact le_rfl
  have hL : evalCGOSeries (convPerAnti m c) x
      = ∑' n, ∑' p, m p * c (n - p) * cgoWave n x := by
    rw [evalCGOSeries]
    refine tsum_congr fun n => ?_
    rw [convPerAnti, tsum_mul_right]
  let F : Z3 × Z3 → ℂ := fun q => m q.2 * c (q.1 - q.2) * cgoWave q.1 x
  have hjoint' : Summable F := hjoint
  have hmain : (∑' n, ∑' p, F (n, p)) = ∑' p, ∑' n, F (n, p) := by
    have h1 : (∑' q, F q) = ∑' n, ∑' p, F (n, p) := hjoint'.tsum_prod
    have h2 : (∑' q, F q) = ∑' p, ∑' n, F (n, p) := by
      have h2' : (∑' q : Z3 × Z3, F (q.2, q.1)) = ∑' p, ∑' n, F (n, p) :=
        hjoint'.prod_symm.tsum_prod
      have heq : (∑' q : Z3 × Z3, F (q.2, q.1)) = ∑' q, F q :=
        (Equiv.prodComm Z3 Z3).tsum_eq F
      exact heq.symm.trans h2'
    exact h1.symm.trans h2
  have h3 : ∀ n p, F (n, p) = m p * c (n - p) * cgoWave n x := fun n p => rfl
  have hswap : (∑' n, ∑' p, m p * c (n - p) * cgoWave n x)
      = ∑' p, ∑' n, m p * c (n - p) * cgoWave n x :=
    (tsum_congr fun n => tsum_congr fun p => (h3 n p).symm).trans
      (hmain.trans (tsum_congr fun p => tsum_congr fun n => h3 n p))
  have hfactor : ∀ p, (∑' n, m p * c (n - p) * cgoWave n x)
      = m p * pWave p x * (∑' q, c q * cgoWave q x) := by
    intro p
    have hterm : ∀ n, m p * c (n - p) * cgoWave n x
        = (m p * pWave p x) * (c (n - p) * cgoWave (n - p) x) := by
      intro n
      rw [cgoWave_eq_pWave_mul p n x]
      ring
    have hshift : (∑' n, c (n - p) * cgoWave (n - p) x) = ∑' q, c q * cgoWave q x := by
      simpa [sub_eq_add_neg] using
        (Equiv.addRight (-p)).tsum_eq (fun q => c q * cgoWave q x)
    calc (∑' n, m p * c (n - p) * cgoWave n x)
        = ∑' n, (m p * pWave p x) * (c (n - p) * cgoWave (n - p) x) := tsum_congr hterm
      _ = (m p * pWave p x) * (∑' n, c (n - p) * cgoWave (n - p) x) := tsum_mul_left
      _ = (m p * pWave p x) * (∑' q, c q * cgoWave q x) := by rw [hshift]
  calc evalCGOSeries (convPerAnti m c) x
      = ∑' n, ∑' p, m p * c (n - p) * cgoWave n x := hL
    _ = ∑' p, ∑' n, m p * c (n - p) * cgoWave n x := hswap
    _ = ∑' p, m p * pWave p x * (∑' q, c q * cgoWave q x) := tsum_congr hfactor
    _ = (∑' p, m p * pWave p x) * (∑' q, c q * cgoWave q x) := tsum_mul_right
    _ = evalPerSeries m x * evalCGOSeries c x := rfl
    _ = evalPerSeries m x * evalCGOSeries c x := rfl

-- ============================================================================
-- Шаг 6: умножение на обратный CGO-символ
-- ============================================================================

/-- Умножение коэффициентов на обратный CGO-символ. -/
def cgoInvCoeff (τ : ℝ) (c : Z3 → ℂ) : Z3 → ℂ := fun n => (cgoSymbol τ n)⁻¹ * c n

/-- Весовая оценка умножения на обратный CGO-символ при `τ ≥ 1`. -/
theorem summable_weight_cgoInvCoeff (τ : ℝ) (hτ : 1 ≤ τ) (c : Z3 → ℂ)
    (hc : Summable fun n => wAnti n * ‖c n‖) :
    (Summable fun n => wAnti n * ‖cgoInvCoeff τ c n‖) ∧
      (∑' n, wAnti n * ‖cgoInvCoeff τ c n‖) ≤ τ⁻¹ * (∑' n, wAnti n * ‖c n‖) := by
  have hτ0 : 0 < τ := by linarith
  have hpoint : ∀ n, wAnti n * ‖cgoInvCoeff τ c n‖ ≤ τ⁻¹ * (wAnti n * ‖c n‖) := by
    intro n
    rw [cgoInvCoeff, norm_mul]
    calc wAnti n * (‖(cgoSymbol τ n)⁻¹‖ * ‖c n‖)
        ≤ wAnti n * (τ⁻¹ * ‖c n‖) :=
          mul_le_mul_of_nonneg_left
            (mul_le_mul_of_nonneg_right (norm_inv_cgoSymbol_le τ hτ n) (norm_nonneg _))
            (wAnti_nonneg n)
      _ = τ⁻¹ * (wAnti n * ‖c n‖) := by ring
  have hmain : Summable fun n => wAnti n * ‖cgoInvCoeff τ c n‖ :=
    Summable.of_nonneg_of_le (fun n => mul_nonneg (wAnti_nonneg n) (norm_nonneg _)) hpoint
      (hc.mul_left τ⁻¹)
  refine ⟨hmain, ?_⟩
  have h := hmain.tsum_le_tsum hpoint (hc.mul_left τ⁻¹)
  rwa [tsum_mul_left] at h

/-- Обращение CGO-символа как оператор на `WA1`. -/
def cgoInvWA (τ : ℝ) (hτ : 1 ≤ τ) (u : WA1) : WA1 :=
  toWA1 (cgoInvCoeff τ (coeff u))
    (summable_weight_cgoInvCoeff τ hτ (coeff u) (summable_weight_coeff u)).1

/-- Действие `cgoInvWA` на коэффициенты. -/
theorem coeff_cgoInvWA (τ : ℝ) (hτ : 1 ≤ τ) (v : WA1) (n : Z3) :
    coeff (cgoInvWA τ hτ v) n = (cgoSymbol τ n)⁻¹ * coeff v n := by
  rw [cgoInvWA, coeff_toWA1]
  rfl

/-- Оценка нормы обращения: `‖cgoInvWA τ u‖ ≤ τ⁻¹ ‖u‖`. -/
theorem norm_cgoInvWA_le (τ : ℝ) (hτ : 1 ≤ τ) (u : WA1) :
    ‖cgoInvWA τ hτ u‖ ≤ τ⁻¹ * ‖u‖ := by
  have h := (summable_weight_cgoInvCoeff τ hτ (coeff u) (summable_weight_coeff u)).2
  rw [← normWeight_coeff u, ← normWeight_coeff (cgoInvWA τ hτ u)]
  have hcoe : coeff (cgoInvWA τ hτ u) = cgoInvCoeff τ (coeff u) := by
    rw [cgoInvWA, coeff_toWA1]
  rw [hcoe]
  exact h

/-- Действие `cgoInvWA` на функцию-представитель. -/
theorem cgoInvWA_apply (τ : ℝ) (hτ : 1 ≤ τ) (v : WA1) (n : Z3) :
    (cgoInvWA τ hτ v : Z3 → ℂ) n = wAnti n * ((cgoSymbol τ n)⁻¹ * coeff v n) := rfl

/-- Обращение символа линейно по коэффициентам. -/
theorem cgoInvWA_sub (τ : ℝ) (hτ : 1 ≤ τ) (u v : WA1) :
    cgoInvWA τ hτ u - cgoInvWA τ hτ v = cgoInvWA τ hτ (u - v) := by
  apply lp.ext
  funext n
  rw [lp.coeFn_sub, Pi.sub_apply]
  have hcoeff : coeff (u - v) n = coeff u n - coeff v n := by
    rw [coeff_apply, coeff_apply, coeff_apply]
    have h := congrFun (lp.coeFn_sub u v) n
    rw [Pi.sub_apply] at h
    rw [h]
    ring
  rw [cgoInvWA_apply, cgoInvWA_apply, cgoInvWA_apply, hcoeff]
  ring

-- ============================================================================
-- Шаг 7: 4-компонентное пространство, матричный оператор и обращение
-- ============================================================================

/-- Четыре компоненты: прямое произведение четырёх экземпляров `WA1`. -/
abbrev WA4 := Fin 4 → WA1

/-- Сумма весовых норм строк матричного потенциала. -/
def coefSum (M : Fin 4 → Fin 4 → Z3 → ℂ) : ℝ := ∑ k, ∑ j, ∑' p, wPer p * ‖M k j p‖

theorem coefSum_nonneg (M : Fin 4 → Fin 4 → Z3 → ℂ) :
    0 ≤ coefSum M :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ =>
    tsum_nonneg fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _)

theorem weight_le_coefSum (M : Fin 4 → Fin 4 → Z3 → ℂ) (k j : Fin 4) :
    (∑' p, wPer p * ‖M k j p‖) ≤ coefSum M := by
  have hrow : ∀ k' : Fin 4, (∑ j, ∑' p, wPer p * ‖M k' j p‖) ≤ coefSum M := fun k' =>
    Finset.single_le_sum (f := fun k' => ∑ j, ∑' p, wPer p * ‖M k' j p‖)
      (fun _ _ => Finset.sum_nonneg fun j _ =>
        tsum_nonneg fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _))
      (Finset.mem_univ k')
  exact (Finset.single_le_sum (f := fun j => ∑' p, wPer p * ‖M k j p‖)
    (fun j _ => tsum_nonneg fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _))
    (Finset.mem_univ j)).trans (hrow k)

/-- Матричное умножение на 4-компонентный вектор с весовой свёрткой. -/
def Mop (M : Fin 4 → Fin 4 → Z3 → ℂ) (hM : ∀ k j, Summable fun p => wPer p * ‖M k j p‖)
    (r : WA4) : WA4 := fun k => ∑ j, convWA (M k j) (hM k j) (r j)

/-- Оценка матричного оператора: `‖M r‖ ≤ C_M ‖r‖`. -/
theorem norm_Mop_le (M : Fin 4 → Fin 4 → Z3 → ℂ)
    (hM : ∀ k j, Summable fun p => wPer p * ‖M k j p‖) (r : WA4) :
    ‖Mop M hM r‖ ≤ coefSum M * ‖r‖ := by
  have hC : 0 ≤ coefSum M := coefSum_nonneg M
  refine (pi_norm_le_iff_of_nonneg (mul_nonneg hC (norm_nonneg r))).mpr fun k => ?_
  calc ‖Mop M hM r k‖ = ‖∑ j, convWA (M k j) (hM k j) (r j)‖ := rfl
    _ ≤ ∑ j, ‖convWA (M k j) (hM k j) (r j)‖ := norm_sum_le _ _
    _ ≤ ∑ j, (∑' p, wPer p * ‖M k j p‖) * ‖r j‖ :=
        Finset.sum_le_sum fun j _ => norm_convWA_le (M k j) (hM k j) (r j)
    _ ≤ ∑ j, (∑' p, wPer p * ‖M k j p‖) * ‖r‖ := by
        refine Finset.sum_le_sum fun j _ => ?_
        gcongr
        · exact tsum_nonneg fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _)
        · exact norm_le_pi_norm r j
    _ = (∑ j, ∑' p, wPer p * ‖M k j p‖) * ‖r‖ := by rw [Finset.sum_mul]
    _ ≤ coefSum M * ‖r‖ := by
        gcongr
        exact Finset.single_le_sum
          (f := fun k' => ∑ j, ∑' p, wPer p * ‖M k' j p‖)
          (fun k' _ => Finset.sum_nonneg fun j _ =>
            tsum_nonneg fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _))
          (Finset.mem_univ k)

theorem Mop_sub (M : Fin 4 → Fin 4 → Z3 → ℂ)
    (hM : ∀ k j, Summable fun p => wPer p * ‖M k j p‖) (r s : WA4) :
    Mop M hM r - Mop M hM s = Mop M hM (r - s) := by
  funext k
  rw [Pi.sub_apply]
  have h1 : Mop M hM r k - Mop M hM s k
      = ∑ j, (convWA (M k j) (hM k j) (r j) - convWA (M k j) (hM k j) (s j)) := by
    rw [Mop, Mop, ← Finset.sum_sub_distrib]
  rw [h1, Mop]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [convWA_sub, Pi.sub_apply]

/-- 4-компонентное обращение CGO-символа. -/
def TW (τ : ℝ) (hτ : 1 ≤ τ) (v : WA4) : WA4 := fun k => cgoInvWA τ hτ (v k)

theorem norm_TW_le (τ : ℝ) (hτ : 1 ≤ τ) (v : WA4) : ‖TW τ hτ v‖ ≤ τ⁻¹ * ‖v‖ := by
  have hτ0 : 0 < τ := by linarith
  refine (pi_norm_le_iff_of_nonneg (mul_nonneg (inv_nonneg.mpr hτ0.le) (norm_nonneg v))).mpr
    fun k => ?_
  calc ‖TW τ hτ v k‖ = ‖cgoInvWA τ hτ (v k)‖ := rfl
    _ ≤ τ⁻¹ * ‖v k‖ := norm_cgoInvWA_le τ hτ (v k)
    _ ≤ τ⁻¹ * ‖v‖ := by
        gcongr
        exact norm_le_pi_norm v k

theorem TW_sub (τ : ℝ) (hτ : 1 ≤ τ) (u v : WA4) :
    TW τ hτ u - TW τ hτ v = TW τ hτ (u - v) := by
  funext k
  exact cgoInvWA_sub τ hτ (u k) (v k)

-- ============================================================================
-- Шаг 8: банахова неподвижная точка в `WA4`
-- ============================================================================

theorem pi_norm_le (r : WA4) (C : ℝ) (hC : 0 ≤ C) (h : ∀ k, ‖r k‖ ≤ C) : ‖r‖ ≤ C :=
  (pi_norm_le_iff_of_nonneg hC).mpr h

theorem cgo_weighted_matrix4_fixed_point
    (M : Fin 4 → Fin 4 → Z3 → ℂ) (hM : ∀ k j, Summable fun p => wPer p * ‖M k j p‖)
    (τ : ℝ) (hτ : max 1 (2 * coefSum M + 1) ≤ τ) (rhs : WA4) :
    ∃! r : WA4, r + TW τ (le_trans (le_max_left _ _) hτ) (Mop M hM r)
      = TW τ (le_trans (le_max_left _ _) hτ) rhs := by
  have hτ1 : 1 ≤ τ := le_trans (le_max_left _ _) hτ
  have hτ0 : 0 < τ := by linarith
  have hC : 0 ≤ coefSum M := coefSum_nonneg M
  have h2M : 2 * coefSum M + 1 ≤ τ := le_trans (le_max_right _ _) hτ
  have hCτ_nonneg : 0 ≤ coefSum M / τ := div_nonneg hC hτ0.le
  have hCτ_lt_one : coefSum M / τ < 1 := by
    rw [div_lt_iff₀ hτ0]
    nlinarith
  have hlip : LipschitzWith ⟨coefSum M / τ, hCτ_nonneg⟩
      (fun r : WA4 => TW τ hτ1 rhs - TW τ hτ1 (Mop M hM r)) := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    have hsub : (TW τ hτ1 rhs - TW τ hτ1 (Mop M hM x)) -
        (TW τ hτ1 rhs - TW τ hτ1 (Mop M hM y))
        = -(TW τ hτ1 (Mop M hM (x - y))) := by
      calc (TW τ hτ1 rhs - TW τ hτ1 (Mop M hM x)) -
            (TW τ hτ1 rhs - TW τ hτ1 (Mop M hM y))
          = TW τ hτ1 (Mop M hM y) - TW τ hτ1 (Mop M hM x) := sub_sub_sub_cancel_left _ _ _
        _ = -(TW τ hτ1 (Mop M hM x) - TW τ hτ1 (Mop M hM y)) := (neg_sub _ _).symm
        _ = -(TW τ hτ1 (Mop M hM x - Mop M hM y)) := by rw [TW_sub]
        _ = -(TW τ hτ1 (Mop M hM (x - y))) := by rw [Mop_sub]
    calc dist (TW τ hτ1 rhs - TW τ hτ1 (Mop M hM x))
          (TW τ hτ1 rhs - TW τ hτ1 (Mop M hM y))
        = ‖(TW τ hτ1 rhs - TW τ hτ1 (Mop M hM x)) -
            (TW τ hτ1 rhs - TW τ hτ1 (Mop M hM y))‖ := dist_eq_norm _ _
      _ = ‖TW τ hτ1 (Mop M hM (x - y))‖ := by rw [hsub, norm_neg]
      _ ≤ τ⁻¹ * ‖Mop M hM (x - y)‖ := norm_TW_le τ hτ1 _
      _ ≤ τ⁻¹ * (coefSum M * ‖x - y‖) := by
          gcongr
          exact norm_Mop_le M hM (x - y)
      _ = ((⟨coefSum M / τ, hCτ_nonneg⟩ : NNReal) : ℝ) * dist x y := by
          rw [dist_eq_norm]
          change τ⁻¹ * (coefSum M * ‖x - y‖) = (coefSum M / τ) * ‖x - y‖
          ring
  have hK_lt : (⟨coefSum M / τ, hCτ_nonneg⟩ : NNReal) < 1 := by
    refine NNReal.coe_lt_coe.mp ?_
    change (coefSum M / τ : ℝ) < (1 : ℝ)
    exact hCτ_lt_one
  have hct : ContractingWith ⟨coefSum M / τ, hCτ_nonneg⟩
      (fun r : WA4 => TW τ hτ1 rhs - TW τ hτ1 (Mop M hM r)) := ⟨hK_lt, hlip⟩
  obtain ⟨r, hrfix, -⟩ := hct.exists_fixedPoint (0 : WA4) (edist_ne_top _ _)
  have hfix : TW τ hτ1 rhs - TW τ hτ1 (Mop M hM r) = r := by
    have h := hrfix.eq
    change TW τ hτ1 rhs - TW τ hτ1 (Mop M hM r) = r at h
    exact h
  refine ⟨r, eq_sub_iff_add_eq.mp hfix.symm, fun r' hr' => ?_⟩
  have hfix' : Function.IsFixedPt
      (fun r : WA4 => TW τ hτ1 rhs - TW τ hτ1 (Mop M hM r)) r' := by
    show TW τ hτ1 rhs - TW τ hτ1 (Mop M hM r') = r'
    exact (eq_sub_iff_add_eq.mpr hr').symm
  exact hct.fixedPoint_unique' hfix' hrfix

/-- Оценка решения: `‖r‖ ≤ (2/τ) ‖rhs‖`. -/
theorem cgo_weighted_solution_norm_bound
    (M : Fin 4 → Fin 4 → Z3 → ℂ) (hM : ∀ k j, Summable fun p => wPer p * ‖M k j p‖)
    (τ : ℝ) (hτ : max 1 (2 * coefSum M + 1) ≤ τ) (rhs : WA4) {r : WA4}
    (hr : r + TW τ (le_trans (le_max_left _ _) hτ) (Mop M hM r)
      = TW τ (le_trans (le_max_left _ _) hτ) rhs) :
    ‖r‖ ≤ (2 / τ) * ‖rhs‖ := by
  have hτ1 : 1 ≤ τ := le_trans (le_max_left _ _) hτ
  have hτ0 : 0 < τ := by linarith
  have h2M : 2 * coefSum M + 1 ≤ τ := le_trans (le_max_right _ _) hτ
  have hCτ_le_half : coefSum M / τ ≤ 1 / 2 := by
    rw [div_le_iff₀ hτ0]
    nlinarith
  have hr' : r = TW τ hτ1 rhs - TW τ hτ1 (Mop M hM r) := eq_sub_iff_add_eq.mpr hr
  have h1 : ‖r‖ ≤ τ⁻¹ * ‖rhs‖ + (coefSum M / τ) * ‖r‖ := by
    calc ‖r‖ = ‖TW τ hτ1 rhs - TW τ hτ1 (Mop M hM r)‖ := congrArg norm hr'
      _ ≤ ‖TW τ hτ1 rhs‖ + ‖TW τ hτ1 (Mop M hM r)‖ := norm_sub_le _ _
      _ ≤ τ⁻¹ * ‖rhs‖ + τ⁻¹ * ‖Mop M hM r‖ := by
          gcongr
          · exact norm_TW_le τ hτ1 rhs
          · exact norm_TW_le τ hτ1 _
      _ ≤ τ⁻¹ * ‖rhs‖ + τ⁻¹ * (coefSum M * ‖r‖) := by
          gcongr
          exact norm_Mop_le M hM r
      _ = τ⁻¹ * ‖rhs‖ + (coefSum M / τ) * ‖r‖ := by ring
  have hbase : (1 - coefSum M / τ) * ‖r‖ ≤ τ⁻¹ * ‖rhs‖ := by linarith
  have hhalf : (1 / 2 : ℝ) ≤ 1 - coefSum M / τ := by linarith
  have h2 : (1 / 2 : ℝ) * ‖r‖ ≤ τ⁻¹ * ‖rhs‖ := by
    calc (1 / 2 : ℝ) * ‖r‖ ≤ (1 - coefSum M / τ) * ‖r‖ := by gcongr
      _ ≤ τ⁻¹ * ‖rhs‖ := hbase
  calc ‖r‖ ≤ 2 * (τ⁻¹ * ‖rhs‖) := by linarith
    _ = (2 / τ) * ‖rhs‖ := by rw [inv_eq_one_div]; ring

-- ============================================================================
-- Шаг 9: коэффициентные тождества, `C²`-гладкость и главная теорема
-- ============================================================================

/-- 4-компонентная упаковка коэффициентов в `WA4`. -/
def toWA4 (f : Fin 4 → Z3 → ℂ) (hf : ∀ k, Summable fun n => wAnti n * ‖f k n‖) : WA4 :=
  fun k => toWA1 (f k) (hf k)

theorem coeff_toWA4 (f : Fin 4 → Z3 → ℂ) (hf : ∀ k, Summable fun n => wAnti n * ‖f k n‖)
    (k : Fin 4) : coeff (toWA4 f hf k) = f k :=
  coeff_toWA1 (f k) (hf k)

/-- Норма компоненты `toWA4` равна весовой норме соответствующей функции. -/
theorem norm_toWA4_apply (f : Fin 4 → Z3 → ℂ)
    (hf : ∀ k, Summable fun n => wAnti n * ‖f k n‖) (k : Fin 4) :
    ‖toWA4 f hf k‖ = ∑' n, wAnti n * ‖f k n‖ := by
  rw [← normWeight_coeff (toWA4 f hf k), coeff_toWA4]
  rfl

/-- Из весовой суммируемости следует классическая `WeightedSummable`. -/
theorem weightedSummable_of_wAnti {c : Z3 → ℂ}
    (h : Summable fun n => wAnti n * ‖c n‖) : WeightedSummable c := by
  refine (h.mul_left (1 / 4 : ℝ)).congr fun n => ?_
  rw [wAnti]
  ring

/-- Из весовой суммируемости следует суммируемость модулей коэффициентов. -/
theorem summable_norm_of_weight {c : Z3 → ℂ}
    (h : Summable fun n => wAnti n * ‖c n‖) : Summable fun n => ‖c n‖ := by
  refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => ?_) h
  nth_rewrite 1 [← one_mul ‖c n‖]
  exact mul_le_mul_of_nonneg_right (one_le_wAnti n) (norm_nonneg _)

theorem coeff_add (u v : WA1) : coeff (u + v) = coeff u + coeff v :=
  coeffLin.map_add u v

theorem coeff_sum {ι : Type*} (s : Finset ι) (f : ι → WA1) :
    coeff (∑ i ∈ s, f i) = ∑ i ∈ s, coeff (f i) :=
  map_sum coeffLin f s

/-- Линейность ряда по разности коэффициентов. -/
theorem evalCGOSeries_sub {a b : Z3 → ℂ} (ha : Summable fun n => ‖a n‖)
    (hb : Summable fun n => ‖b n‖) (x : X) :
    evalCGOSeries (a - b) x = evalCGOSeries a x - evalCGOSeries b x := by
  have h := (summable_term ha x).hasSum.sub (summable_term hb x).hasSum
  rw [evalCGOSeries, evalCGOSeries, evalCGOSeries, ← h.tsum_eq]
  exact tsum_congr fun n => by
    rw [Pi.sub_apply]
    ring

/-- Линейность ряда по конечной сумме коэффициентов. -/
theorem evalCGOSeries_finsetSum {ι : Type*} (s : Finset ι) (f : ι → Z3 → ℂ)
    (hf : ∀ i ∈ s, Summable fun n => ‖f i n‖) (x : X) :
    evalCGOSeries (∑ i ∈ s, f i) x = ∑ i ∈ s, evalCGOSeries (f i) x := by
  have hfun : (fun n => (∑ i ∈ s, f i) n * cgoWave n x)
      = fun n => ∑ i ∈ s, f i n * cgoWave n x := by
    funext n
    rw [Finset.sum_apply, Finset.sum_mul]
  rw [evalCGOSeries, hfun]
  rw [Summable.tsum_finsetSum (f := fun i n => f i n * cgoWave n x)]
  · exact Finset.sum_congr rfl fun i _ => by rw [evalCGOSeries]
  · intro i hi
    exact summable_term (hf i hi) x

/-- Лапласиан плюс двойной градиент ряда: `(Δ + 2 ζ·∇) ∑ cₙ wₙ = ∑ (pₙ cₙ) wₙ`. -/
theorem laplaceC_add_grad_evalCGOSeries (τ : ℝ) {c : Z3 → ℂ} (hc : WeightedSummable c)
    (x : X) :
    laplaceC (evalCGOSeries c) x + 2 * ∑ i, zetaCGO τ i * partialC i (evalCGOSeries c) x
      = evalCGOSeries (fun n => cgoSymbol τ n * c n) x := by
  rw [laplaceC_evalCGOSeries hc x, sum_grad_partialC hc τ x, ← tsum_mul_left]
  rw [← Summable.tsum_add (summable_laplace_term hc x) ((summable_grad_tsum hc τ x).mul_left 2)]
  refine tsum_congr fun n => ?_
  have hsym : cgoSymbol τ n
      = -((kSq n : ℂ)) + 2 * Complex.I * cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ)) := by
    rw [cgoSymbol, sum_kVec_sq_complex]
  calc - c n * cgoWave n x * (kSq n : ℂ)
        + 2 * (c n * cgoWave n x * Complex.I * cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ)))
      = c n * cgoWave n x * (-((kSq n : ℂ))
          + 2 * Complex.I * cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ))) := by ring
    _ = c n * cgoWave n x * cgoSymbol τ n := by rw [hsym]
    _ = (cgoSymbol τ n * c n) * cgoWave n x := by ring

/-- Поточечное уравнение в частных производных для решения банаховой задачи. -/
theorem pde_of_weighted_solution
    (M : Fin 4 → Fin 4 → Z3 → ℂ) (hM : ∀ k j, Summable fun p => wPer p * ‖M k j p‖)
    (τ : ℝ) (hτ : max 1 (2 * coefSum M + 1) ≤ τ) (rhs : WA4) {r : WA4}
    (hr : r + TW τ (le_trans (le_max_left _ _) hτ) (Mop M hM r)
      = TW τ (le_trans (le_max_left _ _) hτ) rhs) (k : Fin 4) (x : X) :
    laplaceC (evalCGOSeries (coeff (r k))) x
      + 2 * ∑ i, zetaCGO τ i * partialC i (evalCGOSeries (coeff (r k))) x
      + ∑ j, evalPerSeries (M k j) x * evalCGOSeries (coeff (r j)) x
      = evalCGOSeries (coeff (rhs k)) x := by
  have hτ1 : 1 ≤ τ := le_trans (le_max_left _ _) hτ
  have hcoef : ∀ n, cgoSymbol τ n * coeff (r k) n + coeff (Mop M hM r k) n
      = coeff (rhs k) n := by
    intro n
    have h := congrArg (fun w : WA1 => coeff w n) (congrFun hr k)
    rw [Pi.add_apply, coeff_add, Pi.add_apply] at h
    rw [show TW τ hτ1 (Mop M hM r) k = cgoInvWA τ hτ1 (Mop M hM r k) from rfl,
      coeff_cgoInvWA] at h
    rw [show TW τ hτ1 rhs k = cgoInvWA τ hτ1 (rhs k) from rfl, coeff_cgoInvWA] at h
    have hp := cgoSymbol_ne_zero τ hτ1 n
    have hmul := congrArg (fun z => cgoSymbol τ n * z) h
    calc cgoSymbol τ n * coeff (r k) n + coeff (Mop M hM r k) n
        = cgoSymbol τ n * coeff (r k) n
            + cgoSymbol τ n * ((cgoSymbol τ n)⁻¹ * coeff (Mop M hM r k) n) := by
          rw [← mul_assoc, mul_inv_cancel₀ hp, one_mul]
      _ = cgoSymbol τ n
            * (coeff (r k) n + (cgoSymbol τ n)⁻¹ * coeff (Mop M hM r k) n) := by ring
      _ = cgoSymbol τ n * ((cgoSymbol τ n)⁻¹ * coeff (rhs k) n) := hmul
      _ = coeff (rhs k) n := by rw [← mul_assoc, mul_inv_cancel₀ hp, one_mul]
  have hr_w : ∀ j, Summable fun n => wAnti n * ‖coeff (r j) n‖ := fun j =>
    summable_weight_coeff (r j)
  have hMr_w : Summable fun n => wAnti n * ‖coeff (Mop M hM r k) n‖ :=
    summable_weight_coeff _
  have hrhs_w : Summable fun n => wAnti n * ‖coeff (rhs k) n‖ := summable_weight_coeff _
  have hgrad := laplaceC_add_grad_evalCGOSeries τ (weightedSummable_of_wAnti (hr_w k)) x
  rw [hgrad]
  have hsplit : (fun n => cgoSymbol τ n * coeff (r k) n)
      = coeff (rhs k) - coeff (Mop M hM r k) := by
    funext n
    rw [Pi.sub_apply, ← hcoef n]
    ring
  rw [hsplit, evalCGOSeries_sub (summable_norm_of_weight hrhs_w)
    (summable_norm_of_weight hMr_w) x]
  have hcoeffM : coeff (Mop M hM r k) = ∑ j, convPerAnti (M k j) (coeff (r j)) := by
    simp only [Mop]
    rw [coeff_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [convWA, coeff_toWA1]
  have hMr_eval : evalCGOSeries (coeff (Mop M hM r k)) x
      = ∑ j, evalPerSeries (M k j) x * evalCGOSeries (coeff (r j)) x := by
    rw [hcoeffM, evalCGOSeries_finsetSum]
    · exact Finset.sum_congr rfl fun j _ =>
        evalCGOSeries_convPerAnti (M k j) (hM k j) (coeff (r j)) (hr_w j) x
    · intro j _
      exact summable_norm_of_weight
        (summable_weight_conv (M k j) (hM k j) (coeff (r j)) (hr_w j)).1
  rw [hMr_eval]
  ring

/-- **Главная теорема.** Для матричного потенциала `M` с конечной весовой нормой `C_M`,
`τ ≥ max 1 (2 C_M + 1)` и правой части `f` из весового `ℓ¹` существует и единственно
`r` в `WA4` с `r + T_ζ(M r) = T_ζ(f)` и `‖r‖ ≤ (2/τ) ‖f‖`; функции `R k x` класса `C²`
поточечно удовлетворяют `(Δ + 2 ζ·∇ + M) R = F` на всём `ℝ³` с равномерной оценкой
`‖R k x‖ ≤ (2/τ) ‖f‖`. -/
theorem cgo_weighted_matrix4_c2_solution
    (M : Fin 4 → Fin 4 → Z3 → ℂ) (hM : ∀ k j, Summable fun p => wPer p * ‖M k j p‖)
    (τ : ℝ) (hτ : max 1 (2 * coefSum M + 1) ≤ τ)
    (f : Fin 4 → Z3 → ℂ) (hf : ∀ k, Summable fun n => wAnti n * ‖f k n‖) :
    ∃! r : WA4,
      r + TW τ (le_trans (le_max_left _ _) hτ) (Mop M hM r)
          = TW τ (le_trans (le_max_left _ _) hτ) (toWA4 f hf) ∧
        ‖r‖ ≤ (2 / τ) * ‖toWA4 f hf‖ ∧
        (∀ k, WeightedSummable (coeff (r k))) ∧
        (∀ k, ContDiff ℝ 2 (evalCGOSeries (coeff (r k)))) ∧
        (∀ k (x : X), laplaceC (evalCGOSeries (coeff (r k))) x
          + 2 * ∑ i, zetaCGO τ i * partialC i (evalCGOSeries (coeff (r k))) x
          + ∑ j, evalPerSeries (M k j) x * evalCGOSeries (coeff (r j)) x
          = evalCGOSeries (f k) x) ∧
        (∀ k (x : X), ‖evalCGOSeries (coeff (r k)) x‖ ≤ (2 / τ) * ‖toWA4 f hf‖) := by
  obtain ⟨r, hr, huniq⟩ := cgo_weighted_matrix4_fixed_point M hM τ hτ (toWA4 f hf)
  have hnorm : ‖r‖ ≤ (2 / τ) * ‖toWA4 f hf‖ :=
    cgo_weighted_solution_norm_bound M hM τ hτ _ hr
  refine ⟨r, ⟨hr, hnorm, fun k => weightedSummable_of_wAnti (summable_weight_coeff (r k)),
    fun k => evalCGOSeries_contDiff_two
      (weightedSummable_of_wAnti (summable_weight_coeff (r k))), fun k x => ?_,
    fun k x => ?_⟩, fun r' hr' => huniq r' hr'.1⟩
  · have h := pde_of_weighted_solution M hM τ hτ (toWA4 f hf) hr k x
    rwa [coeff_toWA4] at h
  · calc ‖evalCGOSeries (coeff (r k)) x‖
        ≤ ∑' n, ‖coeff (r k) n‖ := norm_evalCGOSeries_le (summable_coeff (r k)) x
      _ ≤ ‖r k‖ := tsum_norm_coeff_le (r k)
      _ ≤ ‖r‖ := norm_le_pi_norm r k
      _ ≤ (2 / τ) * ‖toWA4 f hf‖ := hnorm

end

end Tev.L01.Continuum.Calderon
