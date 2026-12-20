import Mathlib
import tev.L01_Continuum.Calderon.TorusDbarTransport
import tev.L01_Continuum.Calderon.TorusWeightedL1DriftCGO
import tev.L01_Continuum.Calderon.WKBTransportChain

/-!
# Глобальный `∂̄`-перенос без условия малости `‖B₊‖ ≤ 1/4`

В `TorusWeightedL1DriftCGO.lean` матрица переноса `M = I₄ + m` строится сжимающим
рядом Неймана, то есть при условии малости `‖B₊‖ ≤ 1/4`. Здесь собираются
глобальные утверждения, не использующие константу малости:

* `dbar_apply_inverse` / `dbar_inverse_apply_dbar`: `∂̄` глобально обратим на
  антипериодической решётке `Z3` (символ `d(n)` равномерно отделён от нуля);
* `dbar_eq_zero_iff`: ядро `∂̄` на коэффициентах тривиально;
* `scalar_dbar_exponential_pde`: скалярный экспоненциальный множитель
  `E = exp ψ` (`∂̄ ψ = -b`) нигде не обращается в нуль и решает
  `∂̄ E + b E = 0` для произвольного `b` — без каких-либо условий малости;
* `diagExp_transport_pde` и `diagExp_det_ne_zero`: диагональный `4×4` случай
  (четыре независимых скалярных уравнения), где перенос решается глобально,
  а определитель `det M` не обращается в нуль;
* `det_one_add_ne_zero_of_row_sum_lt_one` и `det_one_add_ne_zero_of_entry_norm_le`:
  конечномерный критерий `det (1 + m) ≠ 0` при доминировании строк;
* разложение по нулевой моде и отрицательный результат: для `B = -d(0) • 1`
  (`BCrit`) транспортное уравнение неразрешимо
  (`transportMap_BCrit_not_surjective`), а ядро бесконечномерно --- оно состоит
  ровно из коэффициентов, сосредоточенных на оси `n₂`
  (`transportMap_BCrit_eq_zero_iff`, `transportMap_BCrit_not_injective`);
* `transport_global_of_bijective`: общая редукция: если аффинный транспортный
  оператор `m ↦ m + ∂̄⁻¹(B₊ m)` биективен, то глобальная `C²`-матрица переноса
  существует, единственна и поточечно удовлетворяет `(∂₀ + i ∂₁) M + B₊ M = 0`;
* `transportMap_bijective_of_small`: условие малости `‖B₊‖ ≤ 1/4` влечёт
  биективность (то есть старый результат — частный случай редукции).

Главный исследовательский вывод: обходной путь через интеграл Коши в плоскости
`(x₀,x₁)` не может дать безусловную теорему --- общий случай неверен без
спектрального условия. Для `B = -d(0) • 1` нулевая мода правой части не
уравновешивается ничем (`transportMap_BCrit_not_surjective`), а ядро
бесконечномерно вдоль оси `n₂` (`transportMap_BCrit_eq_zero_iff`): причина в
том, что `∂̄` действует только на `(x₀,x₁)` и не видит `x₂`, поэтому `∂̄⁻¹ B₊`
не компактен на `ℓ¹(ℤ³)`, и фредгольмова альтернатива Mathlib
(`IsCompactOperator.hasEigenvalue_or_mem_resolventSet`) к нему неприменима.

Что НЕ формализовано (точный недостающий фрагмент): фредгольмова теория для
операторов, компактных лишь в направлениях `(n₀,n₁)` (послойное разложение
`WA1` по `n₂`), либо эквивалентная теорема об индексе для `∂̄ + B₊` на
трёхмерном торе; также нужен аналог теоремы Лиувилля в периодическом секторе.
Поэтому общий случай сведён к явно сформулированной гипотезе биективности, а
диагональный случай решён полностью.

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
set_option maxHeartbeats 16000000

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set
open Tev.L01.ElasticityBoundary
open scoped BigOperators ENNReal

-- ============================================================================
-- Шаг 1: глобальная обратимость `∂̄` на антипериодической решётке
-- ============================================================================

/-- `∂̄` уничтожает `∂̄⁻¹`: `d(n) * (d(n)⁻¹ * c(n)) = c(n)`. -/
theorem dbar_apply_inverse (c : Z3 → ℂ) (n : Z3) :
    dbarSymbol n * dbarInverseCoeff c n = c n := by
  rw [dbarInverseCoeff, ← mul_assoc, mul_inv_cancel₀ (dbarSymbol_ne_zero n), one_mul]

/-- `∂̄⁻¹` уничтожает `∂̄`: `d(n)⁻¹ * (d(n) * c(n)) = c(n)`. -/
theorem dbar_inverse_apply_dbar (c : Z3 → ℂ) (n : Z3) :
    dbarInverseCoeff (fun n => dbarSymbol n * c n) n = c n := by
  rw [dbarInverseCoeff, ← mul_assoc, inv_mul_cancel₀ (dbarSymbol_ne_zero n), one_mul]

/-- Ядро `∂̄` на коэффициентах тривиально: `∀ n, d(n) * c(n) = 0` влечёт `c = 0`. -/
theorem dbar_eq_zero_iff {c : Z3 → ℂ} :
    (∀ n, dbarSymbol n * c n = 0) ↔ c = 0 := by
  constructor
  · intro h
    funext n
    rcases mul_eq_zero.mp (h n) with h0 | hc
    · exact absurd h0 (dbarSymbol_ne_zero n)
    · exact hc
  · intro h n
    rw [h]
    simp

-- ============================================================================
-- Шаг 2: скалярный глобальный экспоненциальный множитель
-- ============================================================================

/-- Скалярный экспоненциальный множитель `E = exp (∂̄⁻¹ (-b))`. -/
def transportExp (b : Z3 → ℂ) (x : X) : ℂ :=
  Complex.exp (evalCGOSeries (dbarInverseCoeff (-b)) x)

/-- Отрицание сохраняет весовую суммируемость. -/
theorem weightedSummable_neg' {c : Z3 → ℂ} (hc : WeightedSummable c) :
    WeightedSummable (-c) := by
  unfold WeightedSummable at hc ⊢
  simpa using hc

/-- Глобальное скалярное уравнение переноса: `∂̄ E + b E = 0` поточечно. -/
theorem scalar_dbar_exponential_pde {b : Z3 → ℂ} (hb : WeightedSummable b) (x : X) :
    partialC 0 (fun y => transportExp b y) x
      + Complex.I * partialC 1 (fun y => transportExp b y) x
      + evalCGOSeries b x * transportExp b x = 0 := by
  have hb' : WeightedSummable (-b) := weightedSummable_neg' hb
  have h0 := partialC_exp hb' 0 x
  have h1 := partialC_exp hb' 1 x
  have hd := dbar_evalCGOSeries_eq hb' x
  have hsum : Summable fun n => ‖b n‖ := weightedSummable_norm hb
  have hneg : evalCGOSeries (-b) x = -evalCGOSeries b x :=
    evalCGOSeries_neg hsum x
  have hd' : partialC 0 (evalCGOSeries (dbarInverseCoeff (-b))) x
      + Complex.I * partialC 1 (evalCGOSeries (dbarInverseCoeff (-b))) x
      = evalCGOSeries (-b) x := hd
  simp only [transportExp]
  rw [h0, h1]
  calc Complex.exp (evalCGOSeries (dbarInverseCoeff (-b)) x)
        * partialC 0 (evalCGOSeries (dbarInverseCoeff (-b))) x
      + Complex.I * (Complex.exp (evalCGOSeries (dbarInverseCoeff (-b)) x)
        * partialC 1 (evalCGOSeries (dbarInverseCoeff (-b))) x)
      + evalCGOSeries b x * Complex.exp (evalCGOSeries (dbarInverseCoeff (-b)) x)
      = Complex.exp (evalCGOSeries (dbarInverseCoeff (-b)) x)
          * (partialC 0 (evalCGOSeries (dbarInverseCoeff (-b))) x
            + Complex.I * partialC 1 (evalCGOSeries (dbarInverseCoeff (-b))) x)
        + evalCGOSeries b x * Complex.exp (evalCGOSeries (dbarInverseCoeff (-b)) x) := by
        ring
    _ = 0 := by rw [hd', hneg]; ring

/-- Экспоненциальный множитель нигде не обращается в нуль. -/
theorem transportExp_ne_zero (b : Z3 → ℂ) (x : X) : transportExp b x ≠ 0 :=
  Complex.exp_ne_zero _

-- ============================================================================
-- Шаг 3: диагональный `4×4` случай — глобальное решение без малости
-- ============================================================================

/-- Диагональная матрица экспоненциальных множителей `M = diag (E_k)`. -/
def diagExp (b : Fin 4 → Z3 → ℂ) (x : X) : Matrix (Fin 4) (Fin 4) ℂ :=
  Matrix.diagonal fun k => transportExp (b k) x

/-- Определитель диагональной матрицы переноса отличен от нуля. -/
theorem diagExp_det_ne_zero (b : Fin 4 → Z3 → ℂ) (x : X) :
    (diagExp b x).det ≠ 0 := by
  rw [diagExp, Matrix.det_diagonal, Finset.prod_ne_zero_iff]
  intro k _
  exact transportExp_ne_zero (b k) x

/-- Поточечное уравнение переноса в диагональном `4×4` случае:
`∂̄ M + B M = 0` для `B = diag (b_k)`. -/
theorem diagExp_transport_pde (b : Fin 4 → Z3 → ℂ)
    (hb : ∀ k, WeightedSummable (b k)) (k l : Fin 4) (x : X) :
    partialC 0 (fun y => diagExp b y k l) x
      + Complex.I * partialC 1 (fun y => diagExp b y k l) x
      + ∑ i, (if k = i then evalCGOSeries (b k) x else 0) * diagExp b x i l = 0 := by
  have hsum : ∀ i, (if k = i then evalCGOSeries (b k) x else 0) * diagExp b x i l
      = if k = i then evalCGOSeries (b k) x * transportExp (b k) x
          * (if k = l then 1 else 0) else 0 := by
    intro i
    by_cases hki : k = i
    · subst hki
      by_cases hkl : k = l
      · simp [diagExp, Matrix.diagonal, hkl]
      · simp [diagExp, Matrix.diagonal, hkl]
    · simp [hki]
  have hpartial : partialC 0 (fun y => diagExp b y k l) x
        + Complex.I * partialC 1 (fun y => diagExp b y k l) x
      = (partialC 0 (fun y => transportExp (b k) y) x
          + Complex.I * partialC 1 (fun y => transportExp (b k) y) x)
        * (if k = l then 1 else 0) := by
    by_cases hkl : k = l
    · subst hkl
      have hfun : (fun y => diagExp b y k k) = fun y => transportExp (b k) y := by
        funext y
        simp [diagExp, Matrix.diagonal]
      rw [hfun]
      have hite : (if k = k then (1 : ℂ) else 0) = 1 := by simp
      rw [hite, mul_one]
    · have hfun : (fun y => diagExp b y k l) = fun _ => (0 : ℂ) := by
        funext y
        simp [diagExp, Matrix.diagonal, hkl]
      rw [hfun]
      have hite : (if k = l then (1 : ℂ) else 0) = 0 := by simp [hkl]
      rw [hite, mul_zero]
      simp [partialC]
  rw [hpartial, Finset.sum_congr rfl fun i _ => hsum i, Finset.sum_ite_eq]
  have hpde := scalar_dbar_exponential_pde (hb k) x
  by_cases hkl : k = l
  · subst hkl
    simpa using hpde
  · have hite : (if k = l then (1 : ℂ) else 0) = 0 := by simp [hkl]
    simp [hkl]

-- ============================================================================
-- Шаг 5: общая редукция к биективности транспортного оператора
-- ============================================================================

/-- Аффинный транспортный оператор `m ↦ m + ∂̄⁻¹ (B₊ m)`. -/
def transportMap (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) (m : Fin 4 → Fin 4 → WA1) :
    Fin 4 → Fin 4 → WA1 :=
  m + dbarInverseMat (matMulWA B hB m)

/-- **Общая редукция.** Если транспортный оператор `m ↦ m + ∂̄⁻¹(B₊ m)` биективен,
то глобальная матрица переноса `M = I₄ + m` существует, единственна и поточечно
удовлетворяет `(∂₀ + i ∂₁) M + B₊ M = 0`; условие малости `‖B₊‖ ≤ 1/4` при этом
не используется (оно нужно лишь как одно из достаточных условий биективности). -/
theorem transport_global_of_bijective (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖)
    (hbij : Function.Bijective (transportMap B hB)) :
    ∃! m : Fin 4 → Fin 4 → WA1,
      (m + dbarInverseMat (matMulWA B hB m) = -dbarInverseMat (perMat B hB)) ∧
      (∀ k j (x : X), partialC 0 (transportMatrix m k j) x
        + Complex.I * partialC 1 (transportMatrix m k j) x
        + evalCGOSeries (B k j) x
        + ∑ l, evalPerSeries (B k l) x * evalCGOSeries (coeff (m l j)) x = 0) := by
  obtain ⟨m, hm⟩ := hbij.2 (-dbarInverseMat (perMat B hB))
  refine ⟨m, ⟨hm, fun k j x => dbar_weighted_matrix4_pde B hB hm k j x⟩, ?_⟩
  intro m' hm'
  exact hbij.1 (hm'.1.trans hm.symm)

/-- Линейная часть транспортного оператора аддитивна. -/
theorem transportMap_sub (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) (x y : Fin 4 → Fin 4 → WA1) :
    transportMap B hB x - transportMap B hB y = transportMap B hB (x - y) := by
  unfold transportMap
  have h : (x + dbarInverseMat (matMulWA B hB x))
      - (y + dbarInverseMat (matMulWA B hB y))
      = (x - y) + (dbarInverseMat (matMulWA B hB x)
        - dbarInverseMat (matMulWA B hB y)) := by
    abel
  rw [h, dbarInverseMat_sub, matMulWA_sub]

/-- В малом случае транспортный оператор биективен: сжатие с константой `1/2`
даёт и неподвижную точку (сюръективность), и единственность (инъективность). -/
theorem transportMap_bijective_of_small (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖)
    (hCper : (∑ k, ∑ j, ∑' p, wPer p * ‖B k j p‖) ≤ 1 / 4) :
    Function.Bijective (transportMap B hB) := by
  have hlip : LipschitzWith ⟨1 / 2, by norm_num⟩
      (fun m : Fin 4 → Fin 4 → WA1 => dbarInverseMat (matMulWA B hB m)) :=
    lipschitz_dbarInverse_matMul B hB hCper
  constructor
  · intro x y hxy
    obtain ⟨z, hz, huniq⟩ := exists_unique_add_eq_of_lipschitz_half
      (fun m : Fin 4 → Fin 4 → WA1 => dbarInverseMat (matMulWA B hB m)) hlip
      (transportMap B hB x)
    have hx : x + dbarInverseMat (matMulWA B hB x) = transportMap B hB x := rfl
    have hy : y + dbarInverseMat (matMulWA B hB y) = transportMap B hB y := rfl
    rw [← hxy] at hy
    exact (huniq x hx).trans (huniq y hy).symm
  · intro rhs
    obtain ⟨m, hm, _⟩ := exists_unique_add_eq_of_lipschitz_half
      (fun m : Fin 4 → Fin 4 → WA1 => dbarInverseMat (matMulWA B hB m)) hlip rhs
    exact ⟨m, hm⟩

-- ============================================================================
-- Шаг 6: треугольные профили --- глобальная разрешимость без малости
-- ============================================================================

/-- Матрица `M` имеет нулевую полосу ширины `q`: `M i j = 0` при `j < i + q`. -/
def HasBand (q : ℕ) (M : Matrix (Fin 4) (Fin 4) (Z3 → ℂ)) : Prop :=
  ∀ (i j : Fin 4), (j : ℕ) < (i : ℕ) + q → M i j = 0

/-- Покомпонентное применение `D` к матрице. -/
def matD (D : (Z3 → ℂ) → (Z3 → ℂ)) (M : Matrix (Fin 4) (Fin 4) (Z3 → ℂ)) :
    Matrix (Fin 4) (Fin 4) (Z3 → ℂ) :=
  fun i j => D (M i j)

/-- Явная матрица переноса: `X = -D⁻¹N + D⁻¹(N D⁻¹N) - D⁻¹(N D⁻¹(N D⁻¹N))`. -/
def triX (_D : (Z3 → ℂ) → (Z3 → ℂ)) (dInv : (Z3 → ℂ) → (Z3 → ℂ))
    (N : Matrix (Fin 4) (Fin 4) (Z3 → ℂ)) : Matrix (Fin 4) (Fin 4) (Z3 → ℂ) :=
  -matD dInv N + matD dInv (N * matD dInv N)
    - matD dInv (N * matD dInv (N * matD dInv N))

/-- Полоса сохраняется при применении `D`, если `D 0 = 0`. -/
theorem hasBand_matD {D : (Z3 → ℂ) → (Z3 → ℂ)} (hD0 : D 0 = 0) {q : ℕ}
    {M : Matrix (Fin 4) (Fin 4) (Z3 → ℂ)} (hM : HasBand q M) : HasBand q (matD D M) := by
  intro i j h
  simp only [matD]
  rw [hM i j h, hD0]

/-- Полосы складываются при умножении матриц. -/
theorem hasBand_mul {q q' : ℕ} {M M' : Matrix (Fin 4) (Fin 4) (Z3 → ℂ)}
    (hM : HasBand q M) (hM' : HasBand q' M') : HasBand (q + q') (M * M') := by
  intro i j h
  rw [Matrix.mul_apply]
  apply Finset.sum_eq_zero
  intro k _
  by_cases hk : (k : ℕ) < (i : ℕ) + q
  · rw [hM i k hk, zero_mul]
  · rw [hM' k j (by omega), mul_zero]

/-- Полоса сохраняется при отрицании. -/
theorem hasBand_neg {q : ℕ} {M : Matrix (Fin 4) (Fin 4) (Z3 → ℂ)} (hM : HasBand q M) :
    HasBand q (-M) := by
  intro i j h
  simp only [Matrix.neg_apply]
  rw [hM i j h, neg_zero]

/-- Полоса `min q q'` сохраняется при сложении. -/
theorem hasBand_add {q q' : ℕ} {M M' : Matrix (Fin 4) (Fin 4) (Z3 → ℂ)}
    (hM : HasBand q M) (hM' : HasBand q' M') : HasBand (min q q') (M + M') := by
  intro i j h
  simp only [Matrix.add_apply]
  rw [hM i j (by omega), hM' i j (by omega), add_zero]

/-- Матрица с полосой `4` на `Fin 4` нулевая. -/
theorem eq_zero_of_hasBand_four {M : Matrix (Fin 4) (Fin 4) (Z3 → ℂ)} (hM : HasBand 4 M) :
    M = 0 := by
  funext i j n
  rw [hM i j (by omega)]
  simp

/-- `D` уничтожает `D⁻¹`: `D (D⁻¹ M) = M` покомпонентно. -/
theorem matD_matD_inv {D : (Z3 → ℂ) → (Z3 → ℂ)} {dInv : (Z3 → ℂ) → (Z3 → ℂ)}
    (hdInv : ∀ r, D (dInv r) = r) (M : Matrix (Fin 4) (Fin 4) (Z3 → ℂ)) :
    matD D (matD dInv M) = M := by
  funext i j
  exact hdInv (M i j)

/-- **Треугольный перенос без малости (абстрактная форма).**
Пусть `D` аддитивен, `D 0 = 0` и имеет правый обратный `dInv` с `dInv 0 = 0`.
Тогда для любой матрицы `N` с нулевой полосой ширины `1` уравнение
`D X + N X = -N` имеет решение `X` с полосой ширины `1`, и `det (1 + X) = 1`.
Используются только аддитивность `D` и конечная нильпотентность
верхнетреугольных матриц с нулевой диагональю (произведение четырёх таких
сомножителей нулевое по аргументу полос), никакой константы малости нет. -/
theorem triangular_transport_abstract
    (D : (Z3 → ℂ) → (Z3 → ℂ)) (hDadd : ∀ a b, D (a + b) = D a + D b) (hD0 : D 0 = 0)
    (dInv : (Z3 → ℂ) → (Z3 → ℂ)) (hdInv : ∀ r, D (dInv r) = r) (hdInv0 : dInv 0 = 0)
    (N : Matrix (Fin 4) (Fin 4) (Z3 → ℂ)) (hN : HasBand 1 N) :
    HasBand 1 (triX D dInv N) ∧
      matD D (triX D dInv N) + N * triX D dInv N = -N ∧ (1 + triX D dInv N).det = 1 := by
  have hDneg : ∀ a, D (-a) = -D a := by
    intro a
    have h : D (-a) + D a = 0 := by
      rw [← hDadd, neg_add_cancel, hD0]
    exact (eq_neg_iff_add_eq_zero).mpr h
  have hDsub : ∀ a b, D (a - b) = D a - D b := by
    intro a b
    rw [sub_eq_add_neg, hDadd, hDneg, sub_eq_add_neg]
  set X : Matrix (Fin 4) (Fin 4) (Z3 → ℂ) := triX D dInv N with hXdef
  have hN1 : HasBand 1 (matD dInv N) := hasBand_matD hdInv0 hN
  have hN2 : HasBand 2 (N * matD dInv N) := hasBand_mul hN hN1
  have hN2' : HasBand 2 (matD dInv (N * matD dInv N)) := hasBand_matD hdInv0 hN2
  have hN3 : HasBand 3 (N * matD dInv (N * matD dInv N)) := hasBand_mul hN hN2'
  have hN3' : HasBand 3 (matD dInv (N * matD dInv (N * matD dInv N))) :=
    hasBand_matD hdInv0 hN3
  have hXband : HasBand 1 X := by
    rw [hXdef]
    have h := hasBand_add (hasBand_neg hN1) (hasBand_add hN2' (hasBand_neg hN3'))
    simpa only [triX, sub_eq_add_neg, add_assoc, show min 1 (min 2 3) = 1 from by norm_num] using h
  have hXeq : matD D X + N * X = -N := by
    have hL3 : N * matD dInv (N * matD dInv (N * matD dInv N)) = 0 :=
      eq_zero_of_hasBand_four (hasBand_mul hN hN3')
    have hDX : matD D X = -N + N * matD dInv N
        - N * matD dInv (N * matD dInv N) := by
      rw [hXdef]
      simp only [triX]
      funext i j
      simp only [matD, Matrix.add_apply, Matrix.neg_apply, Matrix.sub_apply]
      rw [show D (-dInv (N i j) + dInv ((N * matD dInv N) i j)
            - dInv ((N * matD dInv (N * matD dInv N)) i j))
          = D (-dInv (N i j)) + D (dInv ((N * matD dInv N) i j))
            - D (dInv ((N * matD dInv (N * matD dInv N)) i j)) from by rw [hDsub, hDadd]]
      rw [hDneg, hdInv, hdInv, hdInv]
    have hNX : N * X = -(N * matD dInv N) + N * matD dInv (N * matD dInv N)
        - N * matD dInv (N * matD dInv (N * matD dInv N)) := by
      rw [hXdef]
      simp only [triX]
      rw [Matrix.mul_sub, Matrix.mul_add, Matrix.mul_neg]
    rw [hDX, hNX, hL3]
    abel
  have hXdet : (1 + X).det = 1 := by
    have htri : Matrix.IsUpperTriangular (1 + X) := by
      intro i j hji
      simp only [id_eq] at hji
      have h0 : X i j = 0 := hXband i j (by omega)
      simp only [Matrix.add_apply, Matrix.one_apply, h0]
      rw [ite_eq_right (by omega), add_zero]
    rw [Matrix.det_of_isUpperTriangular htri]
    apply Finset.prod_eq_one
    intro i _
    have h0 : X i i = 0 := hXband i i (by omega)
    simp [h0]
  subst X
  exact ⟨hXband, hXeq, hXdet⟩
/-- **Треугольный перенос на решётке `Z3`:** конкретный случай `D = dbarSymbol •`
с правым обратным `dbarInverseCoeff`. -/
theorem triangular_transport_lattice
    (N : Matrix (Fin 4) (Fin 4) (Z3 → ℂ)) (hN : HasBand 1 N) :
    HasBand 1 (triX (fun c n => dbarSymbol n * c n) dbarInverseCoeff N) ∧
      matD (fun c n => dbarSymbol n * c n)
          (triX (fun c n => dbarSymbol n * c n) dbarInverseCoeff N)
        + N * triX (fun c n => dbarSymbol n * c n) dbarInverseCoeff N = -N ∧
      (1 + triX (fun c n => dbarSymbol n * c n) dbarInverseCoeff N).det = 1 := by
  refine triangular_transport_abstract (fun c n => dbarSymbol n * c n) ?_ ?_
    dbarInverseCoeff (fun r => funext fun n => dbar_apply_inverse r n) ?_ N hN
  · intro a b
    funext n
    simp only [Pi.add_apply, mul_add]
  · funext n
    simp
  · funext n
    simp [dbarInverseCoeff]

-- ============================================================================
-- Шаг 7: весовые пространства `WA s` и весовой треугольный перенос
-- ============================================================================

/-- Семейство весов `wAntiS s n = 2^s (1 + |k(n)|²)^s`. При `s = 2` это `wAnti`,
при `s = 3` --- `wAnti3` из `WKBTransportChain.lean`. -/
def wAntiS (s : ℕ) (n : Z3) : ℝ := 2 ^ s * (1 + kSq n) ^ s

@[simp] theorem wAntiS_two (n : Z3) : wAntiS 2 n = wAnti n := by
  rw [wAntiS, wAnti]
  norm_num

@[simp] theorem wAntiS_three (n : Z3) : wAntiS 3 n = wAnti3 n := by
  rw [wAntiS, wAnti3]
  norm_num

theorem wAntiS_pos (s : ℕ) (n : Z3) : 0 < wAntiS s n := by
  rw [wAntiS]
  have h2 : (0 : ℝ) < (1 + kSq n) ^ s := pow_pos (by linarith [kSq_nonneg n]) s
  positivity

theorem wAntiS_nonneg (s : ℕ) (n : Z3) : 0 ≤ wAntiS s n := (wAntiS_pos s n).le

theorem wAntiS_one_le (s : ℕ) (n : Z3) : 1 ≤ wAntiS s n := by
  rw [wAntiS]
  have h1 : (1 : ℝ) ≤ 2 ^ s := one_le_pow₀ (by norm_num)
  have h2 : (1 : ℝ) ≤ (1 + kSq n) ^ s := one_le_pow₀ (by linarith [kSq_nonneg n])
  calc (1 : ℝ) = 1 * 1 := by norm_num
    _ ≤ 2 ^ s * (1 + kSq n) ^ s := by gcongr

theorem wAntiS_succ (s : ℕ) (n : Z3) :
    wAntiS (s + 1) n = 2 * (1 + kSq n) * wAntiS s n := by
  rw [wAntiS, wAntiS, pow_succ, pow_succ]
  ring

/-- Весовое пространство коэффициентов `WA s`: `c ∈ WA s`, если
`∑ 2^s (1 + |k(n)|²)^s ‖c n‖ < ∞`. Оформлено предикатом (а не `Subring`),
поскольку поточечная константа `1` не суммируема с весом. -/
def WA (s : ℕ) (c : Z3 → ℂ) : Prop := Summable fun n => wAntiS s n * ‖c n‖

theorem WA_zero (s : ℕ) : WA s 0 := by
  simp [WA]

theorem WA_neg {s : ℕ} {c : Z3 → ℂ} (hc : WA s c) : WA s (-c) := by
  rw [WA] at hc ⊢
  simpa only [Pi.neg_apply, norm_neg] using hc

theorem WA_add {s : ℕ} {a b : Z3 → ℂ} (ha : WA s a) (hb : WA s b) : WA s (a + b) := by
  rw [WA] at ha hb ⊢
  refine Summable.of_nonneg_of_le (fun n => mul_nonneg (wAntiS_nonneg s n) (norm_nonneg _))
    (fun n => ?_) (ha.add hb)
  calc wAntiS s n * ‖(a + b) n‖ = wAntiS s n * ‖a n + b n‖ := by rw [Pi.add_apply]
    _ ≤ wAntiS s n * (‖a n‖ + ‖b n‖) := by
        exact mul_le_mul_of_nonneg_left (norm_add_le _ _) (wAntiS_nonneg s n)
    _ = wAntiS s n * ‖a n‖ + wAntiS s n * ‖b n‖ := by ring

theorem WA_smul {s : ℕ} (c : ℂ) {a : Z3 → ℂ} (ha : WA s a) : WA s (c • a) := by
  rw [WA] at ha ⊢
  refine Summable.of_nonneg_of_le (fun n => mul_nonneg (wAntiS_nonneg s n) (norm_nonneg _))
    (fun n => ?_) (ha.mul_left ‖c‖)
  rw [Pi.smul_apply, norm_smul]
  exact le_of_eq (by ring)

theorem WA_mul {s : ℕ} {a b : Z3 → ℂ} (ha : WA s a) (hb : WA s b) : WA s (a * b) := by
  rw [WA] at ha hb ⊢
  set C : ℝ := ∑' n, wAntiS s n * ‖b n‖ with hC
  have hbC : ∀ n, ‖b n‖ ≤ C := by
    intro n
    have h0 : 0 ≤ wAntiS s n * ‖b n‖ := mul_nonneg (wAntiS_nonneg s n) (norm_nonneg _)
    calc ‖b n‖ = 1 * ‖b n‖ := (one_mul _).symm
      _ ≤ wAntiS s n * ‖b n‖ :=
          mul_le_mul_of_nonneg_right (wAntiS_one_le s n) (norm_nonneg _)
      _ ≤ C := by
          simpa using hb.sum_le_tsum {n} (fun m _ =>
            mul_nonneg (wAntiS_nonneg s m) (norm_nonneg _))
  refine Summable.of_nonneg_of_le (fun n => mul_nonneg (wAntiS_nonneg s n) (norm_nonneg _))
    (fun n => ?_) (ha.mul_left C)
  rw [Pi.mul_apply, norm_mul]
  calc wAntiS s n * (‖a n‖ * ‖b n‖) = (wAntiS s n * ‖a n‖) * ‖b n‖ := by ring
    _ ≤ (wAntiS s n * ‖a n‖) * C :=
        mul_le_mul_of_nonneg_left (hbC n) (mul_nonneg (wAntiS_nonneg s n) (norm_nonneg _))
    _ = C * (wAntiS s n * ‖a n‖) := by ring

/-- Умножение на обратный символ `d(n)^{-1}` сохраняет `WA s` при любом `s`. -/
theorem WA_dbarInverse {s : ℕ} {c : Z3 → ℂ} (hc : WA s c) : WA s (dbarInverseCoeff c) := by
  rw [WA] at hc ⊢
  refine Summable.of_nonneg_of_le (fun n => mul_nonneg (wAntiS_nonneg s n) (norm_nonneg _))
    (fun n => ?_) (hc.mul_left 2)
  rw [dbarInverseCoeff, norm_mul]
  calc wAntiS s n * (‖(dbarSymbol n)⁻¹‖ * ‖c n‖)
      ≤ wAntiS s n * (2 * ‖c n‖) :=
        mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_right (dbarSymbol_inv_norm_le_two n) (norm_nonneg _))
          (wAntiS_nonneg s n)
    _ = 2 * (wAntiS s n * ‖c n‖) := by ring

/-- Модуль символа `∂̄` растёт не быстрее веса: `|d(n)| ≤ 1 + |k(n)|²`. -/
theorem norm_dbarSymbol_le_one_add_kSq (n : Z3) : ‖dbarSymbol n‖ ≤ 1 + kSq n := by
  have hk0 : kVec n 0 ^ 2 ≤ kSq n :=
    Finset.single_le_sum (fun i _ => sq_nonneg (kVec n i)) (Finset.mem_univ 0)
  have hk1 : kVec n 1 ^ 2 ≤ kSq n :=
    Finset.single_le_sum (fun i _ => sq_nonneg (kVec n i)) (Finset.mem_univ 1)
  have hK0 : 0 ≤ kSq n := kSq_nonneg n
  have hsq : ‖dbarSymbol n‖ ^ 2 = kVec n 0 ^ 2 + kVec n 1 ^ 2 := by
    rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply, dbarSymbol_re, dbarSymbol_im]
    ring
  nlinarith [norm_nonneg (dbarSymbol n)]

/-- Умножение на `dbarSymbol` понижает степень веса на единицу. -/
theorem WA_dbarSymbol {s : ℕ} {c : Z3 → ℂ} (hc : WA (s + 1) c) :
    WA s (fun n => dbarSymbol n * c n) := by
  rw [WA] at hc ⊢
  refine Summable.of_nonneg_of_le (fun n => mul_nonneg (wAntiS_nonneg s n) (norm_nonneg _))
    (fun n => ?_) (hc.mul_left 1)
  rw [norm_mul]
  calc wAntiS s n * (‖dbarSymbol n‖ * ‖c n‖)
      ≤ wAntiS s n * ((1 + kSq n) * ‖c n‖) :=
        mul_le_mul_of_nonneg_left
          (mul_le_mul_of_nonneg_right (norm_dbarSymbol_le_one_add_kSq n) (norm_nonneg _))
          (wAntiS_nonneg s n)
    _ ≤ wAntiS (s + 1) n * ‖c n‖ := by
        rw [wAntiS_succ]
        have h1 : (0 : ℝ) ≤ 1 + kSq n := by linarith [kSq_nonneg n]
        have h2 : (0 : ℝ) ≤ wAntiS s n := wAntiS_nonneg s n
        have h3 : (0 : ℝ) ≤ wAntiS s n * (1 + kSq n) := mul_nonneg h2 h1
        have h4 : (0 : ℝ) ≤ wAntiS s n * (1 + kSq n) * ‖c n‖ :=
          mul_nonneg h3 (norm_nonneg _)
        nlinarith [h4]
    _ = 1 * (wAntiS (s + 1) n * ‖c n‖) := by ring

/-- Конечная сумма элементов `WA s` лежит в `WA s`. -/
theorem WA_sum {s : ℕ} {ι : Type*} (t : Finset ι) {f : ι → Z3 → ℂ}
    (hf : ∀ i ∈ t, WA s (f i)) : WA s (t.sum f) := by
  classical
  induction t using Finset.induction_on with
  | empty => simpa using WA_zero s
  | insert a t ha ih =>
      rw [Finset.sum_insert ha]
      exact WA_add (hf a (Finset.mem_insert_self a t))
        (ih fun i hi => hf i (Finset.mem_insert_of_mem hi))

/-- Матричное произведение сохраняет `WA s` поэлементно. -/
theorem WA_matMul {s : ℕ} {M M' : Matrix (Fin 4) (Fin 4) (Z3 → ℂ)}
    (hM : ∀ i j, WA s (M i j)) (hM' : ∀ i j, WA s (M' i j)) (i j : Fin 4) :
    WA s ((M * M') i j) := by
  rw [Matrix.mul_apply]
  exact WA_sum Finset.univ fun k _ => WA_mul (hM i k) (hM' k j)

/-- Все элементы явной матрицы `triX` лежат в `WA s`, если `N` лежит в `WA s`. -/
theorem WA_triX {s : ℕ} {N : Matrix (Fin 4) (Fin 4) (Z3 → ℂ)}
    (hN : ∀ i j, WA s (N i j)) (i j : Fin 4) :
    WA s (triX (fun c n => dbarSymbol n * c n) dbarInverseCoeff N i j) := by
  have hA : WA s (matD dbarInverseCoeff N i j) := WA_dbarInverse (hN i j)
  have hB : WA s (matD dbarInverseCoeff (N * matD dbarInverseCoeff N) i j) :=
    WA_dbarInverse (WA_matMul hN (fun k l => WA_dbarInverse (hN k l)) i j)
  have hC : WA s (matD dbarInverseCoeff
      (N * matD dbarInverseCoeff (N * matD dbarInverseCoeff N)) i j) :=
    WA_dbarInverse (WA_matMul hN (fun k l =>
      WA_dbarInverse (WA_matMul hN (fun r t => WA_dbarInverse (hN r t)) k l)) i j)
  have h := WA_add (WA_add (WA_neg hA) hB) (WA_neg hC)
  rw [triX, sub_eq_add_neg]
  exact h

/-- **Весовой треугольный перенос.** Для треугольной `B₊` с элементами в `WA s`
явная матрица `M = I₄ + X` имеет элементы в `WA s`, `det M = 1` и решает
`D X + B₊ X = -B₊` в матричной алгебре коэффициентов; малость не используется. -/
theorem triangular_transport_weighted (s : ℕ)
    (N : Matrix (Fin 4) (Fin 4) (Z3 → ℂ)) (hN : ∀ i j, WA s (N i j))
    (hband : HasBand 1 N) :
    (∀ i j, WA s (triX (fun c n => dbarSymbol n * c n) dbarInverseCoeff N i j)) ∧
      HasBand 1 (triX (fun c n => dbarSymbol n * c n) dbarInverseCoeff N) ∧
      matD (fun c n => dbarSymbol n * c n)
          (triX (fun c n => dbarSymbol n * c n) dbarInverseCoeff N)
        + N * triX (fun c n => dbarSymbol n * c n) dbarInverseCoeff N = -N ∧
      (1 + triX (fun c n => dbarSymbol n * c n) dbarInverseCoeff N).det = 1 :=
  ⟨WA_triX hN, triangular_transport_lattice N hband⟩

-- ============================================================================
-- Шаг 8: нулевая мода --- почему на антипериодической решётке `∂̄` обратим
-- ============================================================================

/-- Символ `∂̄` в «нулевой моде» антипериодической решётки: `d(0) = i/2`. -/
theorem dbarSymbol_zero : dbarSymbol 0 = Complex.I / 2 := by
  have h0 : kVec (0 : Z3) 0 = 1 / 2 := by rw [kVec_zero]; norm_num
  have h1 : kVec (0 : Z3) 1 = 0 := by rw [kVec_one]; norm_num
  rw [dbarSymbol, h0, h1]
  norm_num
  ring

/-- На антипериодической решётке нулевая мода не является ядром `∂̄`: `d(0) ≠ 0`. -/
theorem dbarSymbol_zero_ne_zero : dbarSymbol 0 ≠ 0 := by
  rw [dbarSymbol_zero]
  exact div_ne_zero Complex.I_ne_zero (by norm_num)

/-- Символ `∂̄` в периодическом секторе: `p(p) = i p₀ - p₁`. -/
def pSymbol (p : Z3) : ℂ := Complex.I * (pVec p 0) - (pVec p 1)

/-- В периодическом секторе нулевая мода даёт ядро `∂̄` (константы), поэтому
периодические матрицы подаются в антипериодическое пространство через
масштабирование `wAnti`, а среднее вычитается. -/
theorem pSymbol_zero : pSymbol 0 = 0 := by
  have h0 : pVec (0 : Z3) 0 = 0 := by rw [pVec_zero]; norm_num
  have h1 : pVec (0 : Z3) 1 = 0 := by rw [pVec_one]; norm_num
  rw [pSymbol, h0, h1]
  norm_num

-- ============================================================================
-- Шаг 9: конечномерный определитель --- `det (1 + m) ≠ 0` при доминировании строк
-- ============================================================================

theorem det_one_add_ne_zero_of_row_sum_lt_one {ι : Type*} [Fintype ι] [DecidableEq ι]
    {m : Matrix ι ι ℂ} (h : ∀ i, ∑ j, ‖m i j‖ < 1) : (1 + m).det ≠ 0 := by
  intro hdet
  obtain ⟨v, hv0, hv⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hdet
  have hex : ∃ i, v i ≠ 0 := by
    by_contra h'
    push Not at h'
    exact hv0 (funext h')
  obtain ⟨i0, hi0⟩ := hex
  have hne : (Finset.univ : Finset ι).Nonempty := ⟨i0, Finset.mem_univ i0⟩
  obtain ⟨i, -, hi⟩ := Finset.exists_max_image (Finset.univ : Finset ι) (fun i => ‖v i‖) hne
  have hpos : 0 < ‖v i‖ := lt_of_lt_of_le (norm_pos_iff.mpr hi0) (hi i0 (Finset.mem_univ i0))
  have hcoord : v i + ∑ j, m i j * v j = 0 := by
    have h := congrFun hv i
    simp only [Matrix.mulVec, dotProduct, Matrix.add_apply, Matrix.one_apply,
      Pi.zero_apply, add_mul] at h
    rw [Finset.sum_add_distrib] at h
    have h1 : ∑ j, (if i = j then (1 : ℂ) else 0) * v j = v i := by
      rw [show (∑ j, (if i = j then (1 : ℂ) else 0) * v j)
          = ∑ j, (if i = j then v j else 0) from
        Finset.sum_congr rfl fun j _ => by split_ifs <;> simp]
      simp
    rw [h1] at h
    exact h
  have hnorm : ‖v i‖ ≤ (∑ j, ‖m i j‖) * ‖v i‖ := by
    have hvs : v i = -(∑ j, m i j * v j) := eq_neg_of_add_eq_zero_left hcoord
    calc ‖v i‖ = ‖∑ j, m i j * v j‖ := by rw [hvs, norm_neg]
      _ ≤ ∑ j, ‖m i j * v j‖ := norm_sum_le _ _
      _ ≤ ∑ j, ‖m i j‖ * ‖v i‖ := by
          refine Finset.sum_le_sum fun j _ => ?_
          rw [norm_mul]
          exact mul_le_mul_of_nonneg_left (hi j (Finset.mem_univ j)) (norm_nonneg _)
      _ = (∑ j, ‖m i j‖) * ‖v i‖ := (Finset.sum_mul _ _ _).symm
  have hlt : (∑ j, ‖m i j‖) * ‖v i‖ < ‖v i‖ := by
    calc (∑ j, ‖m i j‖) * ‖v i‖ < 1 * ‖v i‖ := by
          exact mul_lt_mul_of_pos_right (h i) hpos
      _ = ‖v i‖ := one_mul _
  linarith

/-- Для `4×4`-матриц достаточно равномерной оценки элементов: `4 c < 1`. -/
theorem det_one_add_ne_zero_of_entry_norm_le {m : Matrix (Fin 4) (Fin 4) ℂ} {c : ℝ}
    (h : ∀ i j, ‖m i j‖ ≤ c) (hc : 4 * c < 1) : (1 + m).det ≠ 0 := by
  refine det_one_add_ne_zero_of_row_sum_lt_one fun i => ?_
  calc ∑ j, ‖m i j‖ ≤ ∑ _j : Fin 4, c := Finset.sum_le_sum fun j _ => h i j
    _ = 4 * c := by simp [Finset.sum_const]
    _ < 1 := hc

-- ============================================================================
-- Шаг 10: нулевая мода и контрпример к неограниченной обратимости
-- ============================================================================

/-- Значение коэффициента в нулевой моде `n = 0`. -/
def zeroMode (u : WA1) : ℂ := coeff u 0

/-- Единичный нулевой мод: коэффициенты `δ₀`. -/
def deltaZeroWA1 : WA1 := toWA1 (fun n => if n = 0 then 1 else 0) (by
  have h : (fun n : Z3 => wAnti n * ‖(if n = 0 then (1 : ℂ) else 0)‖)
      = fun n => if n = 0 then wAnti 0 else 0 := by
    funext n
    by_cases hn : n = 0 <;> simp [hn]
  rw [h]
  exact (hasSum_single 0 (fun b hb => by simp [hb])).summable)

/-- Коэффициенты единичного нулевого мода: `δ₀`. -/
theorem coeff_deltaZeroWA1 (n : Z3) : coeff deltaZeroWA1 n = if n = 0 then 1 else 0 := by
  show coeff (toWA1 (fun n => if n = 0 then (1 : ℂ) else 0) _) n = _
  rw [coeff_toWA1]

/-- Нулевая мода единичного нулевого мода равна единице. -/
theorem zeroMode_deltaZeroWA1 : zeroMode deltaZeroWA1 = 1 := by
  rw [zeroMode, coeff_deltaZeroWA1]
  simp

/-- Контрпример: постоянная матрица `B = -d(0) • 1`, где `d(0) = i/2`. -/
def BCrit : Fin 4 → Fin 4 → Z3 → ℂ :=
  fun k j p => if p = 0 then (if k = j then -dbarSymbol 0 else 0) else 0

/-- Значение контрпримера в нулевой моде. -/
theorem BCrit_zero (k j : Fin 4) :
    BCrit k j 0 = if k = j then -dbarSymbol 0 else 0 := by
  simp [BCrit]

/-- Контрпример имеет конечный носитель, поэтому весово суммируем. -/
theorem summable_wPer_BCrit (k j : Fin 4) : Summable fun p => wPer p * ‖BCrit k j p‖ := by
  have h : (fun p => wPer p * ‖BCrit k j p‖)
      = fun p => if p = 0 then wPer 0 * ‖(if k = j then -dbarSymbol 0 else 0)‖ else 0 := by
    funext p
    by_cases hp : p = 0 <;> simp [BCrit, hp]
  rw [h]
  exact (hasSum_single 0 (fun b hb => by simp [hb])).summable

/-- Свёртка с контрпримером: умножение на `-d(0)` по диагонали. -/
theorem convPerAnti_BCrit (k j : Fin 4) (c : Z3 → ℂ) (n : Z3) :
    convPerAnti (BCrit k j) c n = (if k = j then -dbarSymbol 0 * c n else 0) := by
  rw [convPerAnti]
  have hfun : (fun p => BCrit k j p * c (n - p))
      = fun p => if p = 0 then (if k = j then -dbarSymbol 0 * c n else 0) else 0 := by
    funext p
    by_cases hp : p = 0
    · subst hp
      simp [BCrit]
    · simp [BCrit, hp]
  rw [hfun, tsum_ite_eq]

/-- Действие `convWA` контрпримера на коэффициенты. -/
theorem coeff_convWA_BCrit (u : WA1) (k j : Fin 4) (n : Z3) :
    coeff (convWA (BCrit k j) (summable_wPer_BCrit k j) u) n
      = (if k = j then -dbarSymbol 0 * coeff u n else 0) := by
  rw [convWA, coeff_toWA1]
  exact convPerAnti_BCrit k j (coeff u) n

/-- Матричное умножение на контрпример: `-d(0)` по диагонали. -/
theorem coeff_matMulWA_BCrit (m : Fin 4 → Fin 4 → WA1) (k j : Fin 4) (n : Z3) :
    coeff (matMulWA BCrit summable_wPer_BCrit m k j) n
      = -dbarSymbol 0 * coeff (m k j) n := by
  rw [matMulWA]
  simp only [coeff_sum, Finset.sum_apply]
  rw [show (∑ l, coeff (convWA (BCrit k l) (summable_wPer_BCrit k l) (m l j)) n)
      = ∑ l, (if k = l then -dbarSymbol 0 * coeff (m l j) n else 0) from
    Finset.sum_congr rfl fun l _ => coeff_convWA_BCrit (m l j) k l n]
  rw [Finset.sum_ite_eq]
  simp

/-- Нулевая мода транспортного оператора для `B = -d(0)` равна нулю:
конечномерная матрица `1 + d(0)^{-1} B(0) = 0` вырождена. -/
theorem coeff_transportMap_BCrit_zero (m : Fin 4 → Fin 4 → WA1) (k j : Fin 4) :
    coeff (transportMap BCrit summable_wPer_BCrit m k j) 0 = 0 := by
  have h1 : transportMap BCrit summable_wPer_BCrit m k j
      = m k j + dbarInverseWA (matMulWA BCrit summable_wPer_BCrit m k j) := rfl
  rw [h1, coeff_add, Pi.add_apply, coeff_dbarInverseWA, coeff_matMulWA_BCrit]
  have h0 : dbarSymbol 0 ≠ 0 := dbarSymbol_ne_zero 0
  have h2 : (dbarSymbol 0)⁻¹ * (-dbarSymbol 0) = -1 := by
    rw [mul_neg, inv_mul_cancel₀ h0]
  rw [← mul_assoc, h2]
  ring

/-- Уравнение переноса с `B = -d(0)` неразрешимо: нулевая мода правой части
`-d(0)^{-1} B(0) = 1` не равна нулю, а нулевая мода левой части равна нулю
для любого `m`. Это конечномерная (нулевая мода) обструкция. -/
theorem transportMap_BCrit_not_surjective :
    ¬ Function.Surjective (transportMap BCrit summable_wPer_BCrit) := by
  intro hsurj
  obtain ⟨m, hm⟩ := hsurj (fun k j => if k = j then deltaZeroWA1 else 0)
  have h00 : coeff (transportMap BCrit summable_wPer_BCrit m 0 0) 0
      = coeff ((fun k j => if k = j then deltaZeroWA1 else 0) 0 0) 0 :=
    congrArg (fun u : Fin 4 → Fin 4 → WA1 => coeff (u 0 0) 0) hm
  rw [coeff_transportMap_BCrit_zero] at h00
  have hright : coeff ((fun k j => if k = j then deltaZeroWA1 else 0) 0 0) 0 = 1 := by
    simp [coeff_deltaZeroWA1]
  rw [hright] at h00
  exact zero_ne_one h00

/-- Символ `∂̄` совпадает с `d(0) = i/2` ровно на оси `n₂` (при `n₀ = n₁ = 0`). -/
theorem dbarSymbol_eq_zero_iff (n : Z3) :
    dbarSymbol n = dbarSymbol 0 ↔ n.1 = 0 ∧ n.2.1 = 0 := by
  constructor
  · intro h
    have him : (dbarSymbol n).im = (dbarSymbol 0).im := by rw [h]
    have hre : (dbarSymbol n).re = (dbarSymbol 0).re := by rw [h]
    simp only [dbarSymbol_im, dbarSymbol_re, kVec_zero, kVec_one] at him hre
    have hz0 : (((0 : Z3).1 : ℤ) : ℝ) = 0 := by norm_num
    have hz1 : (((0 : Z3).2.1 : ℤ) : ℝ) = 0 := by norm_num
    rw [hz0] at him
    rw [hz1] at hre
    constructor
    · have h' : (n.1 : ℝ) = 0 := by linarith
      exact_mod_cast h'
    · have h' : (n.2.1 : ℝ) = 0 := by linarith
      exact_mod_cast h'
  · rintro ⟨h0, h1⟩
    apply Complex.ext
    · rw [dbarSymbol_re, dbarSymbol_re, kVec_one, kVec_one, h1]
      norm_num
    · rw [dbarSymbol_im, dbarSymbol_im, kVec_zero, kVec_zero, h0]
      norm_num

/-- Ядро транспортного оператора при `B = -d(0)` содержит все `m`,
сосредоточенные на оси `n₂`: вырождение бесконечномерно. -/
theorem transportMap_BCrit_eq_zero_of_axisSupported
    (m : Fin 4 → Fin 4 → WA1) (hm : ∀ k j n, (n.1 ≠ 0 ∨ n.2.1 ≠ 0) → m k j n = 0) :
    transportMap BCrit summable_wPer_BCrit m = 0 := by
  have hcoeff : ∀ k j, coeff (transportMap BCrit summable_wPer_BCrit m k j) = 0 := by
    intro k j
    funext n
    have h1 : transportMap BCrit summable_wPer_BCrit m k j
        = m k j + dbarInverseWA (matMulWA BCrit summable_wPer_BCrit m k j) := rfl
    rw [h1, coeff_add, Pi.add_apply, coeff_dbarInverseWA, coeff_matMulWA_BCrit]
    by_cases hn : n.1 = 0 ∧ n.2.1 = 0
    · have hd : dbarSymbol n = dbarSymbol 0 := (dbarSymbol_eq_zero_iff n).mpr hn
      have h2 : (dbarSymbol n)⁻¹ * (-dbarSymbol n) = -1 := by
        rw [mul_neg, inv_mul_cancel₀ (dbarSymbol_ne_zero n)]
      rw [← hd, ← mul_assoc, h2]
      simp
    · have hout : n.1 ≠ 0 ∨ n.2.1 ≠ 0 := by tauto
      have hm0 : coeff (m k j) n = 0 := by
        rw [coeff_apply, hm k j n hout, mul_zero]
      simp [hm0]
  funext k j
  apply lp.ext
  funext n
  rw [← wAnti_mul_coeff (transportMap BCrit summable_wPer_BCrit m k j) n, hcoeff k j]
  simp

/-- Полное описание ядра при `B = -d(0)`: это ровно `m`, сосредоточенные на оси `n₂`. -/
theorem transportMap_BCrit_eq_zero_iff (m : Fin 4 → Fin 4 → WA1) :
    transportMap BCrit summable_wPer_BCrit m = 0
      ↔ ∀ k j n, (n.1 ≠ 0 ∨ n.2.1 ≠ 0) → m k j n = 0 := by
  refine ⟨?_, transportMap_BCrit_eq_zero_of_axisSupported m⟩
  intro hm k j n hn
  have h1 : transportMap BCrit summable_wPer_BCrit m k j
      = m k j + dbarInverseWA (matMulWA BCrit summable_wPer_BCrit m k j) := rfl
  have hc := congrArg (fun u : Fin 4 → Fin 4 → WA1 => coeff (u k j) n) hm
  rw [h1, coeff_add, Pi.add_apply, coeff_dbarInverseWA, coeff_matMulWA_BCrit] at hc
  have hdn : dbarSymbol n ≠ dbarSymbol 0 := by
    intro h
    rcases (dbarSymbol_eq_zero_iff n).mp h with ⟨a, b⟩
    rcases hn with h' | h'
    · exact h' a
    · exact h' b
  have hdom : dbarSymbol n ≠ 0 := dbarSymbol_ne_zero n
  have hzero : coeff ((0 : Fin 4 → Fin 4 → WA1) k j) n = 0 := by
    simp [coeff_apply]
  rw [hzero] at hc
  have hc' : coeff (m k j) n * (1 - dbarSymbol 0 * (dbarSymbol n)⁻¹) = 0 := by
    calc coeff (m k j) n * (1 - dbarSymbol 0 * (dbarSymbol n)⁻¹)
        = coeff (m k j) n + (dbarSymbol n)⁻¹ * (-dbarSymbol 0 * coeff (m k j) n) := by ring
      _ = 0 := hc
  have hfac : (1 - dbarSymbol 0 * (dbarSymbol n)⁻¹) ≠ 0 := by
    intro h
    apply hdn
    have h' : (1 : ℂ) = dbarSymbol 0 * (dbarSymbol n)⁻¹ := sub_eq_zero.mp h
    calc dbarSymbol n = 1 * dbarSymbol n := (one_mul _).symm
      _ = (dbarSymbol 0 * (dbarSymbol n)⁻¹) * dbarSymbol n := by rw [h']
      _ = dbarSymbol 0 := by rw [mul_assoc, inv_mul_cancel₀ hdom, mul_one]
  have hc0 : coeff (m k j) n = 0 := by
    rcases mul_eq_zero.mp hc' with h | h
    · exact h
    · exact absurd h hfac
  rw [coeff_apply] at hc0
  rcases mul_eq_zero.mp hc0 with h | h
  · have h' : (wAnti n)⁻¹ = 0 := by exact_mod_cast h
    exact absurd h' (inv_ne_zero (wAnti_pos n).ne')
  · exact h

/-- Единичный нулевой мод ненулевой. -/
theorem deltaZeroWA1_ne_zero : deltaZeroWA1 ≠ 0 := by
  intro h
  have hc := congrFun (congrArg coeff h) 0
  rw [coeff_deltaZeroWA1] at hc
  have h0 : coeff (0 : WA1) 0 = 0 := by
    simp [coeff_apply]
  rw [h0] at hc
  exact one_ne_zero hc

/-- Транспортный оператор при `B = -d(0)` не инъективен (бесконечномерное ядро). -/
theorem transportMap_BCrit_not_injective :
    ¬ Function.Injective (transportMap BCrit summable_wPer_BCrit) := by
  classical
  intro hinj
  have hne : (fun (k j : Fin 4) => if k = j then deltaZeroWA1 else (0 : WA1)) ≠ 0 := by
    intro h
    have h1 := congrFun (congrFun h 0) 0
    exact deltaZeroWA1_ne_zero (by simpa using h1)
  have h0 : transportMap BCrit summable_wPer_BCrit
      (fun k j => if k = j then deltaZeroWA1 else 0)
      = transportMap BCrit summable_wPer_BCrit 0 := by
    have h1 : transportMap BCrit summable_wPer_BCrit
        (fun k j => if k = j then deltaZeroWA1 else 0) = 0 :=
      transportMap_BCrit_eq_zero_of_axisSupported _ fun k j n hn => by
        by_cases hkj : k = j
        · subst hkj
          rw [ite_eq_left rfl]
          have hn0 : n ≠ 0 := by
            rintro rfl
            simp at hn
          show deltaZeroWA1 n = 0
          rw [deltaZeroWA1]
          simp [toWA1, hn0]
        · simp [hkj]
    have h2 : transportMap BCrit summable_wPer_BCrit 0 = 0 := by
      unfold transportMap
      rw [matMulWA_zero, dbarInverseMat_zero, add_zero]
    rw [h1, h2]
  exact hne (hinj h0)

theorem coeff_matMulWA (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) (m : Fin 4 → Fin 4 → WA1)
    (k j : Fin 4) :
    coeff (matMulWA B hB m k j) = ∑ l, convPerAnti (B k l) (coeff (m l j)) := by
  simp only [matMulWA]
  rw [coeff_sum]
  exact Finset.sum_congr rfl fun l _ => by rw [convWA, coeff_toWA1]

-- ============================================================================
-- Шаг 11: арифметика весов и весовое произведение
-- ============================================================================

/-- Вес мультипликативен по показателю: `wAntiS (s + t) = wAntiS s * wAntiS t`. -/
theorem wAntiS_add (s t : ℕ) (n : Z3) :
    wAntiS (s + t) n = wAntiS s n * wAntiS t n := by
  rw [wAntiS, wAntiS, wAntiS, pow_add, pow_add]
  ring

/-- Вес монотонен по показателю. -/
theorem wAntiS_mono {s t : ℕ} (hst : s ≤ t) (n : Z3) : wAntiS s n ≤ wAntiS t n := by
  rw [wAntiS, wAntiS]
  have h1 : (2 : ℝ) ^ s ≤ 2 ^ t := pow_le_pow_right₀ (by norm_num) hst
  have h0 : (1 : ℝ) ≤ 1 + kSq n := by linarith [kSq_nonneg n]
  have h2 : (1 + kSq n) ^ s ≤ (1 + kSq n) ^ t := pow_le_pow_right₀ h0 hst
  exact mul_le_mul h1 h2 (by positivity) (by positivity)

/-- Сумма квадратов координат периодического вектора неотрицательна. -/
theorem pVec_sq_sum_nonneg (p : Z3) : 0 ≤ ∑ i, pVec p i ^ 2 :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

/-- Квадрат модуля `k`-вектора при сложении:
`|k(p+q)|² ≤ 2 |p|² + 2 |k(q)|²` (сдвиг `1/2` сидит только в одной координате). -/
theorem kSq_add_le (p q : Z3) : kSq (p + q) ≤ 2 * (∑ i, pVec p i ^ 2) + 2 * kSq q := by
  have h : ∀ i : Fin 3, kVec (p + q) i = pVec p i + kVec q i := fun i => by
    have hpq : p + q = (p.1 + q.1, p.2.1 + q.2.1, p.2.2 + q.2.2) := rfl
    rw [hpq]
    exact (pVec_add_kVec p q i).symm
  calc kSq (p + q) = ∑ i, (pVec p i + kVec q i) ^ 2 := by
        unfold kSq
        exact Finset.sum_congr rfl fun i _ => by rw [h i]
    _ ≤ ∑ i, (2 * pVec p i ^ 2 + 2 * kVec q i ^ 2) := by
        refine Finset.sum_le_sum fun i _ => ?_
        nlinarith [sq_nonneg (pVec p i - kVec q i)]
    _ = 2 * (∑ i, pVec p i ^ 2) + 2 * kSq q := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
        rfl

/-- Координата периодического вектора мажорируется его квадратом:
`|p| ≤ |p|² + 1`. -/
theorem abs_pVec_le_sq_add_one (p : Z3) (i : Fin 3) : |pVec p i| ≤ pVec p i ^ 2 + 1 := by
  nlinarith [abs_nonneg (pVec p i), sq_abs (pVec p i)]

/-- Сумма квадратов периодического вектора мажорируется весом `k`-вектора:
`|p|² ≤ 1 + 2 |k(p)|²`. -/
theorem pVec_sq_sum_le_one_add_two_kSq (p : Z3) :
    (∑ i, pVec p i ^ 2) ≤ 1 + 2 * kSq p := by
  have hk : kSq p = (∑ i, pVec p i ^ 2) + (p.1 : ℝ) + 1 / 4 := by
    unfold kSq
    simp only [Fin.sum_univ_three, kVec_zero, kVec_one, kVec_two, pVec_zero, pVec_one, pVec_two]
    ring
  have h0 : |(p.1 : ℝ)| ≤ ((∑ i, pVec p i ^ 2) + 1) / 2 := by
    have h2 : (p.1 : ℝ) ^ 2 ≤ ∑ i, pVec p i ^ 2 := by
      have := Finset.single_le_sum (f := fun i => pVec p i ^ 2)
        (fun i _ => sq_nonneg (pVec p i)) (Finset.mem_univ 0)
      simpa using this
    have h3 : 2 * |(p.1 : ℝ)| ≤ (p.1 : ℝ) ^ 2 + 1 := by
      nlinarith [sq_nonneg (|(p.1 : ℝ)| - 1), sq_abs (p.1 : ℝ)]
    linarith
  have h1 : -((p.1 : ℝ)) ≤ |(p.1 : ℝ)| := neg_le_abs _
  nlinarith

/-- Сумма квадратов периодического вектора мажорируется `1 + |k|²`:
`1 + |p|² ≤ 2 (1 + |k|²)`. -/
theorem one_add_pVec_sq_sum_le (p : Z3) :
    1 + (∑ i, pVec p i ^ 2) ≤ 2 * (1 + kSq p) := by
  have := pVec_sq_sum_le_one_add_two_kSq p
  linarith

/-- Норма периодического веса мажорируется антипериодическим:
`wPer p ≤ 4 wAnti p`. -/
theorem wPer_le_four_wAnti (p : Z3) : wPer p ≤ 4 * wAnti p := by
  have h := one_add_pVec_sq_sum_le p
  have h0 : (0 : ℝ) ≤ 1 + ∑ i, pVec p i ^ 2 := by
    linarith [pVec_sq_sum_nonneg p]
  have h1 : (0 : ℝ) ≤ 1 + kSq p := by linarith [kSq_nonneg p]
  have h2 : (1 + ∑ i, pVec p i ^ 2) ^ 2 ≤ (2 * (1 + kSq p)) ^ 2 := by
    exact pow_le_pow_left₀ h0 h 2
  rw [wPer, wAnti]
  nlinarith

/-- `1 + |k(p+q)|² ≤ 4 (1 + |k(p)|²) (1 + |k(q)|²)`. -/
theorem one_add_kSq_add_le (p q : Z3) :
    1 + kSq (p + q) ≤ 4 * (1 + kSq p) * (1 + kSq q) := by
  have h := kSq_add_le p q
  have hA : (0 : ℝ) ≤ ∑ i, pVec p i ^ 2 := pVec_sq_sum_nonneg p
  have hB : (0 : ℝ) ≤ kSq q := kSq_nonneg q
  have hp := one_add_pVec_sq_sum_le p
  have h0 : (0 : ℝ) ≤ 1 + kSq p := by linarith [kSq_nonneg p]
  have h1 : (0 : ℝ) ≤ 1 + kSq q := by linarith [kSq_nonneg q]
  nlinarith [mul_nonneg h0 h1]

/-- Оценка веса вдоль решётки: `wAntiS s n ≤ 2^s wAntiS s p * wAntiS s (n - p)`. -/
theorem wAntiS_le_mul_wAntiS_sub (s : ℕ) (p n : Z3) :
    wAntiS s n ≤ 2 ^ s * (wAntiS s p * wAntiS s (n - p)) := by
  have hpn : p + (n - p) = n := by abel
  have h := one_add_kSq_add_le p (n - p)
  have h0 : (0 : ℝ) ≤ 1 + kSq (p + (n - p)) := by linarith [kSq_nonneg (p + (n - p))]
  have hleft : wAntiS s n = wAntiS s (p + (n - p)) := by rw [hpn]
  rw [hleft, wAntiS, wAntiS, wAntiS]
  calc 2 ^ s * (1 + kSq (p + (n - p))) ^ s
      ≤ 2 ^ s * (4 * (1 + kSq p) * (1 + kSq (n - p))) ^ s := by
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ h0 h s) (by positivity)
    _ = 2 ^ s * ((2 ^ s * (1 + kSq p) ^ s) * (2 ^ s * (1 + kSq (n - p)) ^ s)) := by
        rw [mul_pow, mul_pow]
        have h4 : (4 : ℝ) = 2 ^ 2 := by norm_num
        rw [h4, ← pow_mul, show 2 * s = s + s by ring, pow_add]
        ring

/-- Произведение на степень веса: `WA s a` и `WA t b` дают `WA (s + t) (a * b)`. -/
theorem WA_mul_add {s t : ℕ} {a b : Z3 → ℂ} (ha : WA s a) (hb : WA t b) :
    WA (s + t) (a * b) := by
  rw [WA] at ha hb ⊢
  have hfun : (fun n => wAntiS (s + t) n * ‖(a * b) n‖)
      = fun n => (wAntiS s n * ‖a n‖) * (wAntiS t n * ‖b n‖) := by
    funext n
    rw [wAntiS_add, Pi.mul_apply, norm_mul]
    ring
  rw [hfun]
  set C : ℝ := ∑' n, wAntiS t n * ‖b n‖ with hC
  have hbC : ∀ n, wAntiS t n * ‖b n‖ ≤ C := by
    intro n
    simpa using hb.sum_le_tsum {n} (fun m _ => mul_nonneg (wAntiS_nonneg t m) (norm_nonneg _))
  refine Summable.of_nonneg_of_le
    (fun n => mul_nonneg (mul_nonneg (wAntiS_nonneg s n) (norm_nonneg _))
      (mul_nonneg (wAntiS_nonneg t n) (norm_nonneg _))) (fun n => ?_) (ha.mul_right C)
  exact mul_le_mul_of_nonneg_left (hbC n) (mul_nonneg (wAntiS_nonneg s n) (norm_nonneg _))

/-- Внутренняя свёртка суммируема для двух `WA s`-последовательностей. -/
theorem summable_inner_conv_antiS {s : ℕ} {a b : Z3 → ℂ} (ha : WA s a) (hb : WA s b)
    (n : Z3) : Summable fun p => a p * b (n - p) := by
  have hwa : Summable fun p => wAntiS s p * ‖a p‖ := ha
  have hwb : Summable fun q => wAntiS s q * ‖b q‖ := hb
  have hC : (0 : ℝ) ≤ ∑' q, wAntiS s q * ‖b q‖ :=
    tsum_nonneg fun q => mul_nonneg (wAntiS_nonneg s q) (norm_nonneg _)
  refine Summable.of_norm_bounded (hwa.mul_right (∑' q, wAntiS s q * ‖b q‖)) fun p => ?_
  have hle : wAntiS s (n - p) * ‖b (n - p)‖ ≤ ∑' q, wAntiS s q * ‖b q‖ := by
    simpa using hwb.sum_le_tsum {n - p} fun q _ => mul_nonneg (wAntiS_nonneg s q) (norm_nonneg _)
  have h1 : ‖a p‖ ≤ wAntiS s p * ‖a p‖ := by
    nth_rewrite 1 [← one_mul ‖a p‖]
    exact mul_le_mul_of_nonneg_right (wAntiS_one_le s p) (norm_nonneg _)
  have h2 : ‖b (n - p)‖ ≤ wAntiS s (n - p) * ‖b (n - p)‖ := by
    nth_rewrite 1 [← one_mul ‖b (n - p)‖]
    exact mul_le_mul_of_nonneg_right (wAntiS_one_le s _) (norm_nonneg _)
  rw [norm_mul]
  calc ‖a p‖ * ‖b (n - p)‖
      ≤ (wAntiS s p * ‖a p‖) * (wAntiS s (n - p) * ‖b (n - p)‖) :=
        mul_le_mul h1 h2 (norm_nonneg _) (mul_nonneg (wAntiS_nonneg s p) (norm_nonneg _))
    _ ≤ (wAntiS s p * ‖a p‖) * (∑' q, wAntiS s q * ‖b q‖) :=
        mul_le_mul_of_nonneg_left hle (mul_nonneg (wAntiS_nonneg s p) (norm_nonneg _))

/-- Весовая оценка свёртки: `WA s` замкнуто относительно свёртки. -/
theorem WA_convPerAnti {s : ℕ} {a b : Z3 → ℂ} (ha : WA s a) (hb : WA s b) :
    WA s (convPerAnti a b) := by
  rw [WA]
  have ha0 : ∀ p, 0 ≤ wAntiS s p * ‖a p‖ :=
    fun p => mul_nonneg (wAntiS_nonneg s p) (norm_nonneg _)
  have hb0 : ∀ q, 0 ≤ wAntiS s q * ‖b q‖ :=
    fun q => mul_nonneg (wAntiS_nonneg s q) (norm_nonneg _)
  have hreal := summable_convolution_le ha hb ha0 hb0
  have hpoint : ∀ n, wAntiS s n * ‖convPerAnti a b n‖
      ≤ 2 ^ s * ∑' p, (wAntiS s p * ‖a p‖) * (wAntiS s (n - p) * ‖b (n - p)‖) := by
    intro n
    have hinner := summable_inner_conv_antiS ha hb n
    calc wAntiS s n * ‖convPerAnti a b n‖
        ≤ wAntiS s n * ∑' p, ‖a p * b (n - p)‖ :=
          mul_le_mul_of_nonneg_left (norm_tsum_le_tsum_norm hinner.norm) (wAntiS_nonneg s n)
      _ = ∑' p, wAntiS s n * ‖a p * b (n - p)‖ := tsum_mul_left.symm
      _ ≤ 2 ^ s * ∑' p, (wAntiS s p * ‖a p‖) * (wAntiS s (n - p) * ‖b (n - p)‖) := by
          rw [← tsum_mul_left]
          refine (hinner.norm.mul_left _).tsum_le_tsum (fun p => ?_)
            ((summable_inner_reals ha hb ha0 hb0 n).mul_left (2 ^ s))
          rw [norm_mul]
          calc wAntiS s n * (‖a p‖ * ‖b (n - p)‖)
              ≤ (2 ^ s * (wAntiS s p * wAntiS s (n - p))) * (‖a p‖ * ‖b (n - p)‖) :=
                mul_le_mul_of_nonneg_right (wAntiS_le_mul_wAntiS_sub s p n) (by positivity)
            _ = 2 ^ s * ((wAntiS s p * ‖a p‖) * (wAntiS s (n - p) * ‖b (n - p)‖)) := by ring
  exact Summable.of_nonneg_of_le
    (fun n => mul_nonneg (wAntiS_nonneg s n) (norm_nonneg _)) hpoint (hreal.1.mul_left (2 ^ s))

/-- Из `WA s` при `s ≥ 2` следует суммируемость с периодическим весом. -/
theorem summable_wPer_of_WA {s : ℕ} (hs : 2 ≤ s) {c : Z3 → ℂ} (hc : WA s c) :
    Summable fun p => wPer p * ‖c p‖ := by
  have h2 : Summable fun p => wAntiS 2 p * ‖c p‖ :=
    Summable.of_nonneg_of_le
      (fun p => mul_nonneg (wAntiS_nonneg 2 p) (norm_nonneg _))
      (fun p => mul_le_mul_of_nonneg_right (wAntiS_mono hs p) (norm_nonneg _)) hc
  refine Summable.of_nonneg_of_le
    (fun p => mul_nonneg (wPer_nonneg p) (norm_nonneg _)) (fun p => ?_) (h2.mul_left 4)
  calc wPer p * ‖c p‖ ≤ (4 * wAnti p) * ‖c p‖ :=
        mul_le_mul_of_nonneg_right (wPer_le_four_wAnti p) (norm_nonneg _)
    _ = 4 * (wAntiS 2 p * ‖c p‖) := by rw [wAntiS_two]; ring

/-- Из `WA s` следует суммируемость модулей коэффициентов. -/
theorem summable_norm_of_WA {s : ℕ} {c : Z3 → ℂ} (hc : WA s c) :
    Summable fun n => ‖c n‖ := by
  refine Summable.of_nonneg_of_le (fun n => norm_nonneg _) (fun n => ?_) hc
  nth_rewrite 1 [← one_mul ‖c n‖]
  exact mul_le_mul_of_nonneg_right (wAntiS_one_le s n) (norm_nonneg _)

/-- Из `WA s` при `s ≥ 2` следует весовая суммируемость `WeightedSummable`. -/
theorem weightedSummable_of_WA {s : ℕ} (hs : 2 ≤ s) {c : Z3 → ℂ} (hc : WA s c) :
    WeightedSummable c := by
  apply weightedSummable_of_wAnti
  have h2 : Summable fun n => wAntiS 2 n * ‖c n‖ :=
    Summable.of_nonneg_of_le
      (fun n => mul_nonneg (wAntiS_nonneg 2 n) (norm_nonneg _))
      (fun n => mul_le_mul_of_nonneg_right (wAntiS_mono hs n) (norm_nonneg _)) hc
  simpa only [wAntiS_two] using h2

-- ============================================================================
-- Шаг 12: сдвиги решётки и антипериодичность
-- ============================================================================

/-- Единичный сдвиг решётки вдоль оси `i`. -/
def zShift (i : Fin 3) : Z3 :=
  (if i = 0 then 1 else 0, if i = 1 then 1 else 0, if i = 2 then 1 else 0)

@[simp] theorem zShift_zero : zShift 0 = (1, 0, 0) := by simp [zShift]
@[simp] theorem zShift_one : zShift 1 = (0, 1, 0) := by simp [zShift]
@[simp] theorem zShift_two : zShift 2 = (0, 0, 1) := by simp [zShift]

/-- Антипериодичность коэффициентов: сдвиг на единицу вдоль любой оси меняет знак. -/
def AntiPeriodic (c : Z3 → ℂ) : Prop := ∀ (n : Z3) (i : Fin 3), c (n + zShift i) = - c n

/-- Периодичность коэффициентов: сдвиг на единицу вдоль любой оси сохраняет значение. -/
def PeriodicSeq (c : Z3 → ℂ) : Prop := ∀ (n : Z3) (i : Fin 3), c (n + zShift i) = c n

theorem antiPeriodic_neg {c : Z3 → ℂ} (hc : AntiPeriodic c) : AntiPeriodic (-c) := by
  intro n i
  simp only [Pi.neg_apply, hc n i]

theorem antiPeriodic_add {c c' : Z3 → ℂ} (hc : AntiPeriodic c) (hc' : AntiPeriodic c') :
    AntiPeriodic (c + c') := by
  intro n i
  simp only [Pi.add_apply, hc n i, hc' n i]
  ring

theorem antiPeriodic_smul (a : ℂ) {c : Z3 → ℂ} (hc : AntiPeriodic c) :
    AntiPeriodic (a • c) := by
  intro n i
  simp only [Pi.smul_apply, hc n i, smul_eq_mul]
  ring

theorem periodic_neg {c : Z3 → ℂ} (hc : PeriodicSeq c) : PeriodicSeq (-c) := by
  intro n i
  simp only [Pi.neg_apply, hc n i]

theorem periodic_add {c c' : Z3 → ℂ} (hc : PeriodicSeq c) (hc' : PeriodicSeq c') :
    PeriodicSeq (c + c') := by
  intro n i
  simp only [Pi.add_apply, hc n i, hc' n i]

theorem periodic_smul (a : ℂ) {c : Z3 → ℂ} (hc : PeriodicSeq c) : PeriodicSeq (a • c) := by
  intro n i
  simp only [Pi.smul_apply, hc n i]

/-- Произведение двух антипериодических последовательностей периодично. -/
theorem antiPeriodic_mul {c c' : Z3 → ℂ} (hc : AntiPeriodic c) (hc' : AntiPeriodic c') :
    PeriodicSeq (c * c') := by
  intro n i
  simp only [Pi.mul_apply, hc n i, hc' n i]
  ring

/-- Произведение периодической и антипериодической последовательностей антипериодично. -/
theorem periodic_mul_antiPeriodic {c c' : Z3 → ℂ} (hc : PeriodicSeq c)
    (hc' : AntiPeriodic c') : AntiPeriodic (c * c') := by
  intro n i
  simp only [Pi.mul_apply, hc n i, hc' n i]
  ring

/-- Произведение двух периодических последовательностей периодично. -/
theorem periodic_mul {c c' : Z3 → ℂ} (hc : PeriodicSeq c) (hc' : PeriodicSeq c') :
    PeriodicSeq (c * c') := by
  intro n i
  simp only [Pi.mul_apply, hc n i, hc' n i]

/-- Двойной сдвиг антипериодической последовательности возвращает исходное значение. -/
theorem antiPeriodic_two_zShift {c : Z3 → ℂ} (hc : AntiPeriodic c) (n : Z3) (i : Fin 3) :
    c (n + zShift i + zShift i) = c n := by
  have h1 := hc n i
  have h2 := hc (n + zShift i) i
  rw [h1, neg_neg] at h2
  exact h2

/-- Сдвиг символа `∂̄`: `d(n + e_i) = d(n) + s_i`, где `s_0 = i`, `s_1 = -1`, `s_2 = 0`. -/
theorem dbarSymbol_zShift (n : Z3) (i : Fin 3) :
    dbarSymbol (n + zShift i)
      = dbarSymbol n + (if i = 0 then Complex.I else if i = 1 then -1 else 0) := by
  have hI : Complex.I ^ 2 = -1 := by rw [pow_two, Complex.I_mul_I]
  fin_cases i
  · simp [zShift, dbarSymbol, kVec_zero, kVec_one]
    ring
  · simp [zShift, dbarSymbol, kVec_zero, kVec_one]
    linear_combination hI
  · simp [zShift, dbarSymbol, kVec_zero, kVec_one]

/-- Сдвиг `∂̄`-произведения: для антипериодических `c` произведение `d · c` при сдвиге
приобретает дополнительное слагаемое `-s_i c`. -/
theorem antiPeriodic_dbarSymbol_zShift {c : Z3 → ℂ} (hc : AntiPeriodic c) (n : Z3)
    (i : Fin 3) :
    dbarSymbol (n + zShift i) * c (n + zShift i)
      = -(dbarSymbol n * c n)
        - (if i = 0 then Complex.I else if i = 1 then -1 else 0) * c n := by
  rw [hc n i, dbarSymbol_zShift]
  ring

/-- Вдоль третьей оси `∂̄` сохраняет антипериодичность. -/
theorem antiPeriodic_dbarSymbol_two {c : Z3 → ℂ} (hc : AntiPeriodic c) (n : Z3) :
    dbarSymbol (n + zShift 2) * c (n + zShift 2) = -(dbarSymbol n * c n) := by
  rw [antiPeriodic_dbarSymbol_zShift hc n 2]
  simp

-- ============================================================================
-- Шаг 13: `∂̄` на периодических коэффициентах --- ядро и обратный оператор
-- ============================================================================

/-- Ось нулевой моды периодического `∂̄`: `n₀ = n₁ = 0` (координата `n₂` свободна). -/
abbrev OnAxis (p : Z3) : Prop := p.1 = 0 ∧ p.2.1 = 0

/-- Периодический символ `∂̄` обращается в нуль ровно на оси `n₂`:
`p(p) = i p₀ - p₁`. -/
theorem pSymbol_eq_zero_iff (p : Z3) : pSymbol p = 0 ↔ OnAxis p := by
  constructor
  · intro h
    have hre : (pSymbol p).re = 0 := by rw [h]; simp
    have him : (pSymbol p).im = 0 := by rw [h]; simp
    simp only [pSymbol, Complex.sub_re, Complex.sub_im, Complex.mul_re, Complex.mul_im,
      Complex.I_re, Complex.I_im, Complex.ofReal_re, Complex.ofReal_im, pVec_zero,
      pVec_one, zero_mul, one_mul, sub_zero] at hre him
    have h0 : (p.1 : ℝ) = 0 := by linarith
    have h1 : (p.2.1 : ℝ) = 0 := by linarith
    exact ⟨by exact_mod_cast h0, by exact_mod_cast h1⟩
  · rintro ⟨h0, h1⟩
    apply Complex.ext
    · simp [pSymbol, h1]
    · simp [pSymbol, h0]

/-- Обратный символ `p(p)⁻¹` ограничен единицей вне оси `n₂`. -/
theorem norm_pSymbol_inv_le_one {p : Z3} (hp : ¬ OnAxis p) : ‖(pSymbol p)⁻¹‖ ≤ 1 := by
  rw [norm_inv]
  have hsq : ‖pSymbol p‖ ^ 2 = (p.1 : ℝ) ^ 2 + (p.2.1 : ℝ) ^ 2 := by
    rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply]
    simp [pSymbol]
    ring
  have hpos : (0 : ℝ) < (p.1 : ℝ) ^ 2 + (p.2.1 : ℝ) ^ 2 := by
    rcases not_and_or.mp hp with h | h
    · have h' : (p.1 : ℝ) ≠ 0 := by exact_mod_cast h
      nlinarith [sq_pos_of_ne_zero h', sq_nonneg (p.2.1 : ℝ)]
    · have h' : (p.2.1 : ℝ) ≠ 0 := by exact_mod_cast h
      nlinarith [sq_pos_of_ne_zero h', sq_nonneg (p.1 : ℝ)]
  have hge : (1 : ℝ) ≤ (p.1 : ℝ) ^ 2 + (p.2.1 : ℝ) ^ 2 := by
    rcases not_and_or.mp hp with h | h
    · have h1 : (1 : ℤ) ≤ |p.1| := Int.one_le_abs h
      have h3 : (1 : ℝ) ≤ |(p.1 : ℝ)| := by exact_mod_cast h1
      nlinarith [sq_abs (p.1 : ℝ), sq_nonneg (p.2.1 : ℝ)]
    · have h1 : (1 : ℤ) ≤ |p.2.1| := Int.one_le_abs h
      have h3 : (1 : ℝ) ≤ |(p.2.1 : ℝ)| := by exact_mod_cast h1
      nlinarith [sq_abs (p.2.1 : ℝ), sq_nonneg (p.1 : ℝ)]
  have hnorm : (1 : ℝ) ≤ ‖pSymbol p‖ := by
    nlinarith [norm_nonneg (pSymbol p)]
  rw [inv_le_one₀ (by linarith)]
  exact hnorm

/-- Коэффициенты, сосредоточенные на оси `n₂` (ядро периодического `∂̄`). -/
def AxisSupported (c : Z3 → ℂ) : Prop := ∀ p, ¬ OnAxis p → c p = 0

/-- Коэффициенты, обращающиеся в нуль на оси `n₂` (область значений `∂̄`). -/
def AxisVanishing (c : Z3 → ℂ) : Prop := ∀ p, OnAxis p → c p = 0

/-- Проекция на ось `n₂`. -/
def axisPart (c : Z3 → ℂ) : Z3 → ℂ := fun p => if p.1 = 0 ∧ p.2.1 = 0 then c p else 0

/-- Ядро периодического `∂̄` --- в точности последовательности с носителем на оси `n₂`. -/
theorem pSymbol_mul_eq_zero_iff {c : Z3 → ℂ} :
    (∀ p, pSymbol p * c p = 0) ↔ AxisSupported c := by
  constructor
  · intro h p hp
    rcases mul_eq_zero.mp (h p) with h1 | h1
    · exact absurd ((pSymbol_eq_zero_iff p).mp h1) hp
    · exact h1
  · intro h p
    classical
    by_cases hp : OnAxis p
    · rw [(pSymbol_eq_zero_iff p).mpr hp, zero_mul]
    · rw [h p hp, mul_zero]

/-- Обращение периодического `∂̄` с вычитанием оси `n₂` (нулевой моды вдоль неё). -/
def dbarInversePer (c : Z3 → ℂ) : Z3 → ℂ :=
  fun p => if p.1 = 0 ∧ p.2.1 = 0 then 0 else (pSymbol p)⁻¹ * c p

/-- Обратный оператор обнуляет ось `n₂`. -/
theorem dbarInversePer_axis (c : Z3 → ℂ) {p : Z3} (hp : OnAxis p) :
    dbarInversePer c p = 0 := by
  rw [dbarInversePer, ite_eq_left hp]

/-- Вне оси `∂̄ ∂̄⁻¹ = id`. -/
theorem pSymbol_mul_dbarInversePer {c : Z3 → ℂ} {p : Z3} (hp : ¬ OnAxis p) :
    pSymbol p * dbarInversePer c p = c p := by
  classical
  rw [dbarInversePer, ite_eq_right hp, ← mul_assoc,
    mul_inv_cancel₀ ((pSymbol_eq_zero_iff p).not.mpr hp), one_mul]

/-- На последовательностях с нулевой осью `n₂` оператор `∂̄ ∂̄⁻¹` тождественен. -/
theorem pSymbol_mul_dbarInversePer_of_axisVanishing {c : Z3 → ℂ} (hc : AxisVanishing c)
    (p : Z3) : pSymbol p * dbarInversePer c p = c p := by
  classical
  by_cases hp : OnAxis p
  · rw [dbarInversePer_axis c hp, mul_zero, hc p hp]
  · exact pSymbol_mul_dbarInversePer hp

/-- Обращение периодического `∂̄` сохраняет весовое пространство `WA s`. -/
theorem WA_dbarInversePer {s : ℕ} {c : Z3 → ℂ} (hc : WA s c) : WA s (dbarInversePer c) := by
  rw [WA] at hc ⊢
  refine Summable.of_nonneg_of_le
    (fun p => mul_nonneg (wAntiS_nonneg s p) (norm_nonneg _)) (fun p => ?_) hc
  classical
  by_cases hp : OnAxis p
  · rw [dbarInversePer_axis c hp, norm_zero, mul_zero]
    exact mul_nonneg (wAntiS_nonneg s p) (norm_nonneg _)
  · rw [dbarInversePer, ite_eq_right hp, norm_mul]
    calc wAntiS s p * (‖(pSymbol p)⁻¹‖ * ‖c p‖)
        ≤ wAntiS s p * (1 * ‖c p‖) := by
          refine mul_le_mul_of_nonneg_left ?_ (wAntiS_nonneg s p)
          exact mul_le_mul_of_nonneg_right (norm_pSymbol_inv_le_one hp) (norm_nonneg _)
      _ = wAntiS s p * ‖c p‖ := by ring

-- ============================================================================
-- Шаг 14: лифт к поточечному уравнению --- треугольный перенос без малости
-- ============================================================================
--
-- Идея: для верхнетреугольной `B₊` (полоса `1`) ряд Неймана для переноса
-- обрывается на четвёртом шаге (`B₊⁴ = 0` по полосам), поэтому обратный оператор
-- `(1 + ∂̄⁻¹ B₊)⁻¹ = 1 - K + K² - K³` выписывается явно, а `m = -b₁ + b₂ - b₃`
-- (`b₁ = ∂̄⁻¹ N`, `b₂ = K b₁`, `b₃ = K b₂`) решает уравнение переноса точно.
-- Нулевая мода не создаёт препятствия: на антипериодической решётке
-- `d(0) = i/2 ≠ 0` (`dbarSymbol_zero_ne_zero`), поэтому деление на символ
-- законно во всех узлах. Поточечное уравнение затем даёт
-- `dbar_weighted_matrix4_pde`.

/-- Нулевая полоса ширины `q` для матриц с коэффициентами в `WA1`. -/
def HasBandWA (q : ℕ) (m : Fin 4 → Fin 4 → WA1) : Prop :=
  ∀ (i j : Fin 4), (j : ℕ) < (i : ℕ) + q → m i j = 0

/-- Матрица с полосой `4` на `Fin 4` нулевая. -/
theorem eq_zero_of_hasBandWA_four {m : Fin 4 → Fin 4 → WA1} (hm : HasBandWA 4 m) : m = 0 := by
  funext i j
  exact hm i j (by omega)

/-- `∂̄⁻¹` не меняет полосу. -/
theorem hasBandWA_dbarInverseMat {q : ℕ} {m : Fin 4 → Fin 4 → WA1}
    (hm : HasBandWA q m) : HasBandWA q (dbarInverseMat m) := by
  intro i j h
  simp only [dbarInverseMat]
  rw [hm i j h, map_zero]

/-- Свёртка с тождественно нулевым ядром равна нулю. -/
theorem convWA_of_eq_zero {m : Z3 → ℂ} (h : ∀ p, m p = 0)
    (hm : Summable fun p => wPer p * ‖m p‖) (u : WA1) : convWA m hm u = 0 := by
  apply lp.ext
  funext n
  show wAnti n * convPerAnti m (coeff u) n = 0
  have hz : convPerAnti m (coeff u) = 0 := by
    funext q
    rw [convPerAnti]
    simp [h]
  rw [hz]
  simp

/-- Упаковка тождественно нулевых коэффициентов в `WA1`. -/
theorem perToWA1_of_eq_zero {m : Z3 → ℂ} (h : ∀ p, m p = 0)
    (hm : Summable fun p => wPer p * ‖m p‖) : perToWA1 m hm = 0 := by
  apply lp.ext
  funext n
  show wAnti n * m n = 0
  rw [h n, mul_zero]

/-- Умножение на матрицу с полосой `1` увеличивает полосу на единицу. -/
theorem hasBandWA_matMulWA {q : ℕ} {B : Fin 4 → Fin 4 → Z3 → ℂ}
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) (hband : HasBand 1 B)
    {m : Fin 4 → Fin 4 → WA1} (hm : HasBandWA q m) :
    HasBandWA (q + 1) (matMulWA B hB m) := by
  intro i j h
  simp only [matMulWA]
  apply Finset.sum_eq_zero
  intro l _
  by_cases hl : (l : ℕ) < (i : ℕ) + 1
  · exact convWA_of_eq_zero (fun p => congrFun (hband i l hl) p) (hB i l) _
  · rw [hm l j (by omega)]
    exact convWA_zero (B i l) (hB i l)

/-- Матрица периодических коэффициентов с полосой `1` имеет полосу `1`. -/
theorem hasBandWA_perMat (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) (hband : HasBand 1 B) :
    HasBandWA 1 (perMat B hB) := by
  intro i j h
  simp only [perMat]
  exact perToWA1_of_eq_zero (fun p => congrFun (hband i j h) p) (hB i j)

/-- Аддитивность матричного умножения по правому аргументу. -/
theorem matMulWA_add (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) (x y : Fin 4 → Fin 4 → WA1) :
    matMulWA B hB (x + y) = matMulWA B hB x + matMulWA B hB y := by
  have h := matMulWA_sub B hB (x + y) y
  rw [add_sub_cancel_right] at h
  exact sub_eq_iff_eq_add.mp h

/-- Однородность матричного умножения. -/
theorem matMulWA_neg (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) (x : Fin 4 → Fin 4 → WA1) :
    matMulWA B hB (-x) = -matMulWA B hB x := by
  simpa only [matMulWA_zero, zero_sub] using (matMulWA_sub B hB 0 x).symm

/-- Аддитивность `∂̄⁻¹` по матрицам. -/
theorem dbarInverseMat_add (x y : Fin 4 → Fin 4 → WA1) :
    dbarInverseMat (x + y) = dbarInverseMat x + dbarInverseMat y := by
  have h := dbarInverseMat_sub (x + y) y
  rw [add_sub_cancel_right] at h
  exact sub_eq_iff_eq_add.mp h

/-- Однородность `∂̄⁻¹` по матрицам. -/
theorem dbarInverseMat_neg (x : Fin 4 → Fin 4 → WA1) :
    dbarInverseMat (-x) = -dbarInverseMat x := by
  simpa only [dbarInverseMat_zero, zero_sub] using (dbarInverseMat_sub 0 x).symm

/-- Первый шаг явного переноса: `b₁ = ∂̄⁻¹ N`. -/
def triB1 (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) : Fin 4 → Fin 4 → WA1 :=
  dbarInverseMat (perMat B hB)

/-- Второй шаг явного переноса: `b₂ = ∂̄⁻¹ (N b₁)`. -/
def triB2 (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) : Fin 4 → Fin 4 → WA1 :=
  dbarInverseMat (matMulWA B hB (triB1 B hB))

/-- Третий шаг явного переноса: `b₃ = ∂̄⁻¹ (N b₂)`. -/
def triB3 (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) : Fin 4 → Fin 4 → WA1 :=
  dbarInverseMat (matMulWA B hB (triB2 B hB))

/-- Явная глобальная матрица переноса для треугольной `B₊`: `m = -b₁ + b₂ - b₃`. -/
def triTransport (B : Fin 4 → Fin 4 → Z3 → ℂ)
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) : Fin 4 → Fin 4 → WA1 :=
  -triB1 B hB + triB2 B hB - triB3 B hB

theorem hasBandWA_triB1 {B : Fin 4 → Fin 4 → Z3 → ℂ}
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) (hband : HasBand 1 B) :
    HasBandWA 1 (triB1 B hB) :=
  hasBandWA_dbarInverseMat (hasBandWA_perMat B hB hband)

theorem hasBandWA_triB2 {B : Fin 4 → Fin 4 → Z3 → ℂ}
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) (hband : HasBand 1 B) :
    HasBandWA 2 (triB2 B hB) :=
  hasBandWA_dbarInverseMat (hasBandWA_matMulWA hB hband (hasBandWA_triB1 hB hband))

theorem hasBandWA_triB3 {B : Fin 4 → Fin 4 → Z3 → ℂ}
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) (hband : HasBand 1 B) :
    HasBandWA 3 (triB3 B hB) :=
  hasBandWA_dbarInverseMat (hasBandWA_matMulWA hB hband (hasBandWA_triB2 hB hband))

/-- Полоса `1` у явной матрицы переноса. -/
theorem triTransport_band {B : Fin 4 → Fin 4 → Z3 → ℂ}
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) (hband : HasBand 1 B) :
    HasBandWA 1 (triTransport B hB) := by
  intro i j h
  rw [triTransport]
  show (-triB1 B hB + triB2 B hB - triB3 B hB) i j = 0
  simp only [Pi.add_apply, Pi.sub_apply, Pi.neg_apply]
  rw [hasBandWA_triB1 hB hband i j h,
    hasBandWA_triB2 hB hband i j (by omega), hasBandWA_triB3 hB hband i j (by omega)]
  simp

/-- **Уравнение переноса в матричной алгебре коэффициентов** для явной
треугольной матрицы: `m + ∂̄⁻¹ (N m) = -∂̄⁻¹ N`. -/
theorem triTransport_fixed {B : Fin 4 → Fin 4 → Z3 → ℂ}
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) (hband : HasBand 1 B) :
    triTransport B hB + dbarInverseMat (matMulWA B hB (triTransport B hB))
      = -dbarInverseMat (perMat B hB) := by
  have h4 : matMulWA B hB (triB3 B hB) = 0 :=
    eq_zero_of_hasBandWA_four (hasBandWA_matMulWA hB hband (hasBandWA_triB3 hB hband))
  have hlin : matMulWA B hB (triTransport B hB)
      = -matMulWA B hB (triB1 B hB) + matMulWA B hB (triB2 B hB)
        - matMulWA B hB (triB3 B hB) := by
    rw [triTransport, sub_eq_add_neg, matMulWA_add, matMulWA_add, matMulWA_neg, matMulWA_neg]
    abel
  have hK : dbarInverseMat (matMulWA B hB (triTransport B hB))
      = -triB2 B hB + triB3 B hB := by
    rw [hlin, sub_eq_add_neg, dbarInverseMat_add, dbarInverseMat_add, dbarInverseMat_neg,
      dbarInverseMat_neg]
    rw [show dbarInverseMat (matMulWA B hB (triB1 B hB)) = triB2 B hB from rfl,
      show dbarInverseMat (matMulWA B hB (triB2 B hB)) = triB3 B hB from rfl,
      h4, dbarInverseMat_zero]
    abel
  rw [hK, triTransport]
  abel

/-- **Поточечное уравнение переноса** для явной треугольной матрицы: без условия
малости `‖B₊‖`. -/
theorem triTransport_pde {B : Fin 4 → Fin 4 → Z3 → ℂ}
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) (hband : HasBand 1 B)
    (k j : Fin 4) (x : X) :
    partialC 0 (transportMatrix (triTransport B hB) k j) x
      + Complex.I * partialC 1 (transportMatrix (triTransport B hB) k j) x
      + evalCGOSeries (B k j) x
      + ∑ l, evalPerSeries (B k l) x * evalCGOSeries (coeff (triTransport B hB l j)) x = 0 :=
  dbar_weighted_matrix4_pde B hB (triTransport_fixed hB hband) k j x

/-- Периодическая весовая суммируемость из `WA s` при `s ≥ 2`. -/
theorem BperOfWA {s : ℕ} (hs : 2 ≤ s) {B : Fin 4 → Fin 4 → Z3 → ℂ}
    (hB : ∀ i j, WA s (B i j)) : ∀ k j, Summable fun p => wPer p * ‖B k j p‖ :=
  fun k j => summable_wPer_of_WA hs (hB k j)

/-- Умножение на обратный символ `∂̄` сохраняет `WA s` на уровне коэффициентов. -/
theorem WA_coeff_dbarInverseWA {s : ℕ} {u : WA1} (hu : WA s (coeff u)) :
    WA s (coeff (dbarInverseWA u)) := by
  have h : coeff (dbarInverseWA u) = dbarInverseCoeff (coeff u) :=
    funext fun n => by rw [coeff_dbarInverseWA]; rfl
  rw [h]
  exact WA_dbarInverse hu

/-- Упакованные периодические коэффициенты лежат в `WA s`. -/
theorem WA_coeff_perMat {s : ℕ} (hs : 2 ≤ s) {B : Fin 4 → Fin 4 → Z3 → ℂ}
    (hB : ∀ i j, WA s (B i j)) (i j : Fin 4) :
    WA s (coeff (perMat B (BperOfWA hs hB) i j)) := by
  rw [perMat, coeff_perToWA1]
  exact hB i j

theorem WA_coeff_triB1 {s : ℕ} (hs : 2 ≤ s) {B : Fin 4 → Fin 4 → Z3 → ℂ}
    (hB : ∀ i j, WA s (B i j)) (i j : Fin 4) :
    WA s (coeff (triB1 B (BperOfWA hs hB) i j)) := by
  rw [triB1, dbarInverseMat]
  exact WA_coeff_dbarInverseWA (WA_coeff_perMat hs hB i j)

theorem WA_coeff_triB2 {s : ℕ} (hs : 2 ≤ s) {B : Fin 4 → Fin 4 → Z3 → ℂ}
    (hB : ∀ i j, WA s (B i j)) (i j : Fin 4) :
    WA s (coeff (triB2 B (BperOfWA hs hB) i j)) := by
  rw [triB2, dbarInverseMat]
  refine WA_coeff_dbarInverseWA ?_
  rw [show coeff (matMulWA B (BperOfWA hs hB) (triB1 B (BperOfWA hs hB)) i j)
      = ∑ l, convPerAnti (B i l) (coeff (triB1 B (BperOfWA hs hB) l j)) from
    coeff_matMulWA _ _ _ i j]
  exact WA_sum Finset.univ fun l _ =>
    WA_convPerAnti (hB i l) (WA_coeff_triB1 hs hB l j)

theorem WA_coeff_triB3 {s : ℕ} (hs : 2 ≤ s) {B : Fin 4 → Fin 4 → Z3 → ℂ}
    (hB : ∀ i j, WA s (B i j)) (i j : Fin 4) :
    WA s (coeff (triB3 B (BperOfWA hs hB) i j)) := by
  rw [triB3, dbarInverseMat]
  refine WA_coeff_dbarInverseWA ?_
  rw [show coeff (matMulWA B (BperOfWA hs hB) (triB2 B (BperOfWA hs hB)) i j)
      = ∑ l, convPerAnti (B i l) (coeff (triB2 B (BperOfWA hs hB) l j)) from
    coeff_matMulWA _ _ _ i j]
  exact WA_sum Finset.univ fun l _ =>
    WA_convPerAnti (hB i l) (WA_coeff_triB2 hs hB l j)

/-- Коэффициенты явной матрицы переноса лежат в `WA s`. -/
theorem WA_coeff_triTransport {s : ℕ} (hs : 2 ≤ s) {B : Fin 4 → Fin 4 → Z3 → ℂ}
    (hB : ∀ i j, WA s (B i j)) (i j : Fin 4) :
    WA s (coeff (triTransport B (BperOfWA hs hB) i j)) := by
  have h1 := WA_coeff_triB1 hs hB i j
  have h2 := WA_coeff_triB2 hs hB i j
  have h3 := WA_coeff_triB3 hs hB i j
  rw [triTransport, sub_eq_add_neg]
  simp only [Pi.add_apply, Pi.neg_apply]
  rw [coeff_add, coeff_add, coeff_neg, coeff_neg]
  exact WA_add (WA_add (WA_neg h1) h2) (WA_neg h3)

/-- **Главный результат шага.** Для верхнетреугольной `B₊` (полоса `1`) с элементами
в `WA s` при `s ≥ 2` явная матрица `M = I₄ + m` имеет коэффициенты в `WA s`, решает
уравнение переноса в матричной алгебре коэффициентов и поточечно удовлетворяет
`∂̄ M + B₊ M = 0`; условие малости `‖B₊‖ ≤ 1/4` не используется. -/
theorem triangular_transport_global {s : ℕ} (hs : 2 ≤ s)
    (B : Fin 4 → Fin 4 → Z3 → ℂ) (hB : ∀ i j, WA s (B i j)) (hband : HasBand 1 B) :
    (∀ i j, WA s (coeff (triTransport B (BperOfWA hs hB) i j))) ∧
      HasBandWA 1 (triTransport B (BperOfWA hs hB)) ∧
      triTransport B (BperOfWA hs hB)
        + dbarInverseMat (matMulWA B (BperOfWA hs hB) (triTransport B (BperOfWA hs hB)))
        = -dbarInverseMat (perMat B (BperOfWA hs hB)) ∧
      (∀ k j (x : X),
        partialC 0 (transportMatrix (triTransport B (BperOfWA hs hB)) k j) x
          + Complex.I * partialC 1 (transportMatrix (triTransport B (BperOfWA hs hB)) k j) x
          + evalCGOSeries (B k j) x
          + ∑ l, evalPerSeries (B k l) x
              * evalCGOSeries (coeff (triTransport B (BperOfWA hs hB) l j)) x = 0) :=
  ⟨WA_coeff_triTransport hs hB, triTransport_band _ hband, triTransport_fixed _ hband,
    triTransport_pde _ hband⟩

/-- Поточечная форма переноса через `evalCGOSeries` (без единичного слагаемого):
`∂̄ (∑ mₙ wₙ) + B₊ + B₊ * (∑ mₙ wₙ) = 0`. -/
theorem triTransport_eval_pde {B : Fin 4 → Fin 4 → Z3 → ℂ}
    (hB : ∀ k j, Summable fun p => wPer p * ‖B k j p‖) (hband : HasBand 1 B)
    (k j : Fin 4) (x : X) :
    partialC 0 (fun y => evalCGOSeries (coeff (triTransport B hB k j)) y) x
      + Complex.I * partialC 1 (fun y => evalCGOSeries (coeff (triTransport B hB k j)) y) x
      + evalCGOSeries (B k j) x
      + ∑ l, evalPerSeries (B k l) x * evalCGOSeries (coeff (triTransport B hB l j)) x = 0 := by
  have hdiff : DifferentiableAt ℝ (evalCGOSeries (coeff (triTransport B hB k j))) x :=
    differentiable_evalCGOSeries
      (weightedSummable_of_wAnti (summable_weight_coeff (triTransport B hB k j))) x
  have h := triTransport_pde hB hband k j x
  unfold transportMatrix at h
  rwa [partialC_const_add_shift 0 _ hdiff, partialC_const_add_shift 1 _ hdiff] at h

end

end Tev.L01.Continuum.Calderon
