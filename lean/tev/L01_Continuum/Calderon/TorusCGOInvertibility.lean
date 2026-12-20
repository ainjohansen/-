import Mathlib
import tev.L01_Continuum.Calderon.CGO_Estimates

/-!
# Фаза C.4d: обращение CGO-символа на торе

Антипериодическое сечение тора даёт частотную решётку `ℤ³` со сдвигом `1/2` по
первой координате. Здесь построены:

* `Z3`, `kVec` — решётка частот и антипериодический волновой вектор;
* `zetaCGO` и `zetaCGO_isotropic` — изотропный CGO-вектор `(τ, I τ, 0)`;
* `cgoSymbol` — символ оператора `-Δ + 2 ζ · ∇`, а также его вещественная и
  мнимая части (`cgoSymbol_re`, `cgoSymbol_im`);
* поточечные оценки `cgoSymbol_norm_ge_tau`, `kVec_norm_le_four_cgoSymbol`,
  `cgoSymbol_ne_zero` при `τ ≥ 1`;
* в пространстве `H = ℓ²(ℤ³, ℂ)` — умножение на обратный символ
  `cgoInverseFun`, линейное отображение `cgoInverseLin`, непрерывное линейное
  отображение `cgoInverseOp` и оценку его нормы `cgoInverseOp_norm_le`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open scoped BigOperators ENNReal

/-- Частотная решётка `ℤ³` антипериодического сечения тора. -/
abbrev Z3 := ℤ × ℤ × ℤ

/-- Антипериодический волновой вектор: первая компонента сдвинута на `1/2`. -/
def kVec (n : Z3) : Fin 3 → ℝ :=
  @Fin.cases 2 (fun _ => ℝ) ((n.1 : ℝ) + 1 / 2)
    (@Fin.cases 1 (fun _ => ℝ) (n.2.1 : ℝ) (fun _ => (n.2.2 : ℝ)))

@[simp] theorem kVec_zero (n : Z3) : kVec n 0 = (n.1 : ℝ) + 1 / 2 := rfl
@[simp] theorem kVec_one (n : Z3) : kVec n 1 = (n.2.1 : ℝ) := rfl
@[simp] theorem kVec_two (n : Z3) : kVec n 2 = (n.2.2 : ℝ) := rfl

/-- CGO-вектор `ζ = (τ, I τ, 0)`: он изотропен при `τ ≠ 0`. -/
def zetaCGO (τ : ℝ) : C3 :=
  @Fin.cases 2 (fun _ => ℂ) (τ : ℂ)
    (@Fin.cases 1 (fun _ => ℂ) (Complex.I * (τ : ℂ)) (fun _ => 0))

@[simp] theorem zetaCGO_zero (τ : ℝ) : zetaCGO τ 0 = (τ : ℂ) := rfl
@[simp] theorem zetaCGO_one (τ : ℝ) : zetaCGO τ 1 = Complex.I * (τ : ℂ) := rfl
@[simp] theorem zetaCGO_two (τ : ℝ) : zetaCGO τ 2 = 0 := rfl

/-- `ζ = (τ, I τ, 0)` изотропен и ненулевой при `τ ≠ 0`. -/
theorem zetaCGO_isotropic (τ : ℝ) (hτ : τ ≠ 0) : IsotropicCGO (zetaCGO τ) := by
  constructor
  · rw [Fin.sum_univ_three]
    simp only [zetaCGO_zero, zetaCGO_one, zetaCGO_two]
    have hsq : (Complex.I * (τ : ℂ)) ^ 2 = -(τ : ℂ) ^ 2 := by
      rw [mul_pow, Complex.I_sq]
      ring
    rw [hsq]
    ring
  · intro h
    have h0 := congrFun h 0
    simp only [zetaCGO_zero] at h0
    exact hτ (by simpa using h0)

/-- Символ оператора `-Δ + 2 ζ · ∇` для антипериодического сечения тора. -/
def cgoSymbol (τ : ℝ) (n : Z3) : ℂ :=
  -(∑ i, ((kVec n i : ℂ) ^ 2)) + 2 * Complex.I * cgoDot (zetaCGO τ) (fun i => (kVec n i : ℂ))

/-- Вещественная часть символа. -/
theorem cgoSymbol_re (τ : ℝ) (n : Z3) :
    (cgoSymbol τ n).re = -(∑ i, kVec n i ^ 2) - 2 * τ * (n.2.1 : ℝ) := by
  simp only [cgoSymbol, cgoDot, Fin.sum_univ_three, kVec_zero, kVec_one, kVec_two,
    zetaCGO_zero, zetaCGO_one, zetaCGO_two]
  push_cast
  simp [pow_two]
  ring

/-- Мнимая часть символа. -/
theorem cgoSymbol_im (τ : ℝ) (n : Z3) :
    (cgoSymbol τ n).im = τ * ((2 * n.1 + 1 : ℤ) : ℝ) := by
  simp only [cgoSymbol, cgoDot, Fin.sum_univ_three, kVec_zero, kVec_one, kVec_two,
    zetaCGO_zero, zetaCGO_one, zetaCGO_two]
  push_cast
  simp [pow_two]
  ring

/-- `2 * n.1 + 1` нечётно, поэтому его модуль не меньше единицы. -/
theorem one_le_abs_two_mul_add_one (n : Z3) :
    (1 : ℝ) ≤ |((2 * n.1 + 1 : ℤ) : ℝ)| := by
  rw [← Int.cast_abs, ← Int.cast_one, Int.cast_le]
  exact Int.one_le_abs (by omega : (2 * n.1 + 1 : ℤ) ≠ 0)

/-- Модуль символа не меньше `τ`. -/
theorem cgoSymbol_norm_ge_tau (τ : ℝ) (hτ : 1 ≤ τ) (n : Z3) :
    τ ≤ ‖cgoSymbol τ n‖ := by
  have hτ0 : 0 ≤ τ := by linarith
  have him : |(cgoSymbol τ n).im| ≤ ‖cgoSymbol τ n‖ := Complex.abs_im_le_norm _
  have h1 : |(cgoSymbol τ n).im| = τ * |((2 * n.1 + 1 : ℤ) : ℝ)| := by
    rw [cgoSymbol_im, abs_mul, abs_of_nonneg hτ0]
  have h2 : (1 : ℝ) ≤ |((2 * n.1 + 1 : ℤ) : ℝ)| := one_le_abs_two_mul_add_one n
  have h3 : τ ≤ τ * |((2 * n.1 + 1 : ℤ) : ℝ)| := by
    nth_rewrite 1 [← mul_one τ]
    exact mul_le_mul_of_nonneg_left h2 hτ0
  linarith [h1, him, h3]

/-- Квадрат модуля волнового вектора ограничен квадратом символа: `|k| ≤ 4 ‖symbol‖`. -/
theorem kVec_norm_le_four_cgoSymbol (τ : ℝ) (hτ : 1 ≤ τ) (n : Z3) :
    Real.sqrt (∑ i, kVec n i ^ 2) ≤ 4 * ‖cgoSymbol τ n‖ := by
  set K : ℝ := ∑ i, kVec n i ^ 2 with hK
  set s : ℝ := Real.sqrt K with hs
  have hK0 : 0 ≤ K := by
    rw [hK]
    exact Finset.sum_nonneg fun i _ => sq_nonneg (kVec n i)
  have hs0 : 0 ≤ s := by
    rw [hs]
    exact Real.sqrt_nonneg K
  have hs2 : s ^ 2 = K := by
    rw [hs]
    exact Real.sq_sqrt hK0
  have hk1 : |kVec n 1| ≤ s := by
    rw [hs, ← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt (by
      rw [hK]
      exact Finset.single_le_sum (fun i _ => sq_nonneg (kVec n i)) (Finset.mem_univ 1))
  have hk1' : kVec n 1 = (n.2.1 : ℝ) := kVec_one n
  have hτ0 : 0 ≤ τ := by linarith
  have hnorm_ge : τ ≤ ‖cgoSymbol τ n‖ := cgoSymbol_norm_ge_tau τ hτ n
  have hzsq : ‖cgoSymbol τ n‖ ^ 2 = (cgoSymbol τ n).re ^ 2 + (cgoSymbol τ n).im ^ 2 := by
    rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply]
    ring
  rcases le_or_gt K (16 * τ ^ 2) with hle | hgt
  · have hs_le : s ≤ 4 * τ := by nlinarith [hs2, hle, hs0, hτ0]
    linarith
  · have hs_gt : 4 * τ < s := by nlinarith [hs2, hgt, hs0, hτ0]
    have hb : |2 * τ * kVec n 1| ≤ 2 * τ * s := by
      rw [abs_mul, abs_of_nonneg (by linarith : (0 : ℝ) ≤ 2 * τ)]
      exact mul_le_mul_of_nonneg_left hk1 (by linarith)
    have hre : K / 2 ≤ |(cgoSymbol τ n).re| := by
      have h1 : (cgoSymbol τ n).re = -(K + 2 * τ * kVec n 1) := by
        rw [cgoSymbol_re, hK, hk1']
        ring
      rw [h1, abs_neg]
      have hlt : |2 * τ * kVec n 1| < K / 2 := by
        nlinarith [hb, hs_gt, hs2, hs0]
      have htri : K ≤ |K + 2 * τ * kVec n 1| + |2 * τ * kVec n 1| := by
        calc K = |K| := (abs_of_nonneg hK0).symm
          _ = |(K + 2 * τ * kVec n 1) + (-(2 * τ * kVec n 1))| := by ring_nf
          _ ≤ |K + 2 * τ * kVec n 1| + |-(2 * τ * kVec n 1)| := abs_add_le _ _
          _ = |K + 2 * τ * kVec n 1| + |2 * τ * kVec n 1| := by rw [abs_neg]
      linarith
    have hnorm_ge' : K / 2 ≤ ‖cgoSymbol τ n‖ := by
      have hsq : (K / 2) ^ 2 ≤ ‖cgoSymbol τ n‖ ^ 2 := by
        rw [hzsq]
        nlinarith [hre, sq_abs (cgoSymbol τ n).re, sq_nonneg (cgoSymbol τ n).im]
      nlinarith [norm_nonneg (cgoSymbol τ n), hsq]
    nlinarith [hs2, hnorm_ge', hs_gt, hτ]

/-- Символ не обращается в нуль при `τ ≥ 1`. -/
theorem cgoSymbol_ne_zero (τ : ℝ) (hτ : 1 ≤ τ) (n : Z3) : cgoSymbol τ n ≠ 0 := by
  intro h
  have hge := cgoSymbol_norm_ge_tau τ hτ n
  rw [h, norm_zero] at hge
  linarith

-- ============================================================================
-- Обращение символа в ℓ²(ℤ³, ℂ)
-- ============================================================================

/-- Гильбертово пространство `ℓ²(ℤ³, ℂ)` антипериодического сечения. -/
abbrev H := lp (fun _ : Z3 => ℂ) 2

/-- Из `Memℓp f 2` следует суммируемость квадратов норм. -/
theorem summable_norm_sq_of_memℓp {f : Z3 → ℂ} (hf : Memℓp f 2) :
    Summable fun n => ‖f n‖ ^ 2 := by
  have hp : 0 < ((2 : ℝ≥0∞)).toReal := by norm_num
  have h := hf.summable hp
  simpa [Real.rpow_two] using h

/-- Суммируемость квадратов норм даёт `Memℓp f 2`. -/
theorem memℓp_two_of_summable {f : Z3 → ℂ} (hf : Summable fun n => ‖f n‖ ^ 2) :
    Memℓp f 2 := by
  apply Memℓp.of_norm
  apply memℓp_gen
  simpa [Real.rpow_two] using hf

/-- Модуль обратного символа не больше `τ⁻¹`. -/
theorem norm_inv_cgoSymbol_le (τ : ℝ) (hτ : 1 ≤ τ) (n : Z3) :
    ‖(cgoSymbol τ n)⁻¹‖ ≤ τ⁻¹ := by
  rw [norm_inv]
  exact (inv_le_inv₀
    (lt_of_lt_of_le (by linarith : (0 : ℝ) < τ) (cgoSymbol_norm_ge_tau τ hτ n))
    (by linarith)).mpr (cgoSymbol_norm_ge_tau τ hτ n)

/-- Умножение на обратный символ: `(cgoInverseFun τ f) n = (cgoSymbol τ n)⁻¹ f n`. -/
def cgoInverseFun (τ : ℝ) (hτ : 1 ≤ τ) (f : H) : H :=
  ⟨fun n => (cgoSymbol τ n)⁻¹ * f n, by
    apply memℓp_two_of_summable
    have hf : Summable fun n => ‖f n‖ ^ 2 := summable_norm_sq_of_memℓp (lp.memℓp f)
    refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_)
      (hf.mul_left ((τ⁻¹) ^ 2))
    have hc : ‖(cgoSymbol τ n)⁻¹‖ ≤ τ⁻¹ := norm_inv_cgoSymbol_le τ hτ n
    calc ‖(cgoSymbol τ n)⁻¹ * f n‖ ^ 2
        = ‖(cgoSymbol τ n)⁻¹‖ ^ 2 * ‖f n‖ ^ 2 := by rw [norm_mul, mul_pow]
      _ ≤ (τ⁻¹) ^ 2 * ‖f n‖ ^ 2 := by gcongr
  ⟩

/-- Умножение на обратный символ как линейное отображение `H → H`. -/
def cgoInverseLin (τ : ℝ) (hτ : 1 ≤ τ) : H →ₗ[ℂ] H where
  toFun := cgoInverseFun τ hτ
  map_add' f g := by
    apply lp.ext
    funext n
    change (cgoSymbol τ n)⁻¹ * (f n + g n) =
      (cgoSymbol τ n)⁻¹ * f n + (cgoSymbol τ n)⁻¹ * g n
    ring
  map_smul' c f := by
    apply lp.ext
    funext n
    change (cgoSymbol τ n)⁻¹ * (c * f n) = c * ((cgoSymbol τ n)⁻¹ * f n)
    ring

/-- Оценка нормы умножения на обратный символ: не больше `τ⁻¹`. -/
theorem cgoInverseFun_norm_le (τ : ℝ) (hτ : 1 ≤ τ) (f : H) :
    ‖cgoInverseFun τ hτ f‖ ≤ τ⁻¹ * ‖f‖ := by
  have hp : 0 < ((2 : ℝ≥0∞)).toReal := by norm_num
  have h2 : ((2 : ℝ≥0∞)).toReal = 2 := by norm_num
  refine lp.norm_le_of_forall_sum_le (p := 2) (E := fun _ : Z3 => ℂ) (C := τ⁻¹ * ‖f‖)
    hp (by positivity) ?_
  intro s
  simp only [h2, Real.rpow_two]
  calc ∑ n ∈ s, ‖(cgoSymbol τ n)⁻¹ * f n‖ ^ 2
      ≤ ∑ n ∈ s, (τ⁻¹) ^ 2 * ‖f n‖ ^ 2 := by
        refine Finset.sum_le_sum fun n _ => ?_
        have hc : ‖(cgoSymbol τ n)⁻¹‖ ≤ τ⁻¹ := norm_inv_cgoSymbol_le τ hτ n
        calc ‖(cgoSymbol τ n)⁻¹ * f n‖ ^ 2
            = ‖(cgoSymbol τ n)⁻¹‖ ^ 2 * ‖f n‖ ^ 2 := by rw [norm_mul, mul_pow]
          _ ≤ (τ⁻¹) ^ 2 * ‖f n‖ ^ 2 := by gcongr
    _ = (τ⁻¹) ^ 2 * ∑ n ∈ s, ‖f n‖ ^ 2 := by rw [Finset.mul_sum]
    _ ≤ (τ⁻¹) ^ 2 * ‖f‖ ^ 2 := by
        gcongr
        have h := lp.sum_rpow_le_norm_rpow hp f s
        simpa [h2, Real.rpow_two] using h
    _ = (τ⁻¹ * ‖f‖) ^ 2 := by ring

/-- Непрерывное линейное отображение «умножение на обратный символ». -/
def cgoInverseOp (τ : ℝ) (hτ : 1 ≤ τ) : H →L[ℂ] H :=
  (cgoInverseLin τ hτ).mkContinuous τ⁻¹ fun f => cgoInverseFun_norm_le τ hτ f

/-- Действие `cgoInverseOp` покомпонентно. -/
theorem cgoInverseOp_apply (τ : ℝ) (hτ : 1 ≤ τ) (f : H) (n : Z3) :
    cgoInverseOp τ hτ f n = (cgoSymbol τ n)⁻¹ * f n := rfl

/-- Оценка нормы обратного оператора: `‖cgoInverseOp τ f‖ ≤ τ⁻¹ ‖f‖`. -/
theorem cgoInverseOp_norm_le (τ : ℝ) (hτ : 1 ≤ τ) (f : H) :
    ‖cgoInverseOp τ hτ f‖ ≤ τ⁻¹ * ‖f‖ :=
  cgoInverseFun_norm_le τ hτ f

end

end Tev.L01.Continuum.Calderon
