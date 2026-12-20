import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.DirichletSolvability
import tev.L01_Continuum.Calderon.BoundaryAsymptotics
import tev.L01_Continuum.Calderon.BoundaryPullback
import tev.L01_Continuum.Calderon.BoundaryPacketRecovery
import tev.L01_Continuum.Calderon.ExponentialPoincare
import tev.L01_Continuum.Calderon.BoundaryShearRecovery
import tev.L01_Continuum.Calderon.BoundaryCGOAlgebra

/-!
# Фаза C.3, шаг 2D-2b: продольная волна Папковича--Нейбера и модуль объёмного сжатия

Модуль продолжает шаг 2D-2a (`BoundaryShearRecovery`) в направлении шага 2D-2b
(восстановление объёмного модуля `K` на границе). Сделано в этом модуле:

* `memLp_two_of_contDiff_hasCompactSupport`, `coordDeriv_contDiff`,
  `hasCompactSupport_coordDeriv`, `h1OfSmooth` — общая упаковка гладкого
  финитного поля в `H1 Ω` (без привязки к конкретной карте);
* `papkovichAmplitude`, `papkovichField` — пакет Папковича--Нейбера в
  ортонормированных координатах карты `y = orthoChart A x`:
  `χ(y) • ((1 + β c y₀) e^{-c y₀} cos(c y₁) ν + β c y₀ e^{-c y₀} sin(c y₁) τ)`;
* `papkovichField_contDiff`, `papkovichField_hasCompactSupport`,
  `papkovichPacket` — пакет как элемент `H1 Ω`;
* `papkovichField_sub` — поточечно разность пакетов с `β₁` и `β₂`
  пропорциональна `y₀ • g(x)`, где `g` гладка и финитна;
* `papkovichField_eq_of_coord_eq_zero` — разность обращается в нуль на
  поверхности `y₀ = 0`;
* `bulkFactor`, `bulkFactor_eq_dirEnergy`, `bulkFactor_pos`,
  `bulkFactor_injective_in_K` — алгебра множителя
  `2 G (K + 4G/3) / (K + 7G/3)`, инъективного по `K` при `G > 0`;
* `papkovichBeta_eq`, `lame_symbol_vanish` — коэффициент `β₀` в терминах Ламэ
  и сокращение символа `2 μ β + (λ + μ)(β - 1) = 0`;
* `integral_moments_exp_neg_two` — явные моменты `∫₀^∞ s^n e^{-2s} ds`
  (`n = 0, 1, 2`);
* `mNu`, `mTau`, `mDiv`, `deriv_mNu_xx`, `deriv_mTau_zz`, `mDiv_eq` и др. —
  явные производные компонент пакета;
* `lame_annihilation` — тождественное сокращение
  `μ Δ û + (λ + μ) ∇(div û) = 0` покомпонентно при `β (λ + 3μ) = λ + μ`;
* `boundary_bulk_modulus_unique_of_asymptotic` — точное сведение: если
  пакет даёт `DN`-асимптотику `C x₀ * bulkFactor (K x₀) (G x₀)` с одним
  геометрическим множителем `C x₀ > 0` для каждого допустимого материала,
  то `DN₁ = DN₂` и `G₁ = G₂` на границе влекут `K₁ = K₂` на границе;
* `boundary_elastic_moduli_unique_of_asymptotic` — совместное восстановление
  `G` и `K` на границе из двух асимптотик с общим `C x₀`.

Осталось (не сделано): независимость следа пакета от `β` в `H¹`-норме
(срезка `s_k` и оценка остатка `O(k^{-1/2})`) и точная асимптотика
`energy Ω K G (packetH1 ...)` с учётом якобиана карты и вариации `K, G`.
Эти шаги требуют оценок CGO-решений, отсутствующих в Mathlib4.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false
set_option linter.unusedVariables false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set Filter
open Tev.L01.ElasticityBoundary
open scoped BigOperators Topology InnerProduct RealInnerProductSpace

/-! ## 1. Упаковка гладкого финитного поля в `H1 Ω` -/

/-- Гладкое поле с компактным носителем принадлежит `L²` на ограниченной
области: на компактном носителе оно ограничено, а мера области конечна. -/
lemma memLp_two_of_contDiff_hasCompactSupport (Ω : Set X) (hΩ : Domain Ω)
    (f : X → V) (hf : ContDiff ℝ (⊤ : ℕ∞) f) (hcs : HasCompactSupport f) :
    MemLp f 2 (volume.restrict Ω) := by
  have _ := isFiniteMeasure_restrict_of_domain Ω hΩ
  obtain ⟨M, hM⟩ := hcs.exists_bound_of_continuousOn hf.continuous.continuousOn
  refine MemLp.of_bound hf.continuous.aestronglyMeasurable (max M 0) ?_
  filter_upwards with x
  by_cases hx : f x = 0
  · simp [hx]
  · have hmem : x ∈ tsupport f :=
      subset_tsupport _ (by simpa [Function.mem_support] using hx)
    exact (hM x hmem).trans (le_max_left _ _)

/-- Координатная производная гладкого поля гладка. -/
lemma coordDeriv_contDiff (f : X → V) (hf : ContDiff ℝ (⊤ : ℕ∞) f) (i : Fin 3) :
    ContDiff ℝ (⊤ : ℕ∞) (coordDeriv f i) :=
  (hf.fderiv_right (m := (⊤ : ℕ∞)) le_rfl).clm_apply contDiff_const

/-- Координатная производная поля с компактным носителем имеет компактный
носитель. -/
lemma hasCompactSupport_coordDeriv (f : X → V) (hcs : HasCompactSupport f) (i : Fin 3) :
    HasCompactSupport (coordDeriv f i) := by
  apply hcs.of_isClosed_subset (isClosed_tsupport _)
  refine closure_minimal ?_ (isClosed_tsupport _)
  intro x hx
  by_contra hmem
  exact hx (coordDeriv_eq_zero_of_not_mem_tsupport hmem i)

/-- Элемент `H1 Ω`, построенный из гладкого финитного поля. -/
def h1OfSmooth (Ω : Set X) (hΩ : Domain Ω) (f : X → V)
    (hf : ContDiff ℝ (⊤ : ℕ∞) f) (hcs : HasCompactSupport f) : H1 Ω :=
  ⟨⟨(memLp_two_of_contDiff_hasCompactSupport Ω hΩ f hf hcs).toLp f,
      fun i => (memLp_two_of_contDiff_hasCompactSupport Ω hΩ (coordDeriv f i)
        (coordDeriv_contDiff f hf i) (hasCompactSupport_coordDeriv f hcs i)).toLp
        (coordDeriv f i)⟩,
    subset_closure ⟨f,
      memLp_two_of_contDiff_hasCompactSupport Ω hΩ f hf hcs,
      fun i => memLp_two_of_contDiff_hasCompactSupport Ω hΩ (coordDeriv f i)
        (coordDeriv_contDiff f hf i) (hasCompactSupport_coordDeriv f hcs i),
      hf, rfl, rfl⟩⟩

@[simp]
lemma h1OfSmooth_val_fst (Ω : Set X) (hΩ : Domain Ω) (f : X → V)
    (hf : ContDiff ℝ (⊤ : ℕ∞) f) (hcs : HasCompactSupport f) :
    (h1OfSmooth Ω hΩ f hf hcs).val.1 =
      (memLp_two_of_contDiff_hasCompactSupport Ω hΩ f hf hcs).toLp f := rfl

@[simp]
lemma h1OfSmooth_val_snd (Ω : Set X) (hΩ : Domain Ω) (f : X → V)
    (hf : ContDiff ℝ (⊤ : ℕ∞) f) (hcs : HasCompactSupport f) (i : Fin 3) :
    (h1OfSmooth Ω hΩ f hf hcs).val.2 i =
      (memLp_two_of_contDiff_hasCompactSupport Ω hΩ (coordDeriv f i)
        (coordDeriv_contDiff f hf i) (hasCompactSupport_coordDeriv f hcs i)).toLp
        (coordDeriv f i) := rfl

/-! ## 2. Пакет Папковича--Нейбера -/

/-- Амплитуда пакета Папковича--Нейбера в координатах `y`:
`(1 + β c y₀) e^{-c y₀} cos(c y₁) • ν + β c y₀ e^{-c y₀} sin(c y₁) • τ`. -/
def papkovichAmplitude (ν τ : X) (β c : ℝ) (y : X) : V :=
  ((1 + β * c * y 0) * Real.exp (-c * y 0) * Real.cos (c * y 1)) • ν +
  ((β * c * y 0) * Real.exp (-c * y 0) * Real.sin (c * y 1)) • τ

/-- Пакет Папковича--Нейбера в ортонормированных координатах карты
`y = orthoChart A x`, срезанный гладкой финитной функцией `χ`: `χ(y) • амплитуда`. -/
def papkovichField (A : X ≃L[ℝ] X) (ν τ : X) (χ : X → ℝ) (β c : ℝ) : X → V :=
  fun x => χ (orthoChart A x) • papkovichAmplitude ν τ β c (orthoChart A x)

lemma contDiff_papkovichAmplitude (ν τ : X) (β c : ℝ) :
    ContDiff ℝ (⊤ : ℕ∞) (papkovichAmplitude ν τ β c) := by
  unfold papkovichAmplitude
  have h0 : ContDiff ℝ (⊤ : ℕ∞) (fun y : X => y 0) :=
    (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 0).contDiff
  have h1 : ContDiff ℝ (⊤ : ℕ∞) (fun y : X => y 1) :=
    (PiLp.proj (p := 2) (𝕜 := ℝ) (β := fun _ : Fin 3 => ℝ) 1).contDiff
  have hexp : ContDiff ℝ (⊤ : ℕ∞) (fun y : X => Real.exp (-c * y 0)) :=
    Real.contDiff_exp.comp (contDiff_const.mul h0)
  have hcos : ContDiff ℝ (⊤ : ℕ∞) (fun y : X => Real.cos (c * y 1)) :=
    Real.contDiff_cos.comp (contDiff_const.mul h1)
  have hsin : ContDiff ℝ (⊤ : ℕ∞) (fun y : X => Real.sin (c * y 1)) :=
    Real.contDiff_sin.comp (contDiff_const.mul h1)
  have hcoef1 : ContDiff ℝ (⊤ : ℕ∞)
      (fun y : X => (1 + β * c * y 0) * Real.exp (-c * y 0) * Real.cos (c * y 1)) :=
    ((contDiff_const.add (contDiff_const.mul h0)).mul hexp).mul hcos
  have hcoef2 : ContDiff ℝ (⊤ : ℕ∞)
      (fun y : X => (β * c * y 0) * Real.exp (-c * y 0) * Real.sin (c * y 1)) :=
    ((contDiff_const.mul h0).mul hexp).mul hsin
  exact (hcoef1.smul contDiff_const).add (hcoef2.smul contDiff_const)

lemma contDiff_papkovichField (A : X ≃L[ℝ] X) (ν τ : X) (χ : X → ℝ)
    (hχ : ContDiff ℝ (⊤ : ℕ∞) χ) (β c : ℝ) :
    ContDiff ℝ (⊤ : ℕ∞) (papkovichField A ν τ χ β c) := by
  unfold papkovichField
  have hy : ContDiff ℝ (⊤ : ℕ∞) (fun x : X => orthoChart A x) :=
    (orthoChart A).contDiff
  exact (hχ.comp hy).smul ((contDiff_papkovichAmplitude ν τ β c).comp hy)

lemma support_papkovichField_subset (A : X ≃L[ℝ] X) (ν τ : X) (χ : X → ℝ)
    (β c : ℝ) :
    Function.support (papkovichField A ν τ χ β c) ⊆
      (orthoChart A) ⁻¹' Function.support χ := by
  intro x hx
  simp only [Function.mem_support, Set.mem_preimage] at hx ⊢
  intro h0
  exact hx (by simp [papkovichField, h0])

lemma tsupport_papkovichField_subset (A : X ≃L[ℝ] X) (ν τ : X) (χ : X → ℝ)
    (β c : ℝ) :
    tsupport (papkovichField A ν τ χ β c) ⊆ (orthoChart A) ⁻¹' tsupport χ := by
  have hsupp := support_papkovichField_subset A ν τ χ β c
  calc tsupport (papkovichField A ν τ χ β c)
      = closure (Function.support (papkovichField A ν τ χ β c)) := rfl
    _ ⊆ closure ((orthoChart A) ⁻¹' Function.support χ) := closure_mono hsupp
    _ ⊆ (orthoChart A) ⁻¹' closure (Function.support χ) :=
        (orthoChart A).continuous.closure_preimage_subset _
    _ = (orthoChart A) ⁻¹' tsupport χ := rfl

lemma hasCompactSupport_papkovichField (A : X ≃L[ℝ] X) (ν τ : X) (χ : X → ℝ)
    (hχcs : HasCompactSupport χ) (β c : ℝ) :
    HasCompactSupport (papkovichField A ν τ χ β c) := by
  have hsub := tsupport_papkovichField_subset A ν τ χ β c
  have himg : (orthoChart A) ⁻¹' tsupport χ = (orthoChart A).symm '' tsupport χ := by
    ext x
    simp only [Set.mem_preimage, Set.mem_image]
    constructor
    · intro hx
      exact ⟨orthoChart A x, hx, (orthoChart A).symm_apply_apply x⟩
    · rintro ⟨y, hy, rfl⟩
      simpa using hy
  rw [himg] at hsub
  exact (hχcs.image (orthoChart A).symm.continuous).of_isClosed_subset
    (isClosed_tsupport _) hsub

/-- Пакет Папковича--Нейбера как элемент `H1 Ω`. -/
def papkovichPacket (Ω : Set X) (hΩ : Domain Ω) (A : X ≃L[ℝ] X) (ν τ : X)
    (χ : X → ℝ) (hχ : ContDiff ℝ (⊤ : ℕ∞) χ) (hχcs : HasCompactSupport χ)
    (β c : ℝ) : H1 Ω :=
  h1OfSmooth Ω hΩ (papkovichField A ν τ χ β c)
    (contDiff_papkovichField A ν τ χ hχ β c)
    (hasCompactSupport_papkovichField A ν τ χ hχcs β c)

/-! ## 3. Разность пакетов при разных `β` -/

/-- Разность амплитуд при `β₁` и `β₂`: `(β₁ - β₂) c y₀ e^{-c y₀}
(cos(c y₁) • ν + sin(c y₁) • τ)`. -/
lemma papkovichAmplitude_sub (ν τ : X) (β₁ β₂ c : ℝ) (y : X) :
    papkovichAmplitude ν τ β₁ c y - papkovichAmplitude ν τ β₂ c y =
      ((β₁ - β₂) * c * y 0 * Real.exp (-c * y 0)) •
        (Real.cos (c * y 1) • ν + Real.sin (c * y 1) • τ) := by
  unfold papkovichAmplitude
  rw [add_sub_add_comm, ← sub_smul, ← sub_smul, smul_add, smul_smul, smul_smul]
  ext i
  simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
  ring

/-- Поточечная разность пакетов пропорциональна `y₀ • g(x)` с гладкой `g`. -/
lemma papkovichField_sub (A : X ≃L[ℝ] X) (ν τ : X) (χ : X → ℝ)
    (β₁ β₂ c : ℝ) (x : X) :
    papkovichField A ν τ χ β₁ c x - papkovichField A ν τ χ β₂ c x =
      (orthoChart A x) 0 •
        (χ (orthoChart A x) •
          (((β₁ - β₂) * c * Real.exp (-c * (orthoChart A x) 0)) •
            (Real.cos (c * (orthoChart A x) 1) • ν +
              Real.sin (c * (orthoChart A x) 1) • τ))) := by
  ext i
  unfold papkovichField papkovichAmplitude
  simp only [PiLp.sub_apply, PiLp.smul_apply, PiLp.add_apply, smul_eq_mul]
  ring

/-- При `β = 0` амплитуда совпадает с поперечной волной шага 2D-2a
`e^{-c y₀} cos(c y₁) • ν`. -/
lemma papkovichAmplitude_zero (ν τ : X) (c : ℝ) (y : X) :
    papkovichAmplitude ν τ 0 c y =
      (Real.exp (-c * y 0) * Real.cos (c * y 1)) • ν := by
  unfold papkovichAmplitude
  simp

/-- Разность пакетов с разными `β` обращается в нуль на поверхности `y₀ = 0`. -/
theorem papkovichField_eq_of_coord_eq_zero (A : X ≃L[ℝ] X) (ν τ : X) (χ : X → ℝ)
    (β₁ β₂ c : ℝ) {x : X} (hx : (orthoChart A x) 0 = 0) :
    papkovichField A ν τ χ β₁ c x = papkovichField A ν τ χ β₂ c x := by
  have h := papkovichField_sub A ν τ χ β₁ β₂ c x
  rw [hx, zero_smul] at h
  exact sub_eq_zero.mp h

/-! ## 4. Алгебра множителя объёмного сжатия -/

/-- Эффективный множитель `2 G (K + 4G/3) / (K + 7G/3)`, выделяемый
продольной волной Папковича--Нейбера. -/
def bulkFactor (K G : ℝ) : ℝ := 2 * G * (K + 4 * G / 3) / (K + 7 * G / 3)

/-- Множитель как продольная плотность энергии при амплитуде, согласованной
с волновым числом: `c² = 2G/(K + 7G/3)`, `‖k‖ = 1`. -/
theorem bulkFactor_eq_dirEnergy (K G : ℝ) (hG : 0 ≤ G) (hden : 0 < K + 7 * G / 3)
    (k : W3) (hk : ‖k‖ = 1) :
    bulkFactor K G = dirEnergy K G (Real.sqrt (2 * G / (K + 7 * G / 3)) • k) k := by
  have hc : Real.sqrt (2 * G / (K + 7 * G / 3)) ^ 2 = 2 * G / (K + 7 * G / 3) :=
    Real.sq_sqrt (by positivity)
  rw [dirEnergy_longitudinal_norm]
  simp only [hk, norm_smul, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _),
    mul_one, one_pow, bulkFactor]
  rw [hc]
  field_simp

/-- При фиксированном `G > 0` множитель `K ↦ bulkFactor K G` инъективен
на положительных `K`. -/
theorem bulkFactor_injective_in_K (G K₁ K₂ : ℝ) (hG : 0 < G)
    (hK₁ : 0 < K₁) (hK₂ : 0 < K₂)
    (h : bulkFactor K₁ G = bulkFactor K₂ G) : K₁ = K₂ := by
  unfold bulkFactor at h
  have hd1 : K₁ + 7 * G / 3 ≠ 0 := by positivity
  have hd2 : K₂ + 7 * G / 3 ≠ 0 := by positivity
  rw [div_eq_div_iff hd1 hd2] at h
  have h' : (K₁ + 4 * G / 3) * (K₂ + 7 * G / 3) =
      (K₂ + 4 * G / 3) * (K₁ + 7 * G / 3) := by
    have h2G : (2 : ℝ) * G ≠ 0 := by positivity
    have hh : (2 * G) * ((K₁ + 4 * G / 3) * (K₂ + 7 * G / 3)) =
        (2 * G) * ((K₂ + 4 * G / 3) * (K₁ + 7 * G / 3)) := by
      nlinarith [h]
    exact mul_left_cancel₀ h2G hh
  nlinarith [h', hG]

/-- При `K, G > 0` множитель положителен. -/
theorem bulkFactor_pos (K G : ℝ) (hK : 0 < K) (hG : 0 < G) : 0 < bulkFactor K G := by
  unfold bulkFactor
  positivity

/-- Коэффициент `β₀ = (K + G/3)/(K + 7G/3)` в терминах Ламэ `λ = K - 2G/3`,
`μ = G` равен `(λ + μ)/(λ + 3μ)`. -/
theorem papkovichBeta_eq (K G : ℝ) :
    (K + G / 3) / (K + 7 * G / 3) = ((K - 2 * G / 3) + G) / ((K - 2 * G / 3) + 3 * G) := by
  have h1 : K + G / 3 = (K - 2 * G / 3) + G := by ring
  have h2 : K + 7 * G / 3 = (K - 2 * G / 3) + 3 * G := by ring
  rw [h1, h2]

/-- Сокращение символа продольной моды: при `β = (λ + μ)/(λ + 3μ)`
выполнено `2 μ β + (λ + μ) (β - 1) = 0`. -/
theorem lame_symbol_vanish (lam mu : ℝ) (hmu : mu ≠ 0) (h : lam + 3 * mu ≠ 0) :
    2 * mu * ((lam + mu) / (lam + 3 * mu)) + (lam + mu) * ((lam + mu) / (lam + 3 * mu) - 1)
      = 0 := by
  have h' : lam + mu * 3 ≠ 0 := by rwa [mul_comm mu 3]
  field_simp [hmu, h']
  ring

/-! ## 5. Моменты экспоненциального веса `e^{-2s}`

Явные интегралы, входящие в плотность энергии продольной волны. -/

/-- `∫₀^∞ e^{-2s} ds = 1/2`. -/
theorem integral_exp_neg_two : (∫ s : ℝ in Ioi 0, Real.exp (-2 * s)) = 1 / 2 := by
  have h := Real.integral_rpow_mul_exp_neg_mul_Ioi (a := 1) (r := 2)
    (by norm_num) (by norm_num)
  have h1 : (∫ t : ℝ in Ioi 0, t ^ ((1 : ℝ) - 1) * Real.exp (-(2 * t)))
      = ∫ t : ℝ in Ioi 0, Real.exp (-2 * t) := by
    apply setIntegral_congr_fun measurableSet_Ioi
    intro t _
    simp only [show (1 : ℝ) - 1 = 0 by norm_num, Real.rpow_zero, one_mul]
    ring_nf
  rw [h1, Real.Gamma_one] at h
  norm_num at h
  simpa only [neg_mul] using h

/-- `∫₀^∞ s e^{-2s} ds = 1/4`. -/
theorem integral_mul_exp_neg_two : (∫ s : ℝ in Ioi 0, s * Real.exp (-2 * s)) = 1 / 4 := by
  have h := Real.integral_rpow_mul_exp_neg_mul_Ioi (a := 2) (r := 2)
    (by norm_num) (by norm_num)
  have h1 : (∫ t : ℝ in Ioi 0, t ^ ((2 : ℝ) - 1) * Real.exp (-(2 * t)))
      = ∫ t : ℝ in Ioi 0, t * Real.exp (-2 * t) := by
    apply setIntegral_congr_fun measurableSet_Ioi
    intro t _
    simp only [show (2 : ℝ) - 1 = 1 by norm_num, Real.rpow_one]
    ring_nf
  have hΓ : Real.Gamma 2 = 1 := by norm_num
  rw [h1, hΓ] at h
  norm_num at h
  simpa only [neg_mul] using h

/-- `∫₀^∞ s² e^{-2s} ds = 1/4`. -/
theorem integral_sq_mul_exp_neg_two :
    (∫ s : ℝ in Ioi 0, s ^ 2 * Real.exp (-2 * s)) = 1 / 4 := by
  have h := Real.integral_rpow_mul_exp_neg_mul_Ioi (a := 3) (r := 2)
    (by norm_num) (by norm_num)
  have h1 : (∫ t : ℝ in Ioi 0, t ^ ((3 : ℝ) - 1) * Real.exp (-(2 * t)))
      = ∫ t : ℝ in Ioi 0, t ^ 2 * Real.exp (-2 * t) := by
    apply setIntegral_congr_fun measurableSet_Ioi
    intro t _
    simp only [show (3 : ℝ) - 1 = 2 by norm_num, Real.rpow_two]
    ring_nf
  have hΓ : Real.Gamma 3 = 2 := by norm_num
  rw [h1, hΓ] at h
  norm_num at h
  simpa only [neg_mul] using h

/-- Явные моменты `∫₀^∞ s^n e^{-2s} ds` для `n = 0, 1, 2`. -/
theorem integral_moments_exp_neg_two :
    (∫ s : ℝ in Ioi 0, Real.exp (-2 * s)) = 1 / 2 ∧
    (∫ s : ℝ in Ioi 0, s * Real.exp (-2 * s)) = 1 / 4 ∧
    (∫ s : ℝ in Ioi 0, s ^ 2 * Real.exp (-2 * s)) = 1 / 4 :=
  ⟨integral_exp_neg_two, integral_mul_exp_neg_two, integral_sq_mul_exp_neg_two⟩

/-! ## 6. Модельное сокращение оператора Ламэ для пакета Папковича--Нейбера

Компоненты амплитуды `mNu`, `mTau` (нормальная и касательная) зависят от
координат `(x, z)` как `(1 + β c x) e^{-cx} cos(cz)` и `β c x e^{-cx} sin(cz)`.
Здесь вычислены их первые и вторые производные и показано, что при
`β (λ + 3μ) = λ + μ` оператор Ламэ `μ Δ û + (λ + μ) ∇(div û)` обращается в нуль
покомпонентно. Это и есть тождественное сокращение ведущего члена. -/

/-- Одномерная производная `x ↦ (a + b x) e^{-c x}`. -/
lemma deriv_affine_exp (a b c x : ℝ) :
    deriv (fun x : ℝ => (a + b * x) * Real.exp (-c * x)) x
      = (b - c * (a + b * x)) * Real.exp (-c * x) := by
  have h1 : HasDerivAt (fun x : ℝ => a + b * x) b x := by
    simpa using (hasDerivAt_id x).const_mul b |>.const_add a
  have h3 : HasDerivAt (fun x : ℝ => -c * x) (-c) x := by
    simpa using (hasDerivAt_id x).const_mul (-c)
  have h2 : HasDerivAt (fun x : ℝ => Real.exp (-c * x)) (-c * Real.exp (-c * x)) x := by
    simpa [mul_comm] using h3.exp
  have hd := (h1.mul h2).deriv
  rw [show ((fun x => a + b * x) * fun x => Real.exp (-c * x)) =
      (fun x => (a + b * x) * Real.exp (-c * x)) from rfl] at hd
  rw [hd]
  ring

/-- Вторая одномерная производная `x ↦ (a + b x) e^{-c x}`. -/
lemma deriv_affine_exp2 (a b c x : ℝ) :
    deriv (fun x : ℝ => deriv (fun x : ℝ => (a + b * x) * Real.exp (-c * x)) x) x
      = (-2 * b * c + c ^ 2 * (a + b * x)) * Real.exp (-c * x) := by
  have hfun : (fun x : ℝ => deriv (fun x : ℝ => (a + b * x) * Real.exp (-c * x)) x)
      = fun x => (b - c * (a + b * x)) * Real.exp (-c * x) := by
    funext x; rw [deriv_affine_exp]
  rw [hfun]
  have h1 : HasDerivAt (fun x : ℝ => b - c * (a + b * x)) (-(c * b)) x := by
    have h0 : HasDerivAt (fun x : ℝ => c * (a + b * x)) (c * b) x := by
      simpa using ((hasDerivAt_id x).const_mul b |>.const_add a).const_mul c
    exact h0.const_sub b
  have h3 : HasDerivAt (fun x : ℝ => -c * x) (-c) x := by
    simpa using (hasDerivAt_id x).const_mul (-c)
  have h2 : HasDerivAt (fun x : ℝ => Real.exp (-c * x)) (-c * Real.exp (-c * x)) x := by
    simpa [mul_comm] using h3.exp
  have hd := (h1.mul h2).deriv
  rw [show ((fun x => b - c * (a + b * x)) * fun x => Real.exp (-c * x)) =
      (fun x => (b - c * (a + b * x)) * Real.exp (-c * x)) from rfl] at hd
  rw [hd]
  ring

lemma deriv_cos_c (c z : ℝ) :
    deriv (fun z : ℝ => Real.cos (c * z)) z = -c * Real.sin (c * z) := by
  have h := (Real.hasDerivAt_cos (c * z)).comp z ((hasDerivAt_id z).const_mul c)
  have hd := h.deriv
  rw [show (Real.cos ∘ fun z : ℝ => c * z) = fun z => Real.cos (c * z) from rfl] at hd
  rw [hd]
  ring

lemma deriv_sin_c (c z : ℝ) :
    deriv (fun z : ℝ => Real.sin (c * z)) z = c * Real.cos (c * z) := by
  have h := (Real.hasDerivAt_sin (c * z)).comp z ((hasDerivAt_id z).const_mul c)
  have hd := h.deriv
  rw [show (Real.sin ∘ fun z : ℝ => c * z) = fun z => Real.sin (c * z) from rfl] at hd
  rw [hd]
  ring

/-- Нормальная (`ν`) компонента амплитуды Папковича--Нейбера. -/
def mNu (β c : ℝ) (p : ℝ × ℝ) : ℝ :=
  (1 + β * c * p.1) * Real.exp (-c * p.1) * Real.cos (c * p.2)

/-- Касательная (`τ`) компонента амплитуды Папковича--Нейбера. -/
def mTau (β c : ℝ) (p : ℝ × ℝ) : ℝ :=
  (β * c * p.1) * Real.exp (-c * p.1) * Real.sin (c * p.2)

lemma deriv_mNu_x (β c x z : ℝ) :
    deriv (fun x => mNu β c (x, z)) x
      = c * (β - 1 - β * c * x) * Real.exp (-c * x) * Real.cos (c * z) := by
  have h1 : (fun x => mNu β c (x, z)) =
      fun x => ((1 + β * c * x) * Real.exp (-c * x)) * Real.cos (c * z) := rfl
  rw [h1, deriv_mul_const_field, deriv_affine_exp]
  ring

lemma deriv_mNu_z (β c x z : ℝ) :
    deriv (fun z => mNu β c (x, z)) z
      = -(c * (1 + β * c * x) * Real.exp (-c * x) * Real.sin (c * z)) := by
  have h1 : (fun z => mNu β c (x, z)) =
      fun z => ((1 + β * c * x) * Real.exp (-c * x)) * Real.cos (c * z) := rfl
  rw [h1, deriv_const_mul_field, deriv_cos_c]
  ring

lemma deriv_mNu_xx (β c x z : ℝ) :
    deriv (fun x => deriv (fun x => mNu β c (x, z)) x) x
      = c ^ 2 * (1 - 2 * β + β * c * x) * Real.exp (-c * x) * Real.cos (c * z) := by
  have hfun : (fun x => deriv (fun x => mNu β c (x, z)) x) =
      fun x => (c * (β - 1 - β * c * x)) * Real.exp (-c * x) * Real.cos (c * z) := by
    funext x; rw [deriv_mNu_x]
  rw [hfun]
  have h2 : (fun x => (c * (β - 1 - β * c * x)) * Real.exp (-c * x) * Real.cos (c * z))
      = fun x => ((c * (β - 1) + (-(β * c ^ 2)) * x) * Real.exp (-c * x)) *
          Real.cos (c * z) := by
    funext x; ring
  rw [h2, deriv_mul_const_field, deriv_affine_exp]
  ring

lemma deriv_mNu_zz (β c x z : ℝ) :
    deriv (fun z => deriv (fun z => mNu β c (x, z)) z) z
      = -(c ^ 2 * (1 + β * c * x) * Real.exp (-c * x) * Real.cos (c * z)) := by
  have hfun : (fun z => deriv (fun z => mNu β c (x, z)) z) =
      fun z => ((1 + β * c * x) * Real.exp (-c * x)) * (-c * Real.sin (c * z)) := by
    funext z; rw [deriv_mNu_z]; ring
  rw [hfun]
  have h2 : (fun z => ((1 + β * c * x) * Real.exp (-c * x)) * (-c * Real.sin (c * z)))
      = fun z => (-c * ((1 + β * c * x) * Real.exp (-c * x))) * Real.sin (c * z) := by
    funext z; ring
  rw [h2, deriv_const_mul_field, deriv_sin_c]
  ring

lemma deriv_mTau_x (β c x z : ℝ) :
    deriv (fun x => mTau β c (x, z)) x
      = β * c * (1 - c * x) * Real.exp (-c * x) * Real.sin (c * z) := by
  have h1 : (fun x => mTau β c (x, z)) =
      fun x => (0 + (β * c) * x) * Real.exp (-c * x) * Real.sin (c * z) := by
    funext x; simp [mTau]
  rw [h1, deriv_mul_const_field, deriv_affine_exp]
  ring

lemma deriv_mTau_z (β c x z : ℝ) :
    deriv (fun z => mTau β c (x, z)) z
      = β * c ^ 2 * x * Real.exp (-c * x) * Real.cos (c * z) := by
  have h1 : (fun z => mTau β c (x, z)) =
      fun z => ((β * c * x) * Real.exp (-c * x)) * Real.sin (c * z) := rfl
  rw [h1, deriv_const_mul_field, deriv_sin_c]
  ring

lemma deriv_mTau_xx (β c x z : ℝ) :
    deriv (fun x => deriv (fun x => mTau β c (x, z)) x) x
      = β * c ^ 2 * (c * x - 2) * Real.exp (-c * x) * Real.sin (c * z) := by
  have hfun : (fun x => deriv (fun x => mTau β c (x, z)) x) =
      fun x => (β * c * (1 - c * x)) * Real.exp (-c * x) * Real.sin (c * z) := by
    funext x; rw [deriv_mTau_x]
  rw [hfun]
  have h2 : (fun x => (β * c * (1 - c * x)) * Real.exp (-c * x) * Real.sin (c * z))
      = fun x => ((β * c + (-(β * c ^ 2)) * x) * Real.exp (-c * x)) * Real.sin (c * z) := by
    funext x; ring
  rw [h2, deriv_mul_const_field, deriv_affine_exp]
  ring

lemma deriv_mTau_zz (β c x z : ℝ) :
    deriv (fun z => deriv (fun z => mTau β c (x, z)) z) z
      = -(β * c ^ 3 * x * Real.exp (-c * x) * Real.sin (c * z)) := by
  have hfun : (fun z => deriv (fun z => mTau β c (x, z)) z) =
      fun z => ((β * c ^ 2 * x) * Real.exp (-c * x)) * Real.cos (c * z) := by
    funext z; rw [deriv_mTau_z]
  rw [hfun, deriv_const_mul_field, deriv_cos_c]
  ring

/-- Дивергенция модельного поля `(mNu, mTau)`. -/
def mDiv (β c : ℝ) (p : ℝ × ℝ) : ℝ :=
  deriv (fun x => mNu β c (x, p.2)) p.1 + deriv (fun z => mTau β c (p.1, z)) p.2

lemma mDiv_eq (β c : ℝ) (p : ℝ × ℝ) :
    mDiv β c p = c * (β - 1) * Real.exp (-c * p.1) * Real.cos (c * p.2) := by
  unfold mDiv
  rw [deriv_mNu_x, deriv_mTau_z]
  ring

lemma deriv_mDiv_x (β c x z : ℝ) :
    deriv (fun x => mDiv β c (x, z)) x
      = -(c ^ 2 * (β - 1) * Real.exp (-c * x) * Real.cos (c * z)) := by
  have hfun : (fun x => mDiv β c (x, z)) =
      fun x => (c * (β - 1) * Real.cos (c * z)) * Real.exp (-c * x) := by
    funext x; rw [mDiv_eq]; ring
  rw [hfun, deriv_const_mul_field]
  have hexp : deriv (fun x : ℝ => Real.exp (-c * x)) x = -c * Real.exp (-c * x) := by
    have h3 : HasDerivAt (fun x : ℝ => -c * x) (-c) x := by
      simpa using (hasDerivAt_id x).const_mul (-c)
    have hd := h3.exp.deriv
    rw [hd]; ring
  rw [hexp]
  ring

lemma deriv_mDiv_z (β c x z : ℝ) :
    deriv (fun z => mDiv β c (x, z)) z
      = -(c ^ 2 * (β - 1) * Real.exp (-c * x) * Real.sin (c * z)) := by
  have hfun : (fun z => mDiv β c (x, z)) =
      fun z => (c * (β - 1) * Real.exp (-c * x)) * Real.cos (c * z) := by
    funext z; rw [mDiv_eq]
  rw [hfun, deriv_const_mul_field, deriv_cos_c]
  ring

lemma laplace_mNu (β c x z : ℝ) :
    deriv (fun x => deriv (fun x => mNu β c (x, z)) x) x +
      deriv (fun z => deriv (fun z => mNu β c (x, z)) z) z
      = -2 * β * c ^ 2 * Real.exp (-c * x) * Real.cos (c * z) := by
  rw [deriv_mNu_xx, deriv_mNu_zz]
  ring

lemma laplace_mTau (β c x z : ℝ) :
    deriv (fun x => deriv (fun x => mTau β c (x, z)) x) x +
      deriv (fun z => deriv (fun z => mTau β c (x, z)) z) z
      = -2 * β * c ^ 2 * Real.exp (-c * x) * Real.sin (c * z) := by
  rw [deriv_mTau_xx, deriv_mTau_zz]
  ring

/-- Тождественное сокращение `μ Δ û + (λ + μ) ∇(div û) = 0` для пакета
Папковича--Нейбера при `β (λ + 3μ) = λ + μ`: обе компоненты
(`ν` и `τ`) обращаются в нуль. -/
theorem lame_annihilation (lam mu β c : ℝ) (hβ : β * (lam + 3 * mu) = lam + mu)
    (p : ℝ × ℝ) :
    (mu * (deriv (fun x => deriv (fun x => mNu β c (x, p.2)) x) p.1 +
        deriv (fun z => deriv (fun z => mNu β c (p.1, z)) z) p.2) +
      (lam + mu) * deriv (fun x => mDiv β c (x, p.2)) p.1 = 0) ∧
    (mu * (deriv (fun x => deriv (fun x => mTau β c (x, p.2)) x) p.1 +
        deriv (fun z => deriv (fun z => mTau β c (p.1, z)) z) p.2) +
      (lam + mu) * deriv (fun z => mDiv β c (p.1, z)) p.2 = 0) := by
  have key : -2 * mu * β - (lam + mu) * (β - 1) = 0 := by nlinarith [hβ]
  constructor
  · rw [laplace_mNu, deriv_mDiv_x]
    linear_combination (c ^ 2 * Real.exp (-c * p.1) * Real.cos (c * p.2)) * key
  · rw [laplace_mTau, deriv_mDiv_z]
    linear_combination (c ^ 2 * Real.exp (-c * p.1) * Real.sin (c * p.2)) * key

/-! ## 7. Сведение восстановления `K` к асимптотике `DN`

Если пакет даёт `DN`-асимптотику `C x₀ * bulkFactor (K x₀) (G x₀)` с одним
геометрическим множителем `C x₀ > 0` для каждого допустимого материала, то
`DN₁ = DN₂` и совпадение `G` на границе влекут совпадение `K` на границе. -/

/-- Условная форма шага 2D-2b: `DN₁ = DN₂`, известное `G₁ = G₂` на границе и
асимптотика `DN ~ C x₀ * bulkFactor (K x₀) (G x₀)` дают `K₁ = K₂` на границе. -/
theorem boundary_bulk_modulus_unique_of_asymptotic
    (Ω : Set X) (hΩ : Domain Ω) (K₁ G₁ K₂ G₂ : X → ℝ)
    (ha₁ : Admissible Ω K₁ G₁) (ha₂ : Admissible Ω K₂ G₂)
    (hDN : DN Ω K₁ G₁ = DN Ω K₂ G₂)
    (hG : ∀ x₀ ∈ frontier Ω, G₁ x₀ = G₂ x₀)
    (Cgeom : X → ℝ) (hCgeom : ∀ x₀ ∈ frontier Ω, 0 < Cgeom x₀)
    (f : ℝ → BoundaryData Ω)
    (hAsym : ∀ (K G : X → ℝ), Admissible Ω K G → ∀ x₀ ∈ frontier Ω,
      Tendsto (fun c => DN Ω K G (f c) (f c)) atTop
        (nhds (Cgeom x₀ * bulkFactor (K x₀) (G x₀)))) :
    ∀ x₀ ∈ frontier Ω, K₁ x₀ = K₂ x₀ := by
  intro x₀ hx₀
  have h₁ := hAsym K₁ G₁ ha₁ x₀ hx₀
  have h₂ := hAsym K₂ G₂ ha₂ x₀ hx₀
  have heq : (fun c => DN Ω K₁ G₁ (f c) (f c)) = fun c => DN Ω K₂ G₂ (f c) (f c) := by
    funext c
    rw [hDN]
  rw [heq] at h₁
  have hlim : Cgeom x₀ * bulkFactor (K₁ x₀) (G₁ x₀) =
      Cgeom x₀ * bulkFactor (K₂ x₀) (G₂ x₀) := tendsto_nhds_unique h₁ h₂
  have hbf : bulkFactor (K₁ x₀) (G₁ x₀) = bulkFactor (K₂ x₀) (G₂ x₀) :=
    mul_left_cancel₀ (ne_of_gt (hCgeom x₀ hx₀)) hlim
  have hGx : G₁ x₀ = G₂ x₀ := hG x₀ hx₀
  have hGpos : 0 < G₂ x₀ := by
    rw [← hGx]
    exact (ha₁.2.2 x₀ (frontier_subset_closure hx₀)).1
  have hK₁ : 0 < K₁ x₀ := (ha₁.2.2 x₀ (frontier_subset_closure hx₀)).2
  have hK₂ : 0 < K₂ x₀ := (ha₂.2.2 x₀ (frontier_subset_closure hx₀)).2
  rw [hGx] at hbf
  exact bulkFactor_injective_in_K (G₂ x₀) (K₁ x₀) (K₂ x₀) hGpos hK₁ hK₂ hbf

/-- Совместное восстановление `G` и `K` на границе: если поперечная и продольная
асимптотики `DN` дают `C x₀ * G x₀` и `C x₀ * bulkFactor (K x₀) (G x₀)` с одним
геометрическим множителем `C x₀ > 0`, то `DN₁ = DN₂` влечёт `G₁ = G₂` и
`K₁ = K₂` на `frontier Ω`. -/
theorem boundary_elastic_moduli_unique_of_asymptotic
    (Ω : Set X) (hΩ : Domain Ω) (K₁ G₁ K₂ G₂ : X → ℝ)
    (ha₁ : Admissible Ω K₁ G₁) (ha₂ : Admissible Ω K₂ G₂)
    (hDN : DN Ω K₁ G₁ = DN Ω K₂ G₂)
    (Cgeom : X → ℝ) (hCgeom : ∀ x₀ ∈ frontier Ω, 0 < Cgeom x₀)
    (fG : ℝ → BoundaryData Ω)
    (hAsymG : ∀ (K G : X → ℝ), Admissible Ω K G → ∀ x₀ ∈ frontier Ω,
      Tendsto (fun c => DN Ω K G (fG c) (fG c)) atTop (nhds (Cgeom x₀ * G x₀)))
    (fK : ℝ → BoundaryData Ω)
    (hAsymK : ∀ (K G : X → ℝ), Admissible Ω K G → ∀ x₀ ∈ frontier Ω,
      Tendsto (fun c => DN Ω K G (fK c) (fK c)) atTop
        (nhds (Cgeom x₀ * bulkFactor (K x₀) (G x₀)))) :
    (∀ x₀ ∈ frontier Ω, G₁ x₀ = G₂ x₀) ∧ (∀ x₀ ∈ frontier Ω, K₁ x₀ = K₂ x₀) :=
  ⟨boundary_shear_modulus_unique_of_asymptotic Ω hΩ K₁ G₁ K₂ G₂ ha₁ ha₂ hDN
      Cgeom hCgeom fG hAsymG,
    boundary_bulk_modulus_unique_of_asymptotic Ω hΩ K₁ G₁ K₂ G₂ ha₁ ha₂ hDN
      (boundary_shear_modulus_unique_of_asymptotic Ω hΩ K₁ G₁ K₂ G₂ ha₁ ha₂ hDN
        Cgeom hCgeom fG hAsymG)
      Cgeom hCgeom fK hAsymK⟩

end

end Tev.L01.Continuum.Calderon
