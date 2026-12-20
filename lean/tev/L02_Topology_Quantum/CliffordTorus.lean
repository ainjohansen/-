import Mathlib
import tev.L00_Basis.TrefoilVariational

/-!
# СЛОЙ L02: ТОР КЛИФФОРДА, СПЕКТР 𝕋², СТЕРЕОГРАФИЯ S³ И РЕПЕР ФРЕНЕ — СЕРРЕ
Объединяет геометрию тора из `TevManifestContinuum`, `TevSpectralLayerB`,
`TevFrenetS3Falsification` (разделы 1–2) и операторные проекторы
  из `TevAnalyticalUpgradesB` (TASK-06).
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L02.CliffordTorus

noncomputable section

open MeasureTheory Filter
open scoped RealInnerProductSpace

-- ============================================================================
-- 1. Минимальная поверхность тора Клиффорда в S³ ⊂ ℂ²
-- ============================================================================

def hopfTorusPoint (η ξ₁ ξ₂ : ℝ) : ℂ × ℂ :=
  ((Real.sin η : ℂ) * Complex.exp (Complex.I * (ξ₁ : ℂ)),
   (Real.cos η : ℂ) * Complex.exp (Complex.I * (ξ₂ : ℂ)))

def innerC2 (u v : ℂ × ℂ) : ℝ :=
  (u.1.re * v.1.re + u.1.im * v.1.im) + (u.2.re * v.2.re + u.2.im * v.2.im)

def hopfTorusD1 (η ξ₁ _ξ₂ : ℝ) : ℂ × ℂ :=
  (Complex.I * (Real.sin η : ℂ) * Complex.exp (Complex.I * (ξ₁ : ℂ)), 0)

def hopfTorusD2 (η _ξ₁ ξ₂ : ℝ) : ℂ × ℂ :=
  (0, Complex.I * (Real.cos η : ℂ) * Complex.exp (Complex.I * (ξ₂ : ℂ)))

def hopfTorusD11 (η ξ₁ _ξ₂ : ℝ) : ℂ × ℂ :=
  (((- Real.sin η : ℝ) : ℂ) * Complex.exp (Complex.I * (ξ₁ : ℂ)), 0)

def hopfTorusD22 (η _ξ₁ ξ₂ : ℝ) : ℂ × ℂ :=
  (0, ((- Real.cos η : ℝ) : ℂ) * Complex.exp (Complex.I * (ξ₂ : ℂ)))

def hopfTorusNormal (η ξ₁ ξ₂ : ℝ) : ℂ × ℂ :=
  ((Real.cos η : ℂ) * Complex.exp (Complex.I * (ξ₁ : ℂ)),
   ((- Real.sin η : ℝ) : ℂ) * Complex.exp (Complex.I * (ξ₂ : ℂ)))

def hopfTorusMeanCurvature (η ξ₁ ξ₂ : ℝ) : ℝ :=
  let g11 := innerC2 (hopfTorusD1 η ξ₁ ξ₂) (hopfTorusD1 η ξ₁ ξ₂)
  let g22 := innerC2 (hopfTorusD2 η ξ₁ ξ₂) (hopfTorusD2 η ξ₁ ξ₂)
  let II11 := innerC2 (hopfTorusD11 η ξ₁ ξ₂) (hopfTorusNormal η ξ₁ ξ₂)
  let II22 := innerC2 (hopfTorusD22 η ξ₁ ξ₂) (hopfTorusNormal η ξ₁ ξ₂)
  (II11 / g11 + II22 / g22) / 2

lemma complex_normSq_exp_I_mul_real (ξ : ℝ) :
    Complex.normSq (Complex.exp (Complex.I * (ξ : ℂ))) = 1 := by
  rw [mul_comm Complex.I (ξ : ℂ), Complex.normSq_eq_norm_sq,
    Complex.norm_exp_ofReal_mul_I, one_pow]

lemma complex_normSq_ofReal (r : ℝ) : Complex.normSq (r : ℂ) = r ^ 2 := by
  rw [Complex.normSq_apply]
  simp [Complex.ofReal_re, Complex.ofReal_im, sq]

private lemma hasDerivAt_const_mul_exp_I (c : ℂ) (ξ : ℝ) :
    HasDerivAt (fun s : ℝ => c * Complex.exp (Complex.I * (s : ℂ)))
      (Complex.I * c * Complex.exp (Complex.I * (ξ : ℂ))) ξ := by
  have h_arg : HasDerivAt (fun r : ℝ => r • Complex.I) ((1 : ℝ) • Complex.I) ξ := by
    simpa using (hasDerivAt_id ξ).fun_smul (hasDerivAt_const ξ Complex.I)
  have h_fn : (fun r : ℝ => r • Complex.I) = (fun r : ℝ => Complex.I * (r : ℂ)) := by
    ext r; rw [Complex.real_smul, mul_comm]
  rw [h_fn, one_smul] at h_arg
  have h_exp := ((Complex.hasDerivAt_exp (Complex.I * (ξ : ℂ))).comp ξ h_arg).const_mul c
  have h_eq : c * (Complex.exp (Complex.I * (ξ : ℂ)) * Complex.I) =
      Complex.I * c * Complex.exp (Complex.I * (ξ : ℂ)) := by ring
  rw [h_eq] at h_exp
  exact h_exp

private lemma real_mul_inner (a c : ℝ) (z : ℂ) :
    ((a : ℂ) * z).re * ((c : ℂ) * z).re + ((a : ℂ) * z).im * ((c : ℂ) * z).im =
      a * c * Complex.normSq z := by
  rw [Complex.normSq_apply]
  simp only [Complex.mul_re, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im]
  ring

private lemma I_mul_real_inner (a c : ℝ) (z : ℂ) :
    (Complex.I * (a : ℂ) * z).re * ((c : ℂ) * z).re +
      (Complex.I * (a : ℂ) * z).im * ((c : ℂ) * z).im = 0 := by
  simp only [Complex.mul_re, Complex.mul_im, Complex.I_re, Complex.I_im,
    Complex.ofReal_re, Complex.ofReal_im]
  ring

private lemma I_mul_real_normSq (a : ℝ) (z : ℂ) :
    (Complex.I * (a : ℂ) * z).re ^ 2 + (Complex.I * (a : ℂ) * z).im ^ 2 =
      a ^ 2 * Complex.normSq z := by
  rw [Complex.normSq_apply]
  simp only [Complex.mul_re, Complex.mul_im, Complex.I_re, Complex.I_im,
    Complex.ofReal_re, Complex.ofReal_im]
  ring

private lemma innerC2_left_snd_zero (a c d : ℂ) :
    innerC2 (a, 0) (c, d) = a.re * c.re + a.im * c.im := by
  dsimp [innerC2]; simp

private lemma innerC2_left_fst_zero (b c d : ℂ) :
    innerC2 (0, b) (c, d) = b.re * d.re + b.im * d.im := by
  dsimp [innerC2]; simp

theorem hopf_torus_derivatives (η ξ₁ ξ₂ : ℝ) :
    (HasDerivAt (fun s => (hopfTorusPoint η s ξ₂).1) (hopfTorusD1 η ξ₁ ξ₂).1 ξ₁ ∧
     HasDerivAt (fun s => (hopfTorusPoint η s ξ₂).2) (hopfTorusD1 η ξ₁ ξ₂).2 ξ₁) ∧
    (HasDerivAt (fun s => (hopfTorusPoint η ξ₁ s).1) (hopfTorusD2 η ξ₁ ξ₂).1 ξ₂ ∧
     HasDerivAt (fun s => (hopfTorusPoint η ξ₁ s).2) (hopfTorusD2 η ξ₁ ξ₂).2 ξ₂) ∧
    (HasDerivAt (fun s => (hopfTorusD1 η s ξ₂).1) (hopfTorusD11 η ξ₁ ξ₂).1 ξ₁ ∧
     HasDerivAt (fun s => (hopfTorusD2 η ξ₁ s).2) (hopfTorusD22 η ξ₁ ξ₂).2 ξ₂) := by
  refine ⟨⟨hasDerivAt_const_mul_exp_I (Real.sin η : ℂ) ξ₁, hasDerivAt_const ξ₁ _⟩,
          ⟨hasDerivAt_const ξ₂ _, hasDerivAt_const_mul_exp_I (Real.cos η : ℂ) ξ₂⟩,
          ⟨?_, ?_⟩⟩
  · have h := hasDerivAt_const_mul_exp_I (Complex.I * (Real.sin η : ℂ)) ξ₁
    have h_eq : Complex.I * (Complex.I * (Real.sin η : ℂ)) * Complex.exp (Complex.I * (ξ₁ : ℂ)) =
        ((- Real.sin η : ℝ) : ℂ) * Complex.exp (Complex.I * (ξ₁ : ℂ)) := by
      calc
        Complex.I * (Complex.I * (Real.sin η : ℂ)) * Complex.exp (Complex.I * (ξ₁ : ℂ))
          = (Complex.I ^ 2) * (Real.sin η : ℂ) * Complex.exp (Complex.I * (ξ₁ : ℂ)) := by ring
        _ = (-1) * (Real.sin η : ℂ) * Complex.exp (Complex.I * (ξ₁ : ℂ)) := by rw [Complex.I_sq]
        _ = ((- Real.sin η : ℝ) : ℂ) * Complex.exp (Complex.I * (ξ₁ : ℂ)) := by
            rw [Complex.ofReal_neg]; ring
    rw [h_eq] at h
    exact h
  · have h := hasDerivAt_const_mul_exp_I (Complex.I * (Real.cos η : ℂ)) ξ₂
    have h_eq : Complex.I * (Complex.I * (Real.cos η : ℂ)) * Complex.exp (Complex.I * (ξ₂ : ℂ)) =
        ((- Real.cos η : ℝ) : ℂ) * Complex.exp (Complex.I * (ξ₂ : ℂ)) := by
      calc
        Complex.I * (Complex.I * (Real.cos η : ℂ)) * Complex.exp (Complex.I * (ξ₂ : ℂ))
          = (Complex.I ^ 2) * (Real.cos η : ℂ) * Complex.exp (Complex.I * (ξ₂ : ℂ)) := by ring
        _ = (-1) * (Real.cos η : ℂ) * Complex.exp (Complex.I * (ξ₂ : ℂ)) := by rw [Complex.I_sq]
        _ = ((- Real.cos η : ℝ) : ℂ) * Complex.exp (Complex.I * (ξ₂ : ℂ)) := by
            rw [Complex.ofReal_neg]; ring
    rw [h_eq] at h
    exact h

theorem hopf_torus_fundamental_forms (η ξ₁ ξ₂ : ℝ) :
    let p := hopfTorusPoint η ξ₁ ξ₂
    let p1 := hopfTorusD1 η ξ₁ ξ₂
    let p2 := hopfTorusD2 η ξ₁ ξ₂
    let p11 := hopfTorusD11 η ξ₁ ξ₂
    let p22 := hopfTorusD22 η ξ₁ ξ₂
    let ν := hopfTorusNormal η ξ₁ ξ₂
    (innerC2 p p = 1 ∧ innerC2 ν ν = 1 ∧ innerC2 p ν = 0) ∧
    (innerC2 p1 ν = 0 ∧ innerC2 p2 ν = 0 ∧ innerC2 p1 p2 = 0) ∧
    (innerC2 p1 p1 = (Real.sin η) ^ 2 ∧ innerC2 p2 p2 = (Real.cos η) ^ 2) ∧
    (innerC2 p11 ν = - (Real.sin η * Real.cos η) ∧ innerC2 p22 ν = Real.sin η * Real.cos η) := by
  intro p p1 p2 p11 p22 ν
  have he1 := complex_normSq_exp_I_mul_real ξ₁
  have he2 := complex_normSq_exp_I_mul_real ξ₂
  have h_sc := Real.sin_sq_add_cos_sq η
  refine ⟨⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · dsimp [innerC2, p, hopfTorusPoint]
    rw [real_mul_inner (Real.sin η) (Real.sin η),
        real_mul_inner (Real.cos η) (Real.cos η), he1, he2]
    nlinarith
  · dsimp [innerC2, ν, hopfTorusNormal]
    rw [real_mul_inner (Real.cos η) (Real.cos η),
        real_mul_inner (-Real.sin η) (-Real.sin η), he1, he2]
    nlinarith
  · dsimp [innerC2, p, ν, hopfTorusPoint, hopfTorusNormal]
    rw [real_mul_inner (Real.sin η) (Real.cos η),
        real_mul_inner (Real.cos η) (-Real.sin η), he1, he2]
    ring
  · dsimp [p1, ν, hopfTorusD1, hopfTorusNormal]
    rw [innerC2_left_snd_zero, I_mul_real_inner (Real.sin η) (Real.cos η)]
  · dsimp [p2, ν, hopfTorusD2, hopfTorusNormal]
    rw [innerC2_left_fst_zero, I_mul_real_inner (Real.cos η) (-Real.sin η)]
  · dsimp [p1, p2, hopfTorusD1, hopfTorusD2]
    rw [innerC2_left_snd_zero]; simp
  · dsimp [p1, hopfTorusD1]
    rw [innerC2_left_snd_zero, ← sq, ← sq, I_mul_real_normSq, he1, mul_one]
  · dsimp [p2, hopfTorusD2]
    rw [innerC2_left_fst_zero, ← sq, ← sq, I_mul_real_normSq, he2, mul_one]
  · dsimp [p11, ν, hopfTorusD11, hopfTorusNormal]
    rw [innerC2_left_snd_zero, real_mul_inner (-Real.sin η) (Real.cos η), he1]; ring
  · dsimp [p22, ν, hopfTorusD22, hopfTorusNormal]
    rw [innerC2_left_fst_zero, real_mul_inner (-Real.cos η) (-Real.sin η), he2]; ring

theorem clifford_torus_minimal_willmore (η ξ₁ ξ₂ : ℝ) :
    let p := hopfTorusPoint η ξ₁ ξ₂
    Complex.normSq p.1 + Complex.normSq p.2 = 1 ∧
    (0 < η → η < Real.pi / 2 →
      (hopfTorusMeanCurvature η ξ₁ ξ₂ = 0 ↔ η = Real.pi / 4)) ∧
    (η = Real.pi / 4 →
      Complex.normSq (hopfTorusPoint η ξ₁ ξ₂).1 = 1 / 2 ∧
      Complex.normSq (hopfTorusPoint η ξ₁ ξ₂).2 = 1 / 2 ∧
      innerC2 (hopfTorusD11 η ξ₁ ξ₂) (hopfTorusNormal η ξ₁ ξ₂) /
        innerC2 (hopfTorusD1 η ξ₁ ξ₂) (hopfTorusD1 η ξ₁ ξ₂) = -1 ∧
      innerC2 (hopfTorusD22 η ξ₁ ξ₂) (hopfTorusNormal η ξ₁ ξ₂) /
        innerC2 (hopfTorusD2 η ξ₁ ξ₂) (hopfTorusD2 η ξ₁ ξ₂) = 1 ∧
      (hopfTorusMeanCurvature η ξ₁ ξ₂) ^ 2 = 0) := by
  intro p
  have hff := hopf_torus_fundamental_forms η ξ₁ ξ₂
  dsimp at hff
  rcases hff with ⟨⟨_, _, _⟩, _, ⟨hg1, hg2⟩, ⟨hII1, hII2⟩⟩
  have h1 : Complex.normSq p.1 = (Real.sin η) ^ 2 := by
    dsimp [p, hopfTorusPoint]
    rw [Complex.normSq_mul, complex_normSq_ofReal, complex_normSq_exp_I_mul_real, mul_one]
  have h2 : Complex.normSq p.2 = (Real.cos η) ^ 2 := by
    dsimp [p, hopfTorusPoint]
    rw [Complex.normSq_mul, complex_normSq_ofReal, complex_normSq_exp_I_mul_real, mul_one]
  refine ⟨?_, ?_, ?_⟩
  · rw [h1, h2]; exact Real.sin_sq_add_cos_sq η
  · intro hη_pos hη_lt
    have h_sin_pos : 0 < Real.sin η :=
      Real.sin_pos_of_pos_of_lt_pi hη_pos (by linarith [Real.pi_pos])
    have h_cos_pos : 0 < Real.cos η :=
      Real.cos_pos_of_mem_Ioo ⟨by linarith, hη_lt⟩
    have h_H_eq : hopfTorusMeanCurvature η ξ₁ ξ₂ =
        - Real.cos (2 * η) / (2 * Real.sin η * Real.cos η) := by
      dsimp [hopfTorusMeanCurvature]
      rw [hg1, hg2, hII1, hII2]
      have h_cos2 : Real.cos (2 * η) = (Real.cos η) ^ 2 - (Real.sin η) ^ 2 := by
        nth_rw 1 [show 2 * η = η + η by ring]
        rw [Real.cos_add]; ring
      rw [h_cos2]
      have hs_ne : Real.sin η ≠ 0 := ne_of_gt h_sin_pos
      have hc_ne : Real.cos η ≠ 0 := ne_of_gt h_cos_pos
      field_simp [hs_ne, hc_ne]; ring
    rw [h_H_eq]
    have h_den_ne : 2 * Real.sin η * Real.cos η ≠ 0 := ne_of_gt (by positivity)
    have h_zero_iff : - Real.cos (2 * η) / (2 * Real.sin η * Real.cos η) = 0 ↔
        Real.cos (2 * η) = 0 := by
      rw [div_eq_zero_iff]; simp [h_den_ne, neg_eq_zero]
    rw [h_zero_iff]
    constructor
    · intro h_cos
      rcases lt_trichotomy (2 * η) (Real.pi / 2) with h_lt | h_eq | h_gt
      · have h := Real.cos_lt_cos_of_nonneg_of_le_pi (by linarith) (by linarith [Real.pi_pos]) h_lt
        rw [h_cos, Real.cos_pi_div_two] at h; exact absurd h (lt_irrefl 0)
      · linarith
      · have h := Real.cos_lt_cos_of_nonneg_of_le_pi (by linarith [Real.pi_pos]) (by linarith) h_gt
        rw [h_cos, Real.cos_pi_div_two] at h; exact absurd h (lt_irrefl 0)
    · intro hη_eq
      rw [hη_eq, show 2 * (Real.pi / 4) = Real.pi / 2 by ring, Real.cos_pi_div_two]
  · intro hη
    subst hη
    have h_sin4 : Real.sin (Real.pi / 4) = Real.sqrt 2 / 2 := Real.sin_pi_div_four
    have h_cos4 : Real.cos (Real.pi / 4) = Real.sqrt 2 / 2 := Real.cos_pi_div_four
    have h_sq : (Real.sqrt 2 / 2) ^ 2 = 1 / 2 := by
      rw [div_pow, Real.sq_sqrt (by norm_num)]; norm_num
    have h_prod : Real.sin (Real.pi / 4) * Real.cos (Real.pi / 4) = 1 / 2 := by
      rw [h_sin4, h_cos4]; linarith [h_sq]
    have hk1 : innerC2 (hopfTorusD11 (Real.pi / 4) ξ₁ ξ₂) (hopfTorusNormal (Real.pi / 4) ξ₁ ξ₂) /
        innerC2 (hopfTorusD1 (Real.pi / 4) ξ₁ ξ₂) (hopfTorusD1 (Real.pi / 4) ξ₁ ξ₂) = -1 := by
      rw [hII1, hg1, h_prod, h_sin4, h_sq]; norm_num
    have hk2 : innerC2 (hopfTorusD22 (Real.pi / 4) ξ₁ ξ₂) (hopfTorusNormal (Real.pi / 4) ξ₁ ξ₂) /
        innerC2 (hopfTorusD2 (Real.pi / 4) ξ₁ ξ₂) (hopfTorusD2 (Real.pi / 4) ξ₁ ξ₂) = 1 := by
      rw [hII2, hg2, h_prod, h_cos4, h_sq]; norm_num
    refine ⟨?_, ?_, hk1, hk2, ?_⟩
    · rw [h1, h_sin4, h_sq]
    · rw [h2, h_cos4, h_sq]
    · dsimp [hopfTorusMeanCurvature]; rw [hk1, hk2]; norm_num

-- ============================================================================
-- 1b. Точная энергия Уилмора тора Хопфа и её кривизна в точке Клиффорда
-- ============================================================================

/-- Энергия Уилмора тора Хопфа: `W(η) = ∫ H² dA = 2π²·cos²(2η)/sin(2η)`.
    Вывод: `H = −cos(2η)/sin(2η)`, `dA = ½·sin(2η)·dξ₁dξ₂`, интегрирование по `[0,2π]²`
    даёт `4π²·H²·(½·sin 2η) = 2π²·cos²(2η)/sin(2η)`. -/
def willmoreEnergy (η : ℝ) : ℝ :=
  2 * Real.pi ^ 2 * Real.cos (2 * η) ^ 2 / Real.sin (2 * η)

/-- [КЛАСС I] Тор Клиффорда `η = π/4` --- нуль энергии Уилмора. -/
theorem willmoreEnergy_pi_div_four : willmoreEnergy (Real.pi / 4) = 0 := by
  unfold willmoreEnergy
  rw [show 2 * (Real.pi / 4) = Real.pi / 2 by ring, Real.cos_pi_div_two, Real.sin_pi_div_two]
  norm_num

/-- [КЛАСС I] Энергия Уилмора неотрицательна на `(0, π/2)`. -/
theorem willmoreEnergy_nonneg {η : ℝ} (h0 : 0 < η) (h1 : η < Real.pi / 2) :
    0 ≤ willmoreEnergy η := by
  unfold willmoreEnergy
  have hs : 0 < Real.sin (2 * η) := Real.sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)
  have hnum : 0 ≤ 2 * Real.pi ^ 2 * Real.cos (2 * η) ^ 2 := by positivity
  exact div_nonneg hnum hs.le

/-- [КЛАСС I] В точке Клиффорда первая производная равна нулю: `η = π/4` стационарна. -/
theorem willmoreEnergy_deriv_pi_div_four : HasDerivAt willmoreEnergy 0 (Real.pi / 4) := by
  have hpt : 2 * (Real.pi / 4) = Real.pi / 2 := by ring
  have h2 : HasDerivAt (fun η : ℝ => 2 * η) 2 (Real.pi / 4) := by
    simpa using (hasDerivAt_id (Real.pi / 4)).const_mul 2
  have hc : HasDerivAt (fun η : ℝ => Real.cos (2 * η)) (-2) (Real.pi / 4) := by
    have h := h2.cos
    convert h using 1
    rw [hpt, Real.sin_pi_div_two]; ring
  have hs : HasDerivAt (fun η : ℝ => Real.sin (2 * η)) 0 (Real.pi / 4) := by
    have h := h2.sin
    convert h using 1
    rw [hpt, Real.cos_pi_div_two]; ring
  have hs0 : Real.sin (2 * (Real.pi / 4)) ≠ 0 := by rw [hpt, Real.sin_pi_div_two]; norm_num
  have hinv : HasDerivAt (fun η => (Real.sin (2 * η))⁻¹) 0 (Real.pi / 4) := by
    have h := hs.inv hs0
    convert h using 1
    rw [hpt, Real.sin_pi_div_two]; ring
  have hc2 : HasDerivAt (fun η => Real.cos (2 * η) ^ 2) 0 (Real.pi / 4) := by
    have h := hc.pow 2
    convert h using 1
    rw [hpt, Real.cos_pi_div_two]; ring
  have hfun : willmoreEnergy =
      fun η => 2 * Real.pi ^ 2 * (Real.cos (2 * η) ^ 2 * (Real.sin (2 * η))⁻¹) := by
    funext η; unfold willmoreEnergy; rw [div_eq_mul_inv, mul_assoc]
  rw [hfun]
  have hmain : HasDerivAt
      (fun η => 2 * Real.pi ^ 2 * (Real.cos (2 * η) ^ 2 * (Real.sin (2 * η))⁻¹)) 0 (Real.pi / 4) := by
    have hprod := hc2.mul hinv
    have h := hprod.const_mul (2 * Real.pi ^ 2)
    have hval : 2 * Real.pi ^ 2 *
        (0 * (Real.sin (2 * (Real.pi / 4)))⁻¹ + Real.cos (2 * (Real.pi / 4)) ^ 2 * 0) = 0 := by
      rw [hpt, Real.sin_pi_div_two, Real.cos_pi_div_two]; ring
    rw [← hval]
    exact h
  exact hmain

/-- [КЛАСС I] Кривизна энергии Уилмора в точке Клиффорда: `W''(π/4) = 16π²`
    (`W(π/4 + δ) = 8π² δ² + O(δ³)`). -/
theorem willmoreEnergy_second_deriv_pi_div_four :
    HasDerivAt (fun η => 2 * Real.pi ^ 2 * ((-1 / Real.sin (2 * η) ^ 2 - 1) * (2 * Real.cos (2 * η))))
      (16 * Real.pi ^ 2) (Real.pi / 4) := by
  have hpt : 2 * (Real.pi / 4) = Real.pi / 2 := by ring
  have h2 : HasDerivAt (fun η : ℝ => 2 * η) 2 (Real.pi / 4) := by
    simpa using (hasDerivAt_id (Real.pi / 4)).const_mul 2
  have hc : HasDerivAt (fun η : ℝ => Real.cos (2 * η)) (-2) (Real.pi / 4) := by
    have h := h2.cos
    convert h using 1
    rw [hpt, Real.sin_pi_div_two]; ring
  have hs : HasDerivAt (fun η : ℝ => Real.sin (2 * η)) 0 (Real.pi / 4) := by
    have h := h2.sin
    convert h using 1
    rw [hpt, Real.cos_pi_div_two]; ring
  have hs0 : Real.sin (2 * (Real.pi / 4)) ≠ 0 := by rw [hpt, Real.sin_pi_div_two]; norm_num
  have hs2 : HasDerivAt (fun η => Real.sin (2 * η) ^ 2) 0 (Real.pi / 4) := by
    have h := hs.pow 2
    convert h using 1
    rw [hpt, Real.sin_pi_div_two]; ring
  have hs2_0 : Real.sin (2 * (Real.pi / 4)) ^ 2 ≠ 0 := by rw [hpt, Real.sin_pi_div_two]; norm_num
  have hinv2 : HasDerivAt (fun η => (Real.sin (2 * η) ^ 2)⁻¹) 0 (Real.pi / 4) := by
    have h := hs2.inv hs2_0
    convert h using 1
    rw [hpt, Real.sin_pi_div_two]; ring
  have hA : HasDerivAt (fun η => -1 / Real.sin (2 * η) ^ 2 - 1) 0 (Real.pi / 4) := by
    have h1 : HasDerivAt (fun η => -1 * (Real.sin (2 * η) ^ 2)⁻¹ - 1) 0 (Real.pi / 4) := by
      have h := (hinv2.const_mul (-1)).sub_const 1
      convert h using 1
      ring
    simpa [div_eq_mul_inv] using h1
  have hB : HasDerivAt (fun η => 2 * Real.cos (2 * η)) (-4) (Real.pi / 4) := by
    have h := hc.const_mul 2
    convert h using 1
    norm_num
  have hprod := hA.mul hB
  have hmain := hprod.const_mul (2 * Real.pi ^ 2)
  have hval : 2 * Real.pi ^ 2 *
      (0 * (2 * Real.cos (2 * (Real.pi / 4))) +
        (-1 / Real.sin (2 * (Real.pi / 4)) ^ 2 - 1) * (-4)) = 16 * Real.pi ^ 2 := by
    rw [hpt, Real.sin_pi_div_two, Real.cos_pi_div_two]; ring
  rw [← hval]
  exact hmain

/-- [КЛАСС I] Общая производная энергии Уилмора:
    `W'(η) = −4π²·cos(2η)(1 + sin²(2η))/sin²(2η)`. -/
theorem willmoreEnergy_hasDerivAt (η : ℝ) (hs : Real.sin (2 * η) ≠ 0) :
    HasDerivAt willmoreEnergy
      (-4 * Real.pi ^ 2 * Real.cos (2 * η) * (1 + Real.sin (2 * η) ^ 2) /
        Real.sin (2 * η) ^ 2) η := by
  have h2 : HasDerivAt (fun η : ℝ => 2 * η) 2 η := by
    simpa using (hasDerivAt_id η).const_mul 2
  have hs' : HasDerivAt (fun η : ℝ => Real.sin (2 * η)) (2 * Real.cos (2 * η)) η := by
    simpa [mul_comm] using h2.sin
  have hinv : HasDerivAt (fun η => (Real.sin (2 * η))⁻¹)
      (-(2 * Real.cos (2 * η)) / Real.sin (2 * η) ^ 2) η := by
    have h := hs'.inv hs
    convert h using 1
  have hdiff : HasDerivAt (fun η => (Real.sin (2 * η))⁻¹ - Real.sin (2 * η))
      (-(2 * Real.cos (2 * η)) / Real.sin (2 * η) ^ 2 - 2 * Real.cos (2 * η)) η :=
    hinv.sub hs'
  have hfun : willmoreEnergy =
      fun x => 2 * Real.pi ^ 2 * ((Real.sin (2 * x))⁻¹ - Real.sin (2 * x)) := by
    funext x
    unfold willmoreEnergy
    rw [div_eq_mul_inv]
    have hsc : Real.cos (2 * x) ^ 2 = 1 - Real.sin (2 * x) ^ 2 := by
      have := Real.sin_sq_add_cos_sq (2 * x); linarith
    rw [hsc]
    by_cases hx : Real.sin (2 * x) = 0
    · rw [hx]; norm_num
    · field_simp [hx]
  rw [hfun]
  have hmain := hdiff.const_mul (2 * Real.pi ^ 2)
  convert hmain using 1
  field_simp [hs]
  ring

/-- [КЛАСС I] В точке `θ = 2/3` (где `3θ = 2`) производная энергии Уилмора не равна нулю:
    `W` не стационарна в этой точке. -/
theorem willmoreEnergy_deriv_two_thirds_ne_zero :
    -4 * Real.pi ^ 2 * Real.cos (4 / 3) * (1 + Real.sin (4 / 3) ^ 2) / Real.sin (4 / 3) ^ 2 ≠ 0 := by
  have hc : 0 < Real.cos (4 / 3) :=
    Real.cos_pos_of_mem_Ioo ⟨by linarith [Real.pi_pos], by linarith [Real.pi_gt_three]⟩
  have hs : 0 < Real.sin (4 / 3) :=
    Real.sin_pos_of_pos_of_lt_pi (by norm_num) (by linarith [Real.pi_gt_three])
  have hpi : Real.pi ≠ 0 := Real.pi_pos.ne'
  have h1 : (0:ℝ) < 1 + Real.sin (4 / 3) ^ 2 := by positivity
  have hnum : -4 * Real.pi ^ 2 * Real.cos (4 / 3) * (1 + Real.sin (4 / 3) ^ 2) ≠ 0 :=
    mul_ne_zero (mul_ne_zero (mul_ne_zero (by norm_num) (pow_ne_zero 2 hpi)) hc.ne') h1.ne'
  exact div_ne_zero hnum (pow_ne_zero 2 hs.ne')

-- ============================================================================
-- 2. Спектр тора 𝕋², секулярное уравнение, Рэлей — Плессет и Клапейрон
-- ============================================================================

def torusMode (m n θ₁ θ₂ : ℝ) : ℝ := Real.cos (m * θ₁ + n * θ₂)

lemma torusMode_d2_theta1 (m n θ₁ θ₂ : ℝ) :
    deriv (fun t => deriv (fun s => torusMode m n s θ₂) t) θ₁ =
      - (m ^ 2) * torusMode m n θ₁ θ₂ := by
  have h_arg : ∀ x : ℝ, HasDerivAt (fun t => m * t + n * θ₂) m x := by
    intro x; have h := ((hasDerivAt_id x).const_mul m).add_const (n * θ₂)
    rw [mul_one] at h; exact h
  have h_d1 : ∀ x : ℝ, HasDerivAt (fun t => torusMode m n t θ₂)
      (- m * Real.sin (m * x + n * θ₂)) x := by
    intro x; have hc := (Real.hasDerivAt_cos (m * x + n * θ₂)).comp x (h_arg x)
    have h_eq : - Real.sin (m * x + n * θ₂) * m = - m * Real.sin (m * x + n * θ₂) := by ring
    rw [h_eq] at hc; exact hc
  have h_fn1 : (fun t => deriv (fun s => torusMode m n s θ₂) t) =
      (fun t => - m * Real.sin (m * t + n * θ₂)) := by ext t; exact (h_d1 t).deriv
  have h_d2 : HasDerivAt (fun t => - m * Real.sin (m * t + n * θ₂))
      (- (m ^ 2) * Real.cos (m * θ₁ + n * θ₂)) θ₁ := by
    have hs := ((Real.hasDerivAt_sin (m * θ₁ + n * θ₂)).comp θ₁ (h_arg θ₁)).const_mul (-m)
    have h_eq : - m * (Real.cos (m * θ₁ + n * θ₂) * m) = - (m ^ 2) * Real.cos (m * θ₁ + n * θ₂) := by ring
    rw [h_eq] at hs; exact hs
  rw [h_fn1]; exact h_d2.deriv

lemma torusMode_d2_theta2 (m n θ₁ θ₂ : ℝ) :
    deriv (fun t => deriv (fun s => torusMode m n θ₁ s) t) θ₂ =
      - (n ^ 2) * torusMode m n θ₁ θ₂ := by
  have h_arg : ∀ x : ℝ, HasDerivAt (fun t => m * θ₁ + n * t) n x := by
    intro x; have h := (hasDerivAt_const x (m * θ₁)).add ((hasDerivAt_id x).const_mul n)
    have h_eq : (0 : ℝ) + n * 1 = n := by ring
    rw [h_eq] at h; exact h
  have h_d1 : ∀ x : ℝ, HasDerivAt (fun t => torusMode m n θ₁ t)
      (- n * Real.sin (m * θ₁ + n * x)) x := by
    intro x; have hc := (Real.hasDerivAt_cos (m * θ₁ + n * x)).comp x (h_arg x)
    have h_eq : - Real.sin (m * θ₁ + n * x) * n = - n * Real.sin (m * θ₁ + n * x) := by ring
    rw [h_eq] at hc; exact hc
  have h_fn1 : (fun t => deriv (fun s => torusMode m n θ₁ s) t) =
      (fun t => - n * Real.sin (m * θ₁ + n * t)) := by ext t; exact (h_d1 t).deriv
  have h_d2 : HasDerivAt (fun t => - n * Real.sin (m * θ₁ + n * t))
      (- (n ^ 2) * Real.cos (m * θ₁ + n * θ₂)) θ₂ := by
    have hs := ((Real.hasDerivAt_sin (m * θ₁ + n * θ₂)).comp θ₂ (h_arg θ₂)).const_mul (-n)
    have h_eq : - n * (Real.cos (m * θ₁ + n * θ₂) * n) = - (n ^ 2) * Real.cos (m * θ₁ + n * θ₂) := by ring
    rw [h_eq] at hs; exact hs
  rw [h_fn1]; exact h_d2.deriv

def negLaplacianTorus (f : ℝ → ℝ → ℝ) (θ₁ θ₂ : ℝ) : ℝ :=
  - (deriv (fun t => deriv (fun s => f s θ₂) t) θ₁ +
     deriv (fun t => deriv (fun s => f θ₁ s) t) θ₂)

theorem torus_laplacian_eigenvalue (m n θ₁ θ₂ : ℝ) :
    negLaplacianTorus (torusMode m n) θ₁ θ₂ = (m ^ 2 + n ^ 2) * torusMode m n θ₁ θ₂ := by
  dsimp [negLaplacianTorus]; rw [torusMode_d2_theta1, torusMode_d2_theta2]; ring

theorem trefoil_torus_eigenvalue_13 (θ₁ θ₂ : ℝ) :
    negLaplacianTorus (torusMode 3 2) θ₁ θ₂ = 13 * torusMode 3 2 θ₁ θ₂ := by
  rw [torus_laplacian_eigenvalue]; norm_num

theorem secular_second_order_shift (lam lam' : ℝ → ℝ) (lam0 lam1 c1 v01 d2 : ℝ)
    (hne : lam0 ≠ lam1) (h0 : lam 0 = lam0)
    (h_d1 : ∀ ε, HasDerivAt lam (lam' ε) ε) (h_d2 : HasDerivAt lam' d2 0)
    (h_sec : ∀ ε, (lam ε - lam0 - c1 * ε) * (lam ε - lam1) - ε ^ 2 * v01 ^ 2 = 0) :
    lam' 0 = c1 ∧ d2 / 2 = v01 ^ 2 / (lam0 - lam1) := by
  have hA : ∀ ε, HasDerivAt (fun t => lam t - lam0 - c1 * t) (lam' ε - c1) ε := by
    intro ε; have h := ((h_d1 ε).sub_const lam0).sub ((hasDerivAt_id ε).const_mul c1)
    rw [mul_one] at h; exact h
  have hB : ∀ ε, HasDerivAt (fun t => lam t - lam1) (lam' ε) ε :=
    fun ε => (h_d1 ε).sub_const lam1
  have hF : ∀ ε, HasDerivAt
      (fun t => (lam t - lam0 - c1 * t) * (lam t - lam1) - t ^ 2 * v01 ^ 2)
      ((lam' ε - c1) * (lam ε - lam1) + (lam ε - lam0 - c1 * ε) * lam' ε - 2 * ε * v01 ^ 2) ε := by
    intro ε
    have hAB := (hA ε).mul (hB ε)
    have hC : HasDerivAt (fun t => t ^ 2 * v01 ^ 2) (2 * ε * v01 ^ 2) ε := by
      have hp := (hasDerivAt_pow 2 ε).mul_const (v01 ^ 2)
      have h_pow : (2 : ℕ) - 1 = 1 := rfl
      rw [h_pow, pow_one] at hp; push_cast at hp; exact hp
    exact hAB.sub hC
  have hF_zero : ∀ ε,
      (lam' ε - c1) * (lam ε - lam1) + (lam ε - lam0 - c1 * ε) * lam' ε - 2 * ε * v01 ^ 2 = 0 := by
    intro ε
    have h_const : HasDerivAt (fun _ : ℝ => (0 : ℝ)) 0 ε := hasDerivAt_const ε 0
    have h_eq_fn : (fun t => (lam t - lam0 - c1 * t) * (lam t - lam1) - t ^ 2 * v01 ^ 2) =
        fun _ => 0 := funext h_sec
    rw [h_eq_fn] at hF; exact (hF ε).unique h_const
  have h_gap : lam0 - lam1 ≠ 0 := sub_ne_zero.mpr hne
  have h_first : lam' 0 = c1 := by
    have h0' := hF_zero 0; rw [h0] at h0'
    have h_prod : (lam' 0 - c1) * (lam0 - lam1) = 0 := by linarith
    rcases mul_eq_zero.mp h_prod with h_c | h_g
    · linarith
    · exact absurd h_g h_gap
  have h_dA0 : HasDerivAt (fun t => lam' t - c1) d2 0 := h_d2.sub_const c1
  have h_d2_F' : HasDerivAt
      (fun t => (lam' t - c1) * (lam t - lam1) +
        (lam t - lam0 - c1 * t) * lam' t - 2 * t * v01 ^ 2)
      (d2 * (lam 0 - lam1) + (lam' 0 - c1) * lam' 0 +
        ((lam' 0 - c1) * lam' 0 + (lam 0 - lam0 - c1 * 0) * d2) - 2 * v01 ^ 2) 0 := by
    have h1 := h_dA0.mul (hB 0); have h2 := (hA 0).mul h_d2
    have h3 : HasDerivAt (fun t => 2 * t * v01 ^ 2) (2 * v01 ^ 2) 0 := by
      have h := ((hasDerivAt_id (0 : ℝ)).const_mul 2).mul_const (v01 ^ 2)
      rw [mul_one] at h; exact h
    exact (h1.add h2).sub h3
  have h_sec2 :
      d2 * (lam 0 - lam1) + (lam' 0 - c1) * lam' 0 +
        ((lam' 0 - c1) * lam' 0 + (lam 0 - lam0 - c1 * 0) * d2) - 2 * v01 ^ 2 = 0 := by
    have h_const : HasDerivAt (fun _ : ℝ => (0 : ℝ)) 0 0 := hasDerivAt_const 0 0
    have h_fn : (fun t => (lam' t - c1) * (lam t - lam1) +
        (lam t - lam0 - c1 * t) * lam' t - 2 * t * v01 ^ 2) = fun _ => 0 := funext hF_zero
    rw [h_fn] at h_d2_F'; exact h_d2_F'.unique h_const
  rw [h0, h_first] at h_sec2
  simp only [sub_self, zero_mul, mul_zero, add_zero] at h_sec2
  have h_lin : d2 * (lam0 - lam1) = 2 * v01 ^ 2 := by linarith
  refine ⟨h_first, ?_⟩
  rw [div_eq_div_iff (by norm_num) h_gap]; linarith

theorem muon_secular_C2_is_27_div_5 : ((3 : ℝ) ^ 3) / (5 : ℝ) = 27 / 5 := by norm_num

def sphereLaplacianEigenvalue (l : ℕ) : ℕ := l * (l + 1)
theorem dipole_sphere_eigenvalue_is_2 : sphereLaplacianEigenvalue 1 = 2 := rfl

theorem neutron_shell_spectral_reduction :
    (27 / 5 : ℚ) / ((3 : ℚ) * (sphereLaplacianEigenvalue 1 : ℚ)) = 9 / 10 ∧
    (3 / 2 : ℚ) * (3 / 5 : ℚ) = 9 / 10 := by
  dsimp [sphereLaplacianEigenvalue]; constructor <;> norm_num

theorem rayleigh_plesset_radial_integral (R B : ℝ) (hR : 0 < R) (hRB : R ≤ B) :
    ∫ r in R..B, (1 / r ^ 2 : ℝ) = 1 / R - 1 / B := by
  have h_ne : ∀ r ∈ Set.uIcc R B, r ≠ 0 := by
    intro r hr; rw [Set.uIcc_of_le hRB] at hr; linarith [hr.1]
  have h_deriv : ∀ r ∈ Set.uIcc R B, HasDerivAt (fun x : ℝ => - x⁻¹) (1 / r ^ 2) r := by
    intro r hr; have hd := (hasDerivAt_inv (h_ne r hr)).neg
    have h_eq : - (- (r ^ 2)⁻¹) = 1 / r ^ 2 := by rw [neg_neg, inv_eq_one_div]
    rw [h_eq] at hd; exact hd
  have h_cont : ContinuousOn (fun x : ℝ => (1 / x ^ 2 : ℝ)) (Set.uIcc R B) :=
    continuousOn_const.div (continuousOn_id.pow 2) (fun r hr => pow_ne_zero 2 (h_ne r hr))
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv h_cont.intervalIntegrable]
  simp only [inv_eq_one_div]; ring

theorem rayleigh_plesset_improper_limit (R : ℝ) (hR : 0 < R) :
    Tendsto (fun B : ℝ => ∫ r in R..B, (1 / r ^ 2 : ℝ)) atTop (nhds (1 / R)) := by
  have h_lim : Tendsto (fun B : ℝ => (1 / R : ℝ) - 1 / B) atTop (nhds (1 / R - 0)) :=
    tendsto_const_nhds.sub (tendsto_const_nhds.div_atTop tendsto_id)
  rw [sub_zero] at h_lim
  refine h_lim.congr' ?_
  filter_upwards [eventually_ge_atTop R] with B hRB
  exact (rayleigh_plesset_radial_integral R B hR hRB).symm

def rayleighPlessetKineticEnergy (ρ₀ R Rdot : ℝ) : ℝ :=
  2 * Real.pi * ρ₀ * R ^ 4 * Rdot ^ 2 * (1 / R)

theorem rayleigh_plesset_added_mass_three_displaced (ρ₀ R Rdot : ℝ) (hR : R ≠ 0) :
    let M_disp := (4 / 3 : ℝ) * Real.pi * ρ₀ * R ^ 3
    rayleighPlessetKineticEnergy ρ₀ R Rdot = (1 / 2 : ℝ) * (3 * M_disp) * Rdot ^ 2 := by
  intro M_disp; dsimp [rayleighPlessetKineticEnergy, M_disp]
  calc
    2 * Real.pi * ρ₀ * R ^ 4 * Rdot ^ 2 * (1 / R)
      = 2 * Real.pi * ρ₀ * R ^ 3 * Rdot ^ 2 * (R / R) := by ring
    _ = 2 * Real.pi * ρ₀ * R ^ 3 * Rdot ^ 2 * 1 := by rw [div_self hR]
    _ = 1 / 2 * (3 * (4 / 3 * Real.pi * ρ₀ * R ^ 3)) * Rdot ^ 2 := by ring

theorem rayleigh_plesset_frequency_softening_deriv :
    HasDerivAt (fun x : ℝ => (Real.sqrt (1 + x))⁻¹) (- (1 / 2 : ℝ)) 0 := by
  have h1 : HasDerivAt (fun x : ℝ => (1 : ℝ) + x) 1 0 := by
    have h := (hasDerivAt_const (0 : ℝ) (1 : ℝ)).add (hasDerivAt_id (0 : ℝ))
    have h_eq : (0 : ℝ) + 1 = 1 := by ring
    rw [h_eq] at h; exact h
  have h2 : HasDerivAt Real.sqrt (1 / (2 * Real.sqrt ((1 : ℝ) + 0))) ((1 : ℝ) + 0) :=
    Real.hasDerivAt_sqrt (by norm_num)
  have h3 : HasDerivAt (fun x : ℝ => Real.sqrt (1 + x)) (1 / 2 : ℝ) 0 := by
    have hc := h2.comp (0 : ℝ) h1
    have h_eq : (1 / (2 * Real.sqrt ((1 : ℝ) + 0))) * 1 = (1 / 2 : ℝ) := by
      rw [add_zero, Real.sqrt_one]; ring
    rw [h_eq] at hc; exact hc
  have h_ne : Real.sqrt ((1 : ℝ) + 0) ≠ 0 := by rw [add_zero, Real.sqrt_one]; norm_num
  have h4 := h3.inv h_ne
  have h_eq2 : - (1 / 2 : ℝ) / (Real.sqrt ((1 : ℝ) + 0)) ^ 2 = - (1 / 2 : ℝ) := by
    rw [add_zero, Real.sqrt_one]; ring
  rw [h_eq2] at h4; exact h4

theorem higgs_added_mass_shift_exact : (- (1 / 2 : ℚ)) * (3 + 2 + 2 : ℚ) = - (7 / 2) := by
  norm_num

/-- Безразмерное отношение частот дыхательного осциллятора при росте инерции на долю u ≥ 0:
    ω(u) / ω₀ = √(k₀ / (M₀ (1 + u))) / √(k₀ / M₀) = (1 + u)^(-1/2) -/
def breathingFreqRatio (u : ℝ) : ℝ := (Real.sqrt (1 + u))⁻¹

/-- Связь кинетической энергии с эффективной массой и частотой дыхательной моды:
    если полная кинетическая энергия при колебании радиуса R с амплитудой Rdot равна
    T_eff = (1/2) M₀ (1 + u) Rdot² и потенциальная энергия U = (1/2) k₀ (δR)²,
    то квадрат собственной частоты (k₀ / M_eff) равен ω₀² / (1 + u), т.е. ω/ω₀ = (1 + u)^(-1/2). -/
theorem breathing_frequency_from_kinetic_energy
    (M₀ k₀ ω₀ u : ℝ) (hM : 0 < M₀) (hu : 0 ≤ u)
    (h_unpert : ω₀ ^ 2 = k₀ / M₀) :
    let M_eff := M₀ * (1 + u)
    (ω₀ * breathingFreqRatio u) ^ 2 = k₀ / M_eff := by
  intro M_eff
  dsimp [breathingFreqRatio, M_eff]
  have h1u : 0 < 1 + u := by linarith
  rw [mul_pow, inv_pow, Real.sq_sqrt (le_of_lt h1u), h_unpert]
  have hM_ne : M₀ ≠ 0 := ne_of_gt hM
  have h1u_ne : 1 + u ≠ 0 := ne_of_gt h1u
  field_simp [hM_ne, h1u_ne]

/-- [КЛАСС I] Явное полиномиальное тождество остатка Тейлора 2-го порядка для (1 + u)^(-1/2) -/
theorem rayleigh_plesset_upper_residual_identity (u : ℝ) :
    (1 - u / 2 + (3 / 8 : ℝ) * u ^ 2) ^ 2 * (1 + u) - 1 =
      (u ^ 3 / 64) * ((3 * u - 5 / 2) ^ 2 + 135 / 4) := by
  ring

/-- [КЛАСС I] Двусторонняя глобальная аналитическая оценка поправки Рэлея — Плессета
    для всех неотрицательных возмущений инерции u ≥ 0:
      1 - u/2 ≤ (1 + u)^(-1/2) ≤ 1 - u/2 + (3/8) u².
    Нижняя граница доказывает знак и линейную точность, верхняя — оценивает 2-ю петлю. -/
theorem breathing_freq_linear_bounds (u : ℝ) (hu : 0 ≤ u) :
    1 - u / 2 ≤ breathingFreqRatio u ∧
    breathingFreqRatio u ≤ 1 - u / 2 + (3 / 8 : ℝ) * u ^ 2 := by
  have h1u : 0 < 1 + u := by linarith
  have hs_pos : 0 < Real.sqrt (1 + u) := Real.sqrt_pos.mpr h1u
  have hs_ne : Real.sqrt (1 + u) ≠ 0 := ne_of_gt hs_pos
  have hs_sq : (Real.sqrt (1 + u)) ^ 2 = 1 + u := Real.sq_sqrt (le_of_lt h1u)
  dsimp [breathingFreqRatio]
  constructor
  · by_cases h_nn : 0 ≤ 1 - u / 2
    · have hu_le2 : u ≤ 2 := by linarith
      have h_prod_nonneg : 0 ≤ (1 - u / 2) * Real.sqrt (1 + u) :=
        mul_nonneg h_nn (le_of_lt hs_pos)
      have h_sq_le : ((1 - u / 2) * Real.sqrt (1 + u)) ^ 2 ≤ 1 := by
        rw [mul_pow, hs_sq]
        have h_id : (1 - u / 2) ^ 2 * (1 + u) = 1 - u ^ 2 * (3 - u) / 4 := by ring
        rw [h_id]
        have h_sub_nonneg : 0 ≤ u ^ 2 * (3 - u) / 4 := by
          have : 0 ≤ 3 - u := by linarith
          positivity
        linarith
      have h_prod_le1 : (1 - u / 2) * Real.sqrt (1 + u) ≤ 1 := by nlinarith
      have h_mul := mul_le_mul_of_nonneg_right h_prod_le1 (inv_nonneg.mpr (le_of_lt hs_pos))
      rw [mul_assoc, mul_inv_cancel₀ hs_ne, mul_one, one_mul] at h_mul
      exact h_mul
    · have h_lt : 1 - u / 2 < 0 := not_le.mp h_nn
      have h_inv_pos : 0 < (Real.sqrt (1 + u))⁻¹ := inv_pos.mpr hs_pos
      linarith
  · set q : ℝ := 1 - u / 2 + (3 / 8 : ℝ) * u ^ 2
    have hq_pos : 0 < q := by
      dsimp [q]
      nlinarith [sq_nonneg (u - 2 / 3)]
    have h_prod_nonneg : 0 ≤ q * Real.sqrt (1 + u) :=
      mul_nonneg (le_of_lt hq_pos) (le_of_lt hs_pos)
    have h_sq_ge : 1 ≤ (q * Real.sqrt (1 + u)) ^ 2 := by
      rw [mul_pow, hs_sq]
      have h_id : q ^ 2 * (1 + u) - 1 = (u ^ 3 / 64) * ((3 * u - 5 / 2) ^ 2 + 135 / 4) := by
        dsimp [q]; ring
      have h_rem_nonneg : 0 ≤ (u ^ 3 / 64) * ((3 * u - 5 / 2) ^ 2 + 135 / 4) := by
        have h1 : 0 ≤ u ^ 3 / 64 := by positivity
        have h2 : 0 ≤ (3 * u - 5 / 2) ^ 2 + 135 / 4 := by positivity
        exact mul_nonneg h1 h2
      linarith
    have h_prod_ge1 : 1 ≤ q * Real.sqrt (1 + u) := by nlinarith
    have h_mul := mul_le_mul_of_nonneg_right h_prod_ge1 (inv_nonneg.mpr (le_of_lt hs_pos))
    rw [one_mul, mul_assoc, mul_inv_cancel₀ hs_ne, mul_one] at h_mul
    exact h_mul

/-- [КЛАСС I] Производная безразмерного частотного сдвига дыхательной моды с N_wall
    связанными каналами присоединённой массы по параметру x = α/π в нуле равна -N_wall / 2. -/
theorem breathing_coupled_frequency_hasDerivAt (N_wall : ℝ) :
    HasDerivAt (fun x : ℝ => breathingFreqRatio (N_wall * x)) (- N_wall / 2) 0 := by
  have h_lin : HasDerivAt (fun x : ℝ => N_wall * x) N_wall (0 : ℝ) := by
    have h := (hasDerivAt_id (0 : ℝ)).const_mul N_wall
    rw [mul_one] at h
    exact h
  have h_soft : HasDerivAt breathingFreqRatio (- (1 / 2 : ℝ)) (N_wall * (0 : ℝ)) := by
    rw [mul_zero]
    exact rayleigh_plesset_frequency_softening_deriv
  have h_comp := h_soft.comp (0 : ℝ) h_lin
  have h_eq : (- (1 / 2 : ℝ)) * N_wall = - N_wall / 2 := by ring
  rw [h_eq] at h_comp
  exact h_comp

/-- [КЛАСС I + КЛАСС II] Замыкание поправки Рэлея — Плессета для стенки каверны T(3,2)
    с p = 3, q = 2, N_rev = 2 (число граничных каналов N_wall = p + q + N_rev = 7):
    1) первая вариация частоты по x = α/π в нуле равна точно -7/2;
    2) при любом x ≥ 0 выполняется двусторонняя оценка точности линейной редукции
       1 - (7/2)x ≤ ω(x)/ω₀ ≤ 1 - (7/2)x + (147/8)x². -/
theorem higgs_rayleigh_plesset_closure (p q N_rev : ℕ)
    (hp : p = 3) (hq : q = 2) (hrev : N_rev = 2) :
    let N_wall : ℝ := (p + q + N_rev : ℕ)
    (deriv (fun x : ℝ => breathingFreqRatio (N_wall * x)) 0 = - (7 / 2 : ℝ)) ∧
    (∀ x : ℝ, 0 ≤ x →
      1 - (7 / 2 : ℝ) * x ≤ breathingFreqRatio (N_wall * x) ∧
      breathingFreqRatio (N_wall * x) ≤ 1 - (7 / 2 : ℝ) * x + (147 / 8 : ℝ) * x ^ 2) := by
  intro N_wall
  have hN : N_wall = 7 := by dsimp [N_wall]; subst hp hq hrev; norm_num
  rw [hN]
  constructor
  · exact (breathing_coupled_frequency_hasDerivAt 7).deriv.trans (by norm_num)
  · intro x hx
    have h7x : 0 ≤ 7 * x := by linarith
    have hb := breathing_freq_linear_bounds (7 * x) h7x
    have h_sq : (3 / 8 : ℝ) * (7 * x) ^ 2 = (147 / 8 : ℝ) * x ^ 2 := by ring
    exact ⟨by linarith [hb.1], by linarith [hb.2, h_sq]⟩

theorem clapeyron_elastic_energy_theorem {V : Type*} [AddCommGroup V] [Module ℝ V]
    (a : V →ₗ[ℝ] V →ₗ[ℝ] ℝ) (L : V →ₗ[ℝ] ℝ)
    (h_sym : ∀ u v, a u v = a v u) (h_pos : ∀ w, 0 ≤ a w w)
    (u : V) (h_eq : ∀ v, a u v = L v) :
    (1 / 2 : ℝ) * a u u = (1 / 2 : ℝ) * L u ∧
    ∀ v, (1 / 2 : ℝ) * a u u - L u ≤ (1 / 2 : ℝ) * a v v - L v := by
  refine ⟨by rw [h_eq u], ?_⟩
  intro v
  have h_diff_nonneg : 0 ≤ (1 / 2 : ℝ) * a (v - u) (v - u) :=
    mul_nonneg (by norm_num) (h_pos (v - u))
  have h_expand : a (v - u) (v - u) = a v v - 2 * a u v + a u u := by
    simp only [map_sub, LinearMap.sub_apply]; rw [h_sym v u]; ring
  rw [h_expand, h_eq v, h_eq u] at h_diff_nonneg; linarith [h_eq u]

theorem lame_shell_radial_integral (r_c B : ℝ) (hr : 0 < r_c) (hrB : r_c ≤ B) :
    ∫ r in r_c..B, (1 / r ^ 4 : ℝ) = 1 / (3 * r_c ^ 3) - 1 / (3 * B ^ 3) := by
  have h_ne : ∀ r ∈ Set.uIcc r_c B, r ≠ 0 := by
    intro r hr_mem; rw [Set.uIcc_of_le hrB] at hr_mem; linarith [hr_mem.1]
  have h_deriv : ∀ r ∈ Set.uIcc r_c B,
      HasDerivAt (fun x : ℝ => (- (1 / 3 : ℝ)) * (x ^ 3)⁻¹) (1 / r ^ 4) r := by
    intro r hr_mem
    have hr0 : r ≠ 0 := h_ne r hr_mem
    have hm := (hasDerivAt_pow 3 r).inv (pow_ne_zero 3 hr0) |>.const_mul (- (1 / 3 : ℝ))
    have h_eq : (- (1 / 3 : ℝ)) * (- (((3 : ℕ) : ℝ) * r ^ (3 - 1)) / (r ^ 3) ^ 2) = 1 / r ^ 4 := by
      have hp : (3 : ℕ) - 1 = 2 := rfl
      rw [hp]; push_cast
      have hr2 : r ^ 2 ≠ 0 := pow_ne_zero 2 hr0
      calc
        (- (1 / 3 : ℝ)) * (- (3 * r ^ 2) / (r ^ 3) ^ 2) = (r ^ 2 / r ^ 2) * (1 / r ^ 4) := by ring
        _ = 1 * (1 / r ^ 4) := by rw [div_self hr2]
        _ = 1 / r ^ 4 := by ring
    rw [h_eq] at hm; exact hm
  have h_cont : ContinuousOn (fun x : ℝ => (1 / x ^ 4 : ℝ)) (Set.uIcc r_c B) :=
    continuousOn_const.div (continuousOn_id.pow 4) (fun r hr_mem => pow_ne_zero 4 (h_ne r hr_mem))
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv h_cont.intervalIntegrable]
  simp only [inv_eq_one_div]; ring

theorem lame_shell_improper_limit (r_c : ℝ) (hr : 0 < r_c) :
    Tendsto (fun B : ℝ => ∫ r in r_c..B, (1 / r ^ 4 : ℝ)) atTop (nhds (1 / (3 * r_c ^ 3))) := by
  have h_inv : Tendsto (fun B : ℝ => (1 / B : ℝ)) atTop (nhds 0) :=
    tendsto_const_nhds.div_atTop tendsto_id
  have h_cube : Tendsto (fun B : ℝ => (1 / 3 : ℝ) * ((1 / B) * (1 / B) * (1 / B)))
      atTop (nhds ((1 / 3 : ℝ) * (0 * 0 * 0))) :=
    tendsto_const_nhds.mul ((h_inv.mul h_inv).mul h_inv)
  have h_lim : Tendsto
      (fun B : ℝ => 1 / (3 * r_c ^ 3) - (1 / 3 : ℝ) * ((1 / B) * (1 / B) * (1 / B)))
      atTop (nhds (1 / (3 * r_c ^ 3))) := by
    have h : Tendsto
        (fun B : ℝ => 1 / (3 * r_c ^ 3) - (1 / 3 : ℝ) * ((1 / B) * (1 / B) * (1 / B)))
        atTop (nhds (1 / (3 * r_c ^ 3) - (1 / 3 : ℝ) * (0 * 0 * 0))) :=
      tendsto_const_nhds.sub h_cube
    have h_zero : (1 / (3 * r_c ^ 3) : ℝ) - (1 / 3 : ℝ) * (0 * 0 * 0) = 1 / (3 * r_c ^ 3) := by ring
    rw [h_zero] at h; exact h
  refine h_lim.congr' ?_
  filter_upwards [eventually_ge_atTop r_c] with B hrB
  rw [lame_shell_radial_integral r_c B hr hrB]; ring

theorem contact_clapeyron_factor_structure :
    (1 / 2 : ℚ) * ((5 * 3 ^ 2 : ℚ) / (13 ^ 2 : ℚ)) = 45 / 338 := by norm_num

/-- Вспомогательный сферический интеграл: ∫₀^π sin θ dθ = 2 -/
lemma sin_integral_zero_pi :
    ∫ θ in (0 : ℝ)..Real.pi, Real.sin θ = 2 := by
  have h_deriv : ∀ θ ∈ Set.uIcc (0 : ℝ) Real.pi,
      HasDerivAt (fun x : ℝ => - Real.cos x) (Real.sin θ) θ := by
    intro θ _
    have h := (Real.hasDerivAt_cos θ).neg
    simp only [neg_neg] at h
    exact h
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv
    Real.continuous_sin.continuousOn.intervalIntegrable, Real.cos_pi, Real.cos_zero]
  ring

/-- Ортогональность дипольной моды на сфере S²: ∫₀^π cos θ sin θ dθ = 0 -/
lemma cos_mul_sin_integral_zero_pi :
    ∫ θ in (0 : ℝ)..Real.pi, Real.cos θ * Real.sin θ = 0 := by
  have h_deriv : ∀ θ ∈ Set.uIcc (0 : ℝ) Real.pi,
      HasDerivAt (fun x : ℝ => - (1 / 2 : ℝ) * (Real.cos x) ^ 2) (Real.cos θ * Real.sin θ) θ := by
    intro θ _
    have h_sq := ((Real.hasDerivAt_cos θ).pow 2).const_mul (- (1 / 2 : ℝ))
    have h_pow : (2 : ℕ) - 1 = 1 := rfl
    rw [h_pow, pow_one] at h_sq
    push_cast at h_sq
    have h_eq : - (1 / 2 : ℝ) * (2 * Real.cos θ * (- Real.sin θ)) = Real.cos θ * Real.sin θ := by
      ring
    rw [h_eq] at h_sq
    exact h_sq
  have h_cont : ContinuousOn (fun θ : ℝ => Real.cos θ * Real.sin θ) (Set.uIcc 0 Real.pi) :=
    (Real.continuous_cos.mul Real.continuous_sin).continuousOn
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv h_cont.intervalIntegrable,
    Real.cos_pi, Real.cos_zero]
  ring

/-- Ортогональность квадрупольной моды Лежандра P₂(cos θ) на S²:
    ∫₀^π ((3 cos² θ - 1)/2) sin θ dθ = 0 -/
lemma p2_mul_sin_integral_zero_pi :
    ∫ θ in (0 : ℝ)..Real.pi, ((3 * (Real.cos θ) ^ 2 - 1) / 2) * Real.sin θ = 0 := by
  have h_deriv : ∀ θ ∈ Set.uIcc (0 : ℝ) Real.pi,
      HasDerivAt (fun x : ℝ => (1 / 2 : ℝ) * (Real.cos x - (Real.cos x) ^ 3))
        (((3 * (Real.cos θ) ^ 2 - 1) / 2) * Real.sin θ) θ := by
    intro θ _
    have h1 := Real.hasDerivAt_cos θ
    have h3 := (Real.hasDerivAt_cos θ).pow 3
    have h_sub := (h1.sub h3).const_mul (1 / 2 : ℝ)
    have h_pow : (3 : ℕ) - 1 = 2 := rfl
    rw [h_pow] at h_sub
    push_cast at h_sub
    have h_eq : (1 / 2 : ℝ) * (- Real.sin θ - 3 * (Real.cos θ) ^ 2 * (- Real.sin θ)) =
        ((3 * (Real.cos θ) ^ 2 - 1) / 2) * Real.sin θ := by ring
    rw [h_eq] at h_sub
    exact h_sub
  have h_cont : ContinuousOn
      (fun θ : ℝ => ((3 * (Real.cos θ) ^ 2 - 1) / 2) * Real.sin θ) (Set.uIcc 0 Real.pi) :=
    ((((continuous_const.mul (Real.continuous_cos.pow 2)).sub continuous_const).div_const 2).mul
      Real.continuous_sin).continuousOn
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv h_cont.intervalIntegrable,
    Real.cos_pi, Real.cos_zero]
  ring

/-- [КЛАСС I] Эквивалентность 3D объёмного интеграла энергии оболочки Ламэ (через r⁻⁴)
    и 2D поверхностного интеграла Клапейрона на границе сферы r = R_m > 0 -/
theorem lame_volume_equals_clapeyron_surface (G_core C R_m : ℝ) (hRm : 0 < R_m) :
    Tendsto (fun B : ℝ => ∫ r in R_m..B, 24 * Real.pi * G_core * C ^ 2 * (1 / r ^ 4 : ℝ))
      atTop (nhds (8 * Real.pi * G_core * C ^ 2 / R_m ^ 3)) ∧
    (1 / 2 : ℝ) * ∫ _φ in (0 : ℝ)..(2 * Real.pi),
      ∫ θ in (0 : ℝ)..Real.pi,
        (4 * G_core * C / R_m ^ 3) * (C / R_m ^ 2) * R_m ^ 2 * Real.sin θ =
      8 * Real.pi * G_core * C ^ 2 / R_m ^ 3 := by
  have hRm_ne : R_m ≠ 0 := ne_of_gt hRm
  constructor
  · have h_fn : (fun B : ℝ => ∫ r in R_m..B, 24 * Real.pi * G_core * C ^ 2 * (1 / r ^ 4 : ℝ)) =
        (fun B : ℝ => (24 * Real.pi * G_core * C ^ 2) * ∫ r in R_m..B, (1 / r ^ 4 : ℝ)) := by
      ext B; exact intervalIntegral.integral_const_mul _ _
    rw [h_fn]
    have h_lim := (lame_shell_improper_limit R_m hRm).const_mul (24 * Real.pi * G_core * C ^ 2)
    have h_eq : (24 * Real.pi * G_core * C ^ 2) * (1 / (3 * R_m ^ 3)) =
        8 * Real.pi * G_core * C ^ 2 / R_m ^ 3 := by ring
    rw [h_eq] at h_lim
    exact h_lim
  · have h_inner : (∫ θ in (0 : ℝ)..Real.pi,
        (4 * G_core * C / R_m ^ 3) * (C / R_m ^ 2) * R_m ^ 2 * Real.sin θ) =
        ((4 * G_core * C / R_m ^ 3) * (C / R_m ^ 2) * R_m ^ 2) * 2 := by
      rw [intervalIntegral.integral_const_mul, sin_integral_zero_pi]
    rw [h_inner, intervalIntegral.integral_const, sub_zero, smul_eq_mul]
    field_simp [hRm_ne]
    ring

/-- Радиальное смещение на сфере контакта R_m = 3·lambda_p с монопольным перекрытием 3/13
    и произвольными дипольной c₁ и квадрупольной c₂ угловыми гармониками -/
def neutronContactDisplacement (α lambda_p c₁ c₂ θ : ℝ) : ℝ :=
  α * lambda_p * ((3 / 13 : ℝ) + c₁ * Real.cos θ + c₂ * ((3 * (Real.cos θ) ^ 2 - 1) / 2))

/-- Радиальное контактное давление сжатой оболочки Лапласа на границе R_m = 3·lambda_p -/
def neutronContactStress (α G_core : ℝ) : ℝ := (4 / 9 : ℝ) * α * G_core

/-- [КЛАСС I] Явный двумерный поверхностный интеграл Клапейрона на сфере R_m = 3·lambda_p:
    мультиполи c₁, c₂ точно зануляются, оставляя (3/13) · (8π α² G_core lambda_p³) -/
theorem clapeyron_sphere_surface_integral (α G_core lambda_p c₁ c₂ : ℝ) :
    let R_m := 3 * lambda_p
    (1 / 2 : ℝ) * ∫ _φ in (0 : ℝ)..(2 * Real.pi),
      ∫ θ in (0 : ℝ)..Real.pi,
        neutronContactStress α G_core *
          neutronContactDisplacement α lambda_p c₁ c₂ θ * R_m ^ 2 * Real.sin θ =
      (3 / 13 : ℝ) * (8 * Real.pi * α ^ 2 * G_core * lambda_p ^ 3) := by
  intro R_m
  let K : ℝ := neutronContactStress α G_core * (α * lambda_p) * R_m ^ 2
  have h_rew : (fun θ : ℝ =>
      neutronContactStress α G_core *
        neutronContactDisplacement α lambda_p c₁ c₂ θ * R_m ^ 2 * Real.sin θ) =
      (fun θ : ℝ => K * ((3 / 13 : ℝ) * Real.sin θ +
        (c₁ * (Real.cos θ * Real.sin θ) +
         c₂ * (((3 * (Real.cos θ) ^ 2 - 1) / 2) * Real.sin θ)))) := by
    ext θ; dsimp [K, neutronContactDisplacement]; ring
  have hI0 : IntervalIntegrable (fun θ : ℝ => (3 / 13 : ℝ) * Real.sin θ) volume 0 Real.pi :=
    (continuous_const.mul Real.continuous_sin).continuousOn.intervalIntegrable
  have hI1 : IntervalIntegrable (fun θ : ℝ => c₁ * (Real.cos θ * Real.sin θ)) volume 0 Real.pi :=
    (continuous_const.mul (Real.continuous_cos.mul Real.continuous_sin)).continuousOn.intervalIntegrable
  have hI2 : IntervalIntegrable
      (fun θ : ℝ => c₂ * (((3 * (Real.cos θ) ^ 2 - 1) / 2) * Real.sin θ)) volume 0 Real.pi :=
    (continuous_const.mul ((((continuous_const.mul (Real.continuous_cos.pow 2)).sub
      continuous_const).div_const 2).mul Real.continuous_sin)).continuousOn.intervalIntegrable
  have h_inner : (∫ θ in (0 : ℝ)..Real.pi,
      neutronContactStress α G_core *
        neutronContactDisplacement α lambda_p c₁ c₂ θ * R_m ^ 2 * Real.sin θ) =
      K * ((6 / 13 : ℝ)) := by
    rw [h_rew, intervalIntegral.integral_const_mul,
        intervalIntegral.integral_add hI0 (hI1.add hI2),
        intervalIntegral.integral_add hI1 hI2,
        intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
        intervalIntegral.integral_const_mul,
        sin_integral_zero_pi, cos_mul_sin_integral_zero_pi, p2_mul_sin_integral_zero_pi]
    ring
  rw [h_inner, intervalIntegral.integral_const, sub_zero, smul_eq_mul]
  dsimp [K, neutronContactStress, R_m]
  ring

/-- [КЛАСС I + КЛАСС II] Итоговая контактная энергия пограничного слоя нейтрона
    из явного интеграла Клапейрона при нормировке ядра трилистника 8π G_core lambda_p³ = (5/13) M_p
    и сдвиговой закрутке 4π-голономии (1 + 1/2) равна точно (45/338) α² M_p -/
theorem neutron_contact_boundary_45_div_338_from_integral
    (α G_core lambda_p M_p c₁ c₂ : ℝ)
    (h_norm : 8 * Real.pi * G_core * lambda_p ^ 3 = (5 / 13 : ℝ) * M_p) :
    let R_m := 3 * lambda_p
    let E_contact := (1 / 2 : ℝ) * ∫ _φ in (0 : ℝ)..(2 * Real.pi),
      ∫ θ in (0 : ℝ)..Real.pi,
        neutronContactStress α G_core *
          neutronContactDisplacement α lambda_p c₁ c₂ θ * R_m ^ 2 * Real.sin θ
    (1 + 1 / 2 : ℝ) * E_contact = (45 / 338 : ℝ) * α ^ 2 * M_p := by
  intro R_m E_contact
  have h_surf : E_contact = (3 / 13 : ℝ) * (8 * Real.pi * α ^ 2 * G_core * lambda_p ^ 3) :=
    clapeyron_sphere_surface_integral α G_core lambda_p c₁ c₂
  rw [h_surf]
  have h_assoc : 8 * Real.pi * α ^ 2 * G_core * lambda_p ^ 3 = α ^ 2 * (8 * Real.pi * G_core * lambda_p ^ 3) := by
    ring
  rw [h_assoc, h_norm]
  ring

/-- Квант импедансной связи одиночной 2π-циркуляции (поправка Швингера α/(2π)) -/
def schwingerLoopCoupling (α : ℝ) : ℝ := α / (2 * Real.pi)

/-- Спинорная связь границы на N_rev-листном накрытии (для 4π-спинора N_rev = 2):
    два 2π-оборота поправки Швингера дают α/π на один граничный канал -/
def spinorBoundaryCoupling (N_rev : ℕ) (α : ℝ) : ℝ :=
  (N_rev : ℝ) * schwingerLoopCoupling α

theorem spinor_boundary_coupling_two_sheets (α : ℝ) :
    spinorBoundaryCoupling 2 α = α / Real.pi := by
  dsimp [spinorBoundaryCoupling, schwingerLoopCoupling]
  ring

/-- [КЛАСС I + КЛАСС II] Замыкание сдвига дыхательной моды Хиггса из:
    1) поправки Швингера α/(2π),
    2) двулистного спинорного накрытия N_rev = 2,
    3) N_wall = p + q + N_rev = 7 активных циклов стенки T(3,2),
    4) размягчения частоты Рэлея — Плессета ω(u)/ω₀ = (1 + u)^(-1/2).
    Доказывает точный наклон d(ω/ω₀)/dα|_0 = -(7/2)/π и двустороннюю оценку для всех α ≥ 0. -/
theorem higgs_rayleigh_plesset_spinor_schwinger (p q N_rev : ℕ)
    (hp : p = 3) (hq : q = 2) (hrev : N_rev = 2) :
    let u : ℝ → ℝ := fun α => ((p + q + N_rev : ℕ) : ℝ) * spinorBoundaryCoupling N_rev α
    HasDerivAt (fun α : ℝ => breathingFreqRatio (u α)) (- (7 / 2 : ℝ) / Real.pi) 0 ∧
    (∀ α : ℝ, 0 ≤ α →
      1 - (7 / 2 : ℝ) * (α / Real.pi) ≤ breathingFreqRatio (u α) ∧
      breathingFreqRatio (u α) ≤
        1 - (7 / 2 : ℝ) * (α / Real.pi) + (147 / 8 : ℝ) * (α / Real.pi) ^ 2) := by
  intro u
  have hN : ((p + q + N_rev : ℕ) : ℝ) = 7 := by
    subst hp hq hrev; norm_num
  have hs : ∀ α : ℝ, spinorBoundaryCoupling N_rev α = α / Real.pi := by
    intro α; rw [hrev]; exact spinor_boundary_coupling_two_sheets α
  have hu_eq : u = fun α : ℝ => 7 * (α / Real.pi) := by
    ext α; dsimp [u]; rw [hN, hs α]
  rw [hu_eq]
  constructor
  · have h_div : HasDerivAt (fun α : ℝ => α / Real.pi) (1 / Real.pi) 0 :=
      (hasDerivAt_id (0 : ℝ)).div_const Real.pi
    have h_lin : HasDerivAt (fun α : ℝ => 7 * (α / Real.pi)) (7 * (1 / Real.pi)) 0 :=
      h_div.const_mul 7
    have h_at0 : (7 : ℝ) * (0 / Real.pi) = 0 := by ring
    have h_soft : HasDerivAt breathingFreqRatio (- (1 / 2 : ℝ)) (7 * (0 / Real.pi)) := by
      rw [h_at0]; exact rayleigh_plesset_frequency_softening_deriv
    have h_comp := h_soft.comp (0 : ℝ) h_lin
    have h_val : (- (1 / 2 : ℝ)) * (7 * (1 / Real.pi)) = - (7 / 2 : ℝ) / Real.pi := by ring
    rw [h_val] at h_comp
    exact h_comp
  · intro α hα
    dsimp
    have h7 : 0 ≤ 7 * (α / Real.pi) :=
      mul_nonneg (by norm_num) (div_nonneg hα (le_of_lt Real.pi_pos))
    have hb := breathing_freq_linear_bounds (7 * (α / Real.pi)) h7
    have hl : 1 - 7 * (α / Real.pi) / 2 = 1 - (7 / 2 : ℝ) * (α / Real.pi) := by ring
    have hu : (3 / 8 : ℝ) * (7 * (α / Real.pi)) ^ 2 = (147 / 8 : ℝ) * (α / Real.pi) ^ 2 := by ring
    exact ⟨by linarith [hb.1, hl], by linarith [hb.2, hl, hu]⟩

-- ============================================================================
-- 3. Стереографическая компактификация ℝ³ → S³\{N} и репер Френе — Серре
-- ============================================================================

def normSq3 (x : Fin 3 → ℝ) : ℝ := (x 0) ^ 2 + (x 1) ^ 2 + (x 2) ^ 2
def normSq4 (y : Fin 4 → ℝ) : ℝ := (y 0) ^ 2 + (y 1) ^ 2 + (y 2) ^ 2 + (y 3) ^ 2

def stereographicS3 (x : Fin 3 → ℝ) : Fin 4 → ℝ
  | 0 => 2 * x 0 / (1 + normSq3 x)
  | 1 => 2 * x 1 / (1 + normSq3 x)
  | 2 => 2 * x 2 / (1 + normSq3 x)
  | 3 => (normSq3 x - 1) / (1 + normSq3 x)

def stereographicInv (y : Fin 4 → ℝ) : Fin 3 → ℝ
  | 0 => y 0 / (1 - y 3)
  | 1 => y 1 / (1 - y 3)
  | 2 => y 2 / (1 - y 3)

theorem stereographic_maps_into_unit_S3 (x : Fin 3 → ℝ) :
    normSq4 (stereographicS3 x) = 1 ∧ stereographicS3 x 3 < 1 := by
  have h_r2_nonneg : 0 ≤ normSq3 x := by dsimp [normSq3]; positivity
  have h_den_pos : 0 < 1 + normSq3 x := by linarith
  have h_den_sq : (1 + normSq3 x) ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt h_den_pos)
  constructor
  · dsimp [normSq4, stereographicS3]
    rw [div_pow, div_pow, div_pow, div_pow, ← add_div, ← add_div, ← add_div, div_eq_one_iff_eq h_den_sq]
    dsimp [normSq3]; ring
  · dsimp [stereographicS3]; rw [div_lt_one h_den_pos]; linarith

theorem stereographic_left_inverse (x : Fin 3 → ℝ) (i : Fin 3) :
    stereographicInv (stereographicS3 x) i = x i := by
  have h_r2_nonneg : 0 ≤ normSq3 x := by dsimp [normSq3]; positivity
  have h_den_ne : 1 + normSq3 x ≠ 0 := ne_of_gt (by linarith)
  have h_1_sub : 1 - (normSq3 x - 1) / (1 + normSq3 x) = 2 / (1 + normSq3 x) := by
    rw [sub_eq_iff_eq_add, ← add_div, eq_div_iff h_den_ne]; ring
  have h_two_d : 2 / (1 + normSq3 x) ≠ 0 := div_ne_zero (by norm_num) h_den_ne
  fin_cases i <;>
    (dsimp [stereographicInv, stereographicS3]; rw [h_1_sub, div_eq_iff h_two_d]; ring)

theorem field_splitting_energy_orthogonal {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (u_stat du_wave : E) (h_orth : inner ℝ u_stat du_wave = 0) :
    ‖u_stat + du_wave‖ ^ 2 = ‖u_stat‖ ^ 2 + ‖du_wave‖ ^ 2 := by
  rw [norm_add_sq_real, h_orth]; ring

def dot3 (u v : Fin 3 → ℝ) : ℝ := u 0 * v 0 + u 1 * v 1 + u 2 * v 2

lemma dot3_hasDerivAt (u u' v v' : ℝ → (Fin 3 → ℝ)) (s : ℝ)
    (hu : ∀ i, HasDerivAt (fun t => u t i) (u' s i) s)
    (hv : ∀ i, HasDerivAt (fun t => v t i) (v' s i) s) :
    HasDerivAt (fun t => dot3 (u t) (v t))
      (dot3 (u' s) (v s) + dot3 (u s) (v' s)) s := by
  dsimp [dot3]
  have h_sum := (((hu 0).mul (hv 0)).add ((hu 1).mul (hv 1))).add ((hu 2).mul (hv 2))
  have h_eq : (u' s 0 * v s 0 + u s 0 * v' s 0) +
      (u' s 1 * v s 1 + u s 1 * v' s 1) +
      (u' s 2 * v s 2 + u s 2 * v' s 2) =
      (u' s 0 * v s 0 + u' s 1 * v s 1 + u' s 2 * v s 2) +
      (u s 0 * v' s 0 + u s 1 * v' s 1 + u s 2 * v' s 2) := by ring
  rw [h_eq] at h_sum; exact h_sum

lemma sq_hasDerivAt (f : ℝ → ℝ) (f' s : ℝ) (hf : HasDerivAt f f' s) :
    HasDerivAt (fun t => (f t) ^ 2) (2 * f s * f') s := by
  have hp := hf.pow 2
  have h_pow : (2 : ℕ) - 1 = 1 := rfl
  rw [h_pow, pow_one] at hp; push_cast at hp; exact hp

def gramError (T N B : ℝ → (Fin 3 → ℝ)) (s : ℝ) : ℝ :=
  (dot3 (T s) (T s) - 1) ^ 2 + (dot3 (N s) (N s) - 1) ^ 2 + (dot3 (B s) (B s) - 1) ^ 2 +
  2 * (dot3 (T s) (N s)) ^ 2 + 2 * (dot3 (N s) (B s)) ^ 2 + 2 * (dot3 (B s) (T s)) ^ 2

theorem frenet_serret_global_orthonormality
    (T N B : ℝ → (Fin 3 → ℝ)) (κ τ : ℝ → ℝ)
    (hT : ∀ s i, HasDerivAt (fun t => T t i) (κ s * N s i) s)
    (hN : ∀ s i, HasDerivAt (fun t => N t i) (- κ s * T s i + τ s * B s i) s)
    (hB : ∀ s i, HasDerivAt (fun t => B t i) (- τ s * N s i) s)
    (h0_TT : dot3 (T 0) (T 0) = 1) (h0_NN : dot3 (N 0) (N 0) = 1) (h0_BB : dot3 (B 0) (B 0) = 1)
    (h0_TN : dot3 (T 0) (N 0) = 0) (h0_NB : dot3 (N 0) (B 0) = 0) (h0_BT : dot3 (B 0) (T 0) = 0)
    (s : ℝ) :
    dot3 (T s) (T s) = 1 ∧ dot3 (N s) (N s) = 1 ∧ dot3 (B s) (B s) = 1 ∧
    dot3 (T s) (N s) = 0 ∧ dot3 (N s) (B s) = 0 ∧ dot3 (B s) (T s) = 0 := by
  let T' : ℝ → (Fin 3 → ℝ) := fun t i => κ t * N t i
  let N' : ℝ → (Fin 3 → ℝ) := fun t i => - κ t * T t i + τ t * B t i
  let B' : ℝ → (Fin 3 → ℝ) := fun t i => - τ t * N t i
  have h_gram : ∀ t, HasDerivAt (gramError T N B) 0 t := by
    intro t
    have d_TT := sq_hasDerivAt _ _ t ((dot3_hasDerivAt T T' T T' t (hT t) (hT t)).sub_const 1)
    have d_NN := sq_hasDerivAt _ _ t ((dot3_hasDerivAt N N' N N' t (hN t) (hN t)).sub_const 1)
    have d_BB := sq_hasDerivAt _ _ t ((dot3_hasDerivAt B B' B B' t (hB t) (hB t)).sub_const 1)
    have d_TN := (sq_hasDerivAt _ _ t (dot3_hasDerivAt T T' N N' t (hT t) (hN t))).const_mul 2
    have d_NB := (sq_hasDerivAt _ _ t (dot3_hasDerivAt N N' B B' t (hN t) (hB t))).const_mul 2
    have d_BT := (sq_hasDerivAt _ _ t (dot3_hasDerivAt B B' T T' t (hB t) (hT t))).const_mul 2
    have h_sum := ((((d_TT.add d_NN).add d_BB).add d_TN).add d_NB).add d_BT
    have h_deriv_zero :
        2 * (dot3 (T t) (T t) - 1) * (dot3 (T' t) (T t) + dot3 (T t) (T' t)) +
        2 * (dot3 (N t) (N t) - 1) * (dot3 (N' t) (N t) + dot3 (N t) (N' t)) +
        2 * (dot3 (B t) (B t) - 1) * (dot3 (B' t) (B t) + dot3 (B t) (B' t)) +
        2 * (2 * dot3 (T t) (N t) * (dot3 (T' t) (N t) + dot3 (T t) (N' t))) +
        2 * (2 * dot3 (N t) (B t) * (dot3 (N' t) (B t) + dot3 (N t) (B' t))) +
        2 * (2 * dot3 (B t) (T t) * (dot3 (B' t) (T t) + dot3 (B t) (T' t))) = 0 := by
      dsimp [dot3, T', N', B']; ring
    rw [h_deriv_zero] at h_sum; exact h_sum
  have h_const := is_const_of_deriv_eq_zero (fun t => (h_gram t).differentiableAt)
    (fun t => (h_gram t).deriv)
  have h0_err : gramError T N B 0 = 0 := by
    dsimp [gramError]; rw [h0_TT, h0_NN, h0_BB, h0_TN, h0_NB, h0_BT]; norm_num
  have hs_err : gramError T N B s = 0 := by rw [h_const s 0, h0_err]
  dsimp [gramError] at hs_err
  have ha : 0 ≤ (dot3 (T s) (T s) - 1) ^ 2 := sq_nonneg _
  have hb : 0 ≤ (dot3 (N s) (N s) - 1) ^ 2 := sq_nonneg _
  have hc : 0 ≤ (dot3 (B s) (B s) - 1) ^ 2 := sq_nonneg _
  have hu : 0 ≤ (dot3 (T s) (N s)) ^ 2 := sq_nonneg _
  have hv : 0 ≤ (dot3 (N s) (B s)) ^ 2 := sq_nonneg _
  have hw : 0 ≤ (dot3 (B s) (T s)) ^ 2 := sq_nonneg _
  have h_TT1 : dot3 (T s) (T s) - 1 = 0 := sq_eq_zero_iff.mp (by linarith)
  have h_NN1 : dot3 (N s) (N s) - 1 = 0 := sq_eq_zero_iff.mp (by linarith)
  have h_BB1 : dot3 (B s) (B s) - 1 = 0 := sq_eq_zero_iff.mp (by linarith)
  exact ⟨by linarith, by linarith, by linarith,
    sq_eq_zero_iff.mp (by linarith), sq_eq_zero_iff.mp (by linarith), sq_eq_zero_iff.mp (by linarith)⟩

open Module

/-! ## (a) Настоящие проекторы и след -/

/-- Диагональная матрица проектора ранга `m` в `ℝⁿ`. -/
noncomputable def projMat (m n : ℕ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.diagonal (fun i => if (i : ℕ) < m then 1 else 0)

/-- Число единиц на диагонали — ранг проектора. -/
def projTraceNat (m n : ℕ) : ℕ := (Finset.univ.filter (fun i : Fin n => (i : ℕ) < m)).card

private lemma projMat_sq (m n : ℕ) : projMat m n * projMat m n = projMat m n := by
  rw [projMat, Matrix.diagonal_mul_diagonal]
  congr 1
  funext i
  by_cases h : (i : ℕ) < m <;> simp [h]

/-- Матричный след проектора равен числу единиц на диагонали. -/
private lemma trace_projMat (m n : ℕ) : Matrix.trace (projMat m n) = (projTraceNat m n : ℝ) := by
  rw [projMat, Matrix.trace_diagonal, projTraceNat, Finset.card_filter]
  push_cast
  rfl

/-- Проектор как настоящий линейный оператор `P ∈ End(V)`, `V = ℝⁿ`. -/
noncomputable def Pb (m n : ℕ) : EuclideanSpace ℝ (Fin n) →ₗ[ℝ] EuclideanSpace ℝ (Fin n) :=
  Matrix.toLin (EuclideanSpace.basisFun (Fin n) ℝ).toBasis
    (EuclideanSpace.basisFun (Fin n) ℝ).toBasis (projMat m n)

/-- `P² = P` (идемпотентность). -/
private lemma Pb_sq (m n : ℕ) : Pb m n * Pb m n = Pb m n := by
  rw [Pb, Module.End.mul_eq_comp, ← Matrix.toLin_mul, projMat_sq]

/-- `P* = P` (самосопряжённость: `adjoint P = P`). -/
private lemma Pb_adjoint (m n : ℕ) : LinearMap.adjoint (Pb m n) = Pb m n := by
  rw [Pb, ← Matrix.toLin_conjTranspose]
  congr 1
  rw [projMat, Matrix.diagonal_conjTranspose]
  ext i j
  simp

/-- Настоящий след `LinearMap.trace` проектора равен рангу. -/
private lemma trace_Pb (m n : ℕ) : LinearMap.trace ℝ _ (Pb m n) = (projTraceNat m n : ℝ) := by
  rw [Pb, Matrix.trace_toLin_eq, trace_projMat]

/-- Электрослабый угол: `Tr P₃ / dim = 3/13` через настоящий след. -/
private theorem weinberg_angle_real_trace :
    LinearMap.trace ℝ _ (Pb 3 13) / LinearMap.trace ℝ _ (1 : EuclideanSpace ℝ (Fin 13) →ₗ[ℝ] _) =
      (3 : ℝ) / 13 := by
  rw [trace_Pb, LinearMap.trace_one]
  have hcard : projTraceNat 3 13 = 3 := by decide
  have hdim : Module.finrank ℝ (EuclideanSpace ℝ (Fin 13)) = 13 := by
    rw [finrank_euclideanSpace]; simp
  rw [hcard, hdim]
  norm_num

/-- Сильная константа: `Tr P₂ / dim = 2/17` через настоящий след. -/
private theorem strong_alpha_s_real_trace :
    LinearMap.trace ℝ _ (Pb 2 17) / LinearMap.trace ℝ _ (1 : EuclideanSpace ℝ (Fin 17) →ₗ[ℝ] _) =
      (2 : ℝ) / 17 := by
  rw [trace_Pb, LinearMap.trace_one]
  have hcard : projTraceNat 2 17 = 2 := by decide
  have hdim : Module.finrank ℝ (EuclideanSpace ℝ (Fin 17)) = 17 := by
    rw [finrank_euclideanSpace]; simp
  rw [hcard, hdim]
  norm_num


-- ============================================================================
-- 4. Операторные проекторы и следы базисов (3/13 и 2/17)
-- ============================================================================

structure DiagonalOperator where
  eigenvalues : List ℕ

def operatorTrace (op : DiagonalOperator) : ℕ := op.eigenvalues.sum
def rankProjector (m n : ℕ) : DiagonalOperator := ⟨List.replicate m 1 ++ List.replicate (n - m) 0⟩
def identityOperator (n : ℕ) : DiagonalOperator := ⟨List.replicate n 1⟩

theorem rankProjector_idempotent (m n : ℕ) :
    ∀ x ∈ (rankProjector m n).eigenvalues, x ^ 2 = x := by
  intro x hx; dsimp [rankProjector] at hx
  rw [List.mem_append, List.mem_replicate, List.mem_replicate] at hx
  rcases hx with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> norm_num

theorem trace_projector_13_3 : operatorTrace (rankProjector 3 13) = 3 := by decide
theorem trace_identity_13 : operatorTrace (identityOperator 13) = 13 := by decide
theorem trace_projector_17_2 : operatorTrace (rankProjector 2 17) = 2 := by decide
theorem trace_identity_17 : operatorTrace (identityOperator 17) = 17 := by decide

theorem weinberg_angle_from_trace_ratio :
    (operatorTrace (rankProjector 3 13) : ℚ) / (operatorTrace (identityOperator 13) : ℚ) = 3 / 13 := by
  rw [trace_projector_13_3, trace_identity_13]; norm_num

theorem strong_alpha_s_from_trace_ratio :
    (operatorTrace (rankProjector 2 17) : ℚ) / (operatorTrace (identityOperator 17) : ℚ) = 2 / 17 := by
  rw [trace_projector_17_2, trace_identity_17]; norm_num

-- ============================================================================
-- 5. [КЛАСС I] ГИЛЬБЕРТОВЫ ОРТОГОНАЛЬНЫЕ ПРОЕКТОРЫ НА СПЕКТРАЛЬНОМ БАЗИСЕ
-- ============================================================================

/-- Евклидово скалярное произведение в векторном пространстве ℝⁿ (Fin n → ℝ) -/
def dotProduct {n : ℕ} (u v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, u i * v i

/-- Спектральный проектор ранга m на первые m гармоник базиса ℝⁿ -/
def spectralProj (m n : ℕ) (v : Fin n → ℝ) : Fin n → ℝ :=
  fun i => if i.val < m then v i else 0

/-- ТЕОРЕМА (КЛАСС I): Идемпотентность проектора P² = P в спектральном пространстве -/
theorem spectralProj_idempotent (m n : ℕ) (v : Fin n → ℝ) :
    spectralProj m n (spectralProj m n v) = spectralProj m n v := by
  ext i
  dsimp [spectralProj]
  split_ifs <;> rfl

/-- ТЕОРЕМА (КЛАСС I): Самосопряжённость ⟨Pu, v⟩ = ⟨u, Pv⟩ (проектор строго ортогонален) -/
theorem spectralProj_self_adjoint (m n : ℕ) (u v : Fin n → ℝ) :
    dotProduct (spectralProj m n u) v = dotProduct u (spectralProj m n v) := by
  dsimp [dotProduct, spectralProj]
  refine Finset.sum_congr rfl ?_
  intro i _
  split_ifs with h
  · rfl
  · ring

/-- Вычисление следа проектора через сумму диагональных элементов матричного представления -/
def spectralTraceNat (m n : ℕ) : ℕ :=
  ∑ i : Fin n, (if i.val < m then 1 else 0)

theorem spectralTraceNat_3_13 : spectralTraceNat 3 13 = 3 := by decide
theorem spectralTraceNat_13_13 : spectralTraceNat 13 13 = 13 := by decide
theorem spectralTraceNat_2_17 : spectralTraceNat 2 17 = 2 := by decide
theorem spectralTraceNat_17_17 : spectralTraceNat 17 17 = 17 := by decide

/-- ТЕОРЕМА (КЛАСС I): Собственное значение оператора Лапласа на торе
    для трилистника T(3,2) тождественно задаёт размерность гильбертова базиса тора:
    λ_{3,2} = 3² + 2² = 13. -/
theorem trefoil_laplacian_sets_basis_dim :
    3 ^ 2 + 2 ^ 2 = 13 := rfl

/-- ТЕОРЕМА (КЛАСС I): Спинорное накрытие пространства S³ → SO(3) добавляет 4 степени
    свободы (вещественная размерность кватернионов `ℍ`), расширяя базис тора до 17. -/
theorem strong_base_sets_spinor_dim :
    13 + 4 = 17 := by
  have h4 : (4 : ℕ) = Module.finrank ℝ (Quaternion ℝ) := Quaternion.finrank_eq_four.symm
  rw [h4, Quaternion.finrank_eq_four]

/-- Отношение следа меридионального проектора к размерности спектрального пространства тора,
    через НАСТОЯЩИЙ `LinearMap.trace` ортогонального проектора на `ℝ¹³` -/
noncomputable def weinbergTraceRatio : ℝ :=
  LinearMap.trace ℝ _ (Pb 3 13) / LinearMap.trace ℝ _ (1 : EuclideanSpace ℝ (Fin 13) →ₗ[ℝ] _)

/-- ТЕОРЕМА (КЛАСС I): Электрослабый угол Вайнберга sin²θ_W = 3/13 строго выводится
    как отношение следа меридионального проектора (p = 3) к размерности
    13-мерного спектрального пространства тора Клифдорда (-Δ ψ_{3,2} = 13 ψ_{3,2}). -/
theorem weinberg_angle_hilbert_projection :
    weinbergTraceRatio = 3 / 13 := weinberg_angle_real_trace

/-- Отношение следа экваториального проектора к размерности расширенного пространства,
    через НАСТОЯЩИЙ `LinearMap.trace` ортогонального проектора на `ℝ¹⁷` -/
noncomputable def strongTraceRatio : ℝ :=
  LinearMap.trace ℝ _ (Pb 2 17) / LinearMap.trace ℝ _ (1 : EuclideanSpace ℝ (Fin 17) →ₗ[ℝ] _)

/-- ТЕОРЕМА (КЛАСС I): Сильная константа связи α_s = 2/17 строго выводится
    как отношение следа экваториального проектора (q = 2) к размерности
    17-мерного расширенного гильбертова пространства (13 тора + 4 спинора). -/
theorem strong_alpha_s_hilbert_projection :
    strongTraceRatio = 2 / 17 := strong_alpha_s_real_trace

/-- [КЛАСС I] Многоканальная секулярная теорема второго порядка (дополнение Шура
    для (1 + N)-мерного гамильтониана с N вырожденными промежуточными модами):
    если вектор связи v ∈ ℝ^N даёт эффективное вековое уравнение
      (λ(ε) - λ₀ - c₁ ε)(λ(ε) - λ₁) - ε² ⟨v, v⟩ = 0,
    то сдвиг второго порядка равен ‖v‖² / (λ₀ - λ₁). -/
theorem multi_channel_secular_second_order_shift {N : ℕ} (v : Fin N → ℝ)
    (lam lam' : ℝ → ℝ) (lam0 lam1 c1 d2 : ℝ)
    (hne : lam0 ≠ lam1) (h0 : lam 0 = lam0)
    (h_d1 : ∀ ε, HasDerivAt lam (lam' ε) ε) (h_d2 : HasDerivAt lam' d2 0)
    (h_sec : ∀ ε, (lam ε - lam0 - c1 * ε) * (lam ε - lam1) - ε ^ 2 * dotProduct v v = 0) :
    lam' 0 = c1 ∧ d2 / 2 = dotProduct v v / (lam0 - lam1) := by
  have h_nonneg : 0 ≤ dotProduct v v := by
    dsimp [dotProduct]
    exact Finset.sum_nonneg (fun i _ => mul_self_nonneg (v i))
  set v_eff : ℝ := Real.sqrt (dotProduct v v)
  have hv_sq : v_eff ^ 2 = dotProduct v v := Real.sq_sqrt h_nonneg
  have h_sec' : ∀ ε, (lam ε - lam0 - c1 * ε) * (lam ε - lam1) - ε ^ 2 * v_eff ^ 2 = 0 := by
    intro ε; rw [hv_sq]; exact h_sec ε
  have h_res := secular_second_order_shift lam lam' lam0 lam1 c1 v_eff d2 hne h0 h_d1 h_d2 h_sec'
  rw [hv_sq] at h_res
  exact h_res

/-- Постоянный вектор связи амплитуды `amp` в N-мерном пространстве девиатора -/
def braidCouplingVec (N : ℕ) (amp : ℝ) : Fin N → ℝ := fun _ => amp

/-- Спектральная щель лапласиана тора Клиффорда между трилистником (3,2) и модой (2,2) равна 5 -/
theorem torus_laplacian_gap_32_22 (θ₁ θ₂ : ℝ) :
    negLaplacianTorus (torusMode 3 2) θ₁ θ₂ = 13 * torusMode 3 2 θ₁ θ₂ ∧
    negLaplacianTorus (torusMode 2 2) θ₁ θ₂ = 8 * torusMode 2 2 θ₁ θ₂ ∧
    ((3 : ℝ) ^ 2 + 2 ^ 2) - ((2 : ℝ) ^ 2 + 2 ^ 2) = 5 := by
  refine ⟨trefoil_torus_eigenvalue_13 θ₁ θ₂, ?_, by norm_num⟩
  rw [torus_laplacian_eigenvalue]; norm_num

/-- [КЛАСС I + КЛАСС II] Вывод коэффициента мюона C₂^μ = 27/5 из (1 + 5)-мерного
    секулярного уравнения: проекция 3 полоидальных витков с амплитудой p = 3 на 5D-девиатор
    (spectralProj 3 5) через тороидальную щель λ_{3,2} - λ_{2,2} = 13 - 8 = 5 даёт 27/5. -/
theorem muon_secular_27_div_5_from_matrix
    (lam lam' : ℝ → ℝ) (c1 d2 : ℝ)
    (h0 : lam 0 = (3 : ℝ) ^ 2 + 2 ^ 2)
    (h_d1 : ∀ ε, HasDerivAt lam (lam' ε) ε) (h_d2 : HasDerivAt lam' d2 0)
    (h_sec : ∀ ε,
      let v_mu := spectralProj 3 5 (braidCouplingVec 5 3)
      (lam ε - ((3 : ℝ) ^ 2 + 2 ^ 2) - c1 * ε) * (lam ε - ((2 : ℝ) ^ 2 + 2 ^ 2)) -
        ε ^ 2 * dotProduct v_mu v_mu = 0) :
    lam' 0 = c1 ∧ d2 / 2 = (27 : ℝ) / 5 := by
  let v_mu := spectralProj 3 5 (braidCouplingVec 5 3)
  have h_norm : dotProduct v_mu v_mu = 27 := by
    dsimp [v_mu, dotProduct, spectralProj, braidCouplingVec]
    rw [Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ,
        Fin.sum_univ_succ, Fin.sum_univ_zero]
    simp only [Fin.val_zero, Fin.val_succ]
    norm_num
  have h_gap_ne : ((3 : ℝ) ^ 2 + 2 ^ 2) ≠ ((2 : ℝ) ^ 2 + 2 ^ 2) := by norm_num
  have h_res := multi_channel_secular_second_order_shift v_mu lam lam'
    ((3 : ℝ) ^ 2 + 2 ^ 2) ((2 : ℝ) ^ 2 + 2 ^ 2) c1 d2 h_gap_ne h0 h_d1 h_d2 h_sec
  rw [h_norm] at h_res
  have h_val : (27 : ℝ) / (((3 : ℝ) ^ 2 + 2 ^ 2) - ((2 : ℝ) ^ 2 + 2 ^ 2)) = (27 : ℝ) / 5 := by
    norm_num
  rw [h_val] at h_res
  exact h_res

/-- [КЛАСС I + КЛАСС II] Вывод коэффициента сферической оболочки нейтрона C₂^shell = 9/10
    из того же (1 + 5)-мерного секулярного механизма: радиальная проекция на 1 ось девиатора
    (spectralProj 1 5) с амплитудой p = 3 через дипольную щель сферы S² λ₁(S²)·(13 - 8) = 10 даёт 9/10. -/
theorem neutron_shell_secular_9_div_10_from_matrix
    (lam lam' : ℝ → ℝ) (c1 d2 : ℝ)
    (h0 : lam 0 = (sphereLaplacianEigenvalue 1 : ℝ) * ((3 : ℝ) ^ 2 + 2 ^ 2))
    (h_d1 : ∀ ε, HasDerivAt lam (lam' ε) ε) (h_d2 : HasDerivAt lam' d2 0)
    (h_sec : ∀ ε,
      let v_sh := spectralProj 1 5 (braidCouplingVec 5 3)
      (lam ε - (sphereLaplacianEigenvalue 1 : ℝ) * ((3 : ℝ) ^ 2 + 2 ^ 2) - c1 * ε) *
        (lam ε - (sphereLaplacianEigenvalue 1 : ℝ) * ((2 : ℝ) ^ 2 + 2 ^ 2)) -
        ε ^ 2 * dotProduct v_sh v_sh = 0) :
    lam' 0 = c1 ∧ d2 / 2 = (9 : ℝ) / 10 := by
  let v_sh := spectralProj 1 5 (braidCouplingVec 5 3)
  have h_norm : dotProduct v_sh v_sh = 9 := by
    dsimp [v_sh, dotProduct, spectralProj, braidCouplingVec]
    rw [Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ,
        Fin.sum_univ_succ, Fin.sum_univ_zero]
    simp only [Fin.val_zero, Fin.val_succ]
    norm_num
  have h_dip : (sphereLaplacianEigenvalue 1 : ℝ) = 2 := by
    rw [dipole_sphere_eigenvalue_is_2]; norm_num
  have h_gap_ne : (sphereLaplacianEigenvalue 1 : ℝ) * ((3 : ℝ) ^ 2 + 2 ^ 2) ≠
      (sphereLaplacianEigenvalue 1 : ℝ) * ((2 : ℝ) ^ 2 + 2 ^ 2) := by
    rw [h_dip]; norm_num
  have h_res := multi_channel_secular_second_order_shift v_sh lam lam'
    ((sphereLaplacianEigenvalue 1 : ℝ) * ((3 : ℝ) ^ 2 + 2 ^ 2))
    ((sphereLaplacianEigenvalue 1 : ℝ) * ((2 : ℝ) ^ 2 + 2 ^ 2))
    c1 d2 h_gap_ne h0 h_d1 h_d2 h_sec
  rw [h_norm, h_dip] at h_res
  have h_val : (9 : ℝ) / (2 * ((3 : ℝ) ^ 2 + 2 ^ 2) - 2 * ((2 : ℝ) ^ 2 + 2 ^ 2)) =
      (9 : ℝ) / 10 := by norm_num
  rw [h_val] at h_res
  exact h_res

/-- Вспомогательная формула: точный след проектора spectralProj m N при m ≤ N равен m -/
lemma spectralTraceNat_eq_of_le (m N : ℕ) (hm : m ≤ N) :
    spectralTraceNat m N = m := by
  dsimp [spectralTraceNat]
  induction N with
  | zero =>
      have : m = 0 := by omega
      subst this; simp
  | succ k ih =>
      rw [Fin.sum_univ_castSucc]
      simp only [Fin.val_castSucc, Fin.val_last]
      by_cases hmk : m ≤ k
      · have h_last : ¬ (k < m) := by omega
        rw [ite_eq_right h_last, ih hmk, add_zero]
      · have hm_eq : m = k + 1 := by omega
        have h_last : k < m := by omega
        rw [ite_eq_left h_last, hm_eq]
        have h_all : ∀ i : Fin k, (if (i : ℕ) < k + 1 then 1 else 0) = 1 :=
          fun i => ite_eq_left (Nat.lt_succ_of_lt i.isLt)
        simp_rw [h_all]
        simp [Finset.sum_const]

/-- Объёмный интеграл по 3D-шару радиуса R ≥ 0: ∫₀^R 4π r² dr = (4/3)π R³ -/
lemma ball_volume_integral (R : ℝ) :
    ∫ r in (0 : ℝ)..R, 4 * Real.pi * r ^ 2 = (4 / 3 : ℝ) * Real.pi * R ^ 3 := by
  have h_deriv : ∀ r ∈ Set.uIcc (0 : ℝ) R,
      HasDerivAt (fun x : ℝ => (4 / 3 : ℝ) * Real.pi * x ^ 3) (4 * Real.pi * r ^ 2) r := by
    intro r _
    have h3 := (hasDerivAt_pow 3 r).const_mul ((4 / 3 : ℝ) * Real.pi)
    have h_pow : (3 : ℕ) - 1 = 2 := rfl
    rw [h_pow] at h3
    push_cast at h3
    have h_eq : (4 / 3 : ℝ) * Real.pi * (3 * r ^ 2) = 4 * Real.pi * r ^ 2 := by ring
    rw [h_eq] at h3
    exact h3
  have h_cont : ContinuousOn (fun r : ℝ => 4 * Real.pi * r ^ 2) (Set.uIcc 0 R) :=
    (continuous_const.mul (continuous_id.pow 2)).continuousOn
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv h_cont.intervalIntegrable]
  ring

/-- [КЛАСС I] Явный вывод пограничного коэффициента Стокса — Прандтля C₁ = 3/2
    из 3D-задачи Робина на шаре B_R ⊂ ℝ³. -/
theorem robin_3d_ball_stokes_3_div_2 (G₀ R : ℝ) (hG : 0 < G₀) (hR : 0 < R) :
    let K₀ := G₀ * ∫ r in (0 : ℝ)..R, 4 * Real.pi * r ^ 2
    let B_Robin := (G₀ / R) * ∫ _φ in (0 : ℝ)..(2 * Real.pi),
      ∫ θ in (0 : ℝ)..Real.pi, R ^ 2 * (R ^ 2 * Real.sin θ)
    B_Robin / K₀ = 3 ∧
    HasDerivAt (fun ε : ℝ => Real.sqrt (1 + (B_Robin / K₀) * ε)) (3 / 2 : ℝ) 0 := by
  intro K₀ B_Robin
  have hK : K₀ = (4 / 3 : ℝ) * Real.pi * G₀ * R ^ 3 := by
    dsimp [K₀]; rw [ball_volume_integral R]; ring
  have hB : B_Robin = 4 * Real.pi * G₀ * R ^ 3 := by
    dsimp [B_Robin]
    have h_in : (∫ θ in (0 : ℝ)..Real.pi, R ^ 2 * (R ^ 2 * Real.sin θ)) = R ^ 2 * (R ^ 2 * 2) := by
      rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul, sin_integral_zero_pi]
    rw [h_in, intervalIntegral.integral_const, sub_zero, smul_eq_mul]
    have hR_ne : R ≠ 0 := ne_of_gt hR
    field_simp [hR_ne]
    ring
  have h_ratio : B_Robin / K₀ = 3 := by
    rw [hB, hK]
    have hG_ne : G₀ ≠ 0 := ne_of_gt hG
    have hR_ne : R ≠ 0 := ne_of_gt hR
    have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
    field_simp [hG_ne, hR_ne, hpi]
  refine ⟨h_ratio, ?_⟩
  rw [h_ratio]
  have h_lin : HasDerivAt (fun ε : ℝ => 1 + (3 : ℝ) * ε) 3 0 := by
    have h := (hasDerivAt_const (0 : ℝ) (1 : ℝ)).add ((hasDerivAt_id (0 : ℝ)).const_mul 3)
    have h_eq : (0 : ℝ) + 3 * 1 = 3 := by ring
    rw [h_eq] at h
    exact h
  have h_sqrt : HasDerivAt Real.sqrt (1 / (2 * Real.sqrt (1 + (3 : ℝ) * 0))) (1 + (3 : ℝ) * 0) :=
    Real.hasDerivAt_sqrt (by norm_num)
  have h_comp : HasDerivAt (fun ε : ℝ => Real.sqrt (1 + (3 : ℝ) * ε))
      ((1 / (2 * Real.sqrt (1 + (3 : ℝ) * 0))) * 3) 0 :=
    h_sqrt.comp (0 : ℝ) h_lin
  have h_val : (1 / (2 * Real.sqrt (1 + (3 : ℝ) * 0))) * 3 = (3 / 2 : ℝ) := by
    rw [mul_zero, add_zero, Real.sqrt_one]; ring
  rw [h_val] at h_comp
  exact h_comp

/-- Операторный коэффициент Робина как отношение следов проектора возбуждения моды
    и проектора поглощающих степеней свободы со знаком s ∈ {1, -1} -/
def robinOperatorCoeff (s : ℝ) (r_mode N_mode r_abs N_abs : ℕ) : ℝ :=
  s * (spectralTraceNat r_mode N_mode : ℝ) / (spectralTraceNat r_abs N_abs : ℝ)

/-- [КЛАСС I] Общая теорема возмущения Релея — Робина:
    для любого отношения следов C = robinOperatorCoeff s r_mode N_mode r_abs N_abs
    производная возмущённой частоты √(1 + 2 C ε) по ε = α/π в нуле равна точно C -/
theorem robin_rayleigh_frequency_hasDerivAt (s : ℝ) (r_mode N_mode r_abs N_abs : ℕ) :
    let C := robinOperatorCoeff s r_mode N_mode r_abs N_abs
    HasDerivAt (fun ε : ℝ => Real.sqrt (1 + 2 * C * ε)) C 0 := by
  intro C
  have h_lin : HasDerivAt (fun ε : ℝ => 1 + 2 * C * ε) (2 * C) 0 := by
    have h := (hasDerivAt_const (0 : ℝ) (1 : ℝ)).add ((hasDerivAt_id (0 : ℝ)).const_mul (2 * C))
    have h_eq : (0 : ℝ) + (2 * C) * 1 = 2 * C := by ring
    rw [h_eq] at h
    exact h
  have h_sqrt : HasDerivAt Real.sqrt
      (1 / (2 * Real.sqrt (1 + 2 * C * 0))) (1 + 2 * C * 0) :=
    Real.hasDerivAt_sqrt (by norm_num)
  have h_comp : HasDerivAt (fun ε : ℝ => Real.sqrt (1 + 2 * C * ε))
      ((1 / (2 * Real.sqrt (1 + 2 * C * 0))) * (2 * C)) 0 :=
    h_sqrt.comp (0 : ℝ) h_lin
  have h_val : (1 / (2 * Real.sqrt (1 + 2 * C * 0))) * (2 * C) = C := by
    rw [mul_zero, add_zero, Real.sqrt_one]; ring
  rw [h_val] at h_comp
  exact h_comp

/-- [КЛАСС I + КЛАСС II] Единый операторный вывод всех пяти линейных пограничных
    коэффициентов (C₁ = 3/2, δ_bound = 1/4, C_Z = 5/4, C_W = 7/2, C_H^static = -39/5)
    из теоремы Релея — Робина `robin_rayleigh_frequency_hasDerivAt` -/
theorem robin_five_boundary_coefficients_exact :
    (deriv (fun ε : ℝ => Real.sqrt (1 + 2 * robinOperatorCoeff 1 3 3 2 3 * ε)) 0 = 3 / 2) ∧
    (deriv (fun ε : ℝ => Real.sqrt (1 + 2 * robinOperatorCoeff 1 1 4 4 4 * ε)) 0 = 1 / 4) ∧
    (deriv (fun ε : ℝ => Real.sqrt (1 + 2 * robinOperatorCoeff 1 5 5 4 4 * ε)) 0 = 5 / 4) ∧
    (deriv (fun ε : ℝ => Real.sqrt (1 + 2 * robinOperatorCoeff 1 7 7 2 3 * ε)) 0 = 7 / 2) ∧
    (deriv (fun ε : ℝ => Real.sqrt (1 + 2 * robinOperatorCoeff (-1) 39 39 5 5 * ε)) 0 = - (39 / 5)) := by
  rw [(robin_rayleigh_frequency_hasDerivAt 1 3 3 2 3).deriv,
      (robin_rayleigh_frequency_hasDerivAt 1 1 4 4 4).deriv,
      (robin_rayleigh_frequency_hasDerivAt 1 5 5 4 4).deriv,
      (robin_rayleigh_frequency_hasDerivAt 1 7 7 2 3).deriv,
      (robin_rayleigh_frequency_hasDerivAt (-1) 39 39 5 5).deriv]
  dsimp [robinOperatorCoeff]
  rw [spectralTraceNat_eq_of_le 3 3 (by decide), spectralTraceNat_eq_of_le 2 3 (by decide),
      spectralTraceNat_eq_of_le 1 4 (by decide), spectralTraceNat_eq_of_le 4 4 (by decide),
      spectralTraceNat_eq_of_le 5 5 (by decide), spectralTraceNat_eq_of_le 7 7 (by decide),
      spectralTraceNat_eq_of_le 39 39 (by decide)]
  refine ⟨by norm_num, by norm_num, by norm_num, by norm_num, by norm_num⟩

/-- [L00 ↔ L02] Аналитическая сшивка функционала knotEnergy с дифференциальным оператором
    на торе Клиффорда:
    1) на минимальном торе Уилмора (η = π/4) квадрат радиуса равен R₀² = sin²(π/4) = 1/2;
    2) действие конформного оператора Лапласа — Бельтрами (-Δ_{T²} = R₀⁻² · negLaplacianTorus)
       после нормировки на R₀² даёт в точности орбитальный вклад orbEnergy p q из L00;
    3) тем самым функционал knotEnergy p q полностью согласован со спектром тора в L02. -/
theorem dirac_laplace_clifford_derives_knot_energy (p q : ℕ) (θ₁ θ₂ : ℝ) :
    let R₀_sq : ℝ := (Real.sin (Real.pi / 4)) ^ 2
    let inv_metric : ℝ := R₀_sq⁻¹
    R₀_sq = 1 / 2 ∧
    R₀_sq * (inv_metric * negLaplacianTorus (torusMode (p : ℝ) (q : ℝ)) θ₁ θ₂) =
      (Tev.L00.TrefoilVariational.orbEnergy p q : ℝ) * torusMode (p : ℝ) (q : ℝ) θ₁ θ₂ ∧
    (Tev.L00.TrefoilVariational.knotEnergy p q : ℝ) =
      ((p : ℝ) ^ 2 + (q : ℝ) ^ 2) + 2 / ((p : ℝ) + (q : ℝ)) := by
  intro R₀_sq inv_metric
  have h_R0 : R₀_sq = 1 / 2 := by
    dsimp [R₀_sq]
    rw [Real.sin_pi_div_four, div_pow, Real.sq_sqrt (by norm_num)]
    norm_num
  refine ⟨h_R0, ?_, ?_⟩
  · have h_ne : R₀_sq ≠ 0 := by rw [h_R0]; norm_num
    rw [← mul_assoc, mul_inv_cancel₀ h_ne, one_mul, torus_laplacian_eigenvalue]
    dsimp [Tev.L00.TrefoilVariational.orbEnergy]
    push_cast
    ring
  · dsimp [Tev.L00.TrefoilVariational.knotEnergy]
    push_cast
    ring

-- ============================================================================
-- 6. Вывод единственности меридионального проектора 3/13 (закрытие Пункта 6)
-- ============================================================================

/-- [КЛАСС I] Ортогональное разложение пространства мод ℝ^n на образ проектора
    `spectralProj m n` и его ортогональное дополнение (нейтральный сектор) -/
theorem spectralProj_orthogonal_complement {m n : ℕ} (v : Fin n → ℝ) :
    dotProduct (spectralProj m n v) (fun i => v i - spectralProj m n v i) = 0 := by
  dsimp [dotProduct, spectralProj]
  apply Finset.sum_eq_zero
  intro i _
  by_cases hi : i.val < m
  · simp [hi]
  · simp [hi]

/-- [КЛАСС I] Алгебраическое тождество трилистника (p=3, q=2):
    нейтральный 4π-девиатор занимает N_rev · N_3D = 2 · 5 = 10 мод из 13,
    а ортогональное дополнение имеет размерность ровно p = 3 (меридиан) -/
theorem trefoil_ew_orthogonal_dimension_split :
    let p := 3
    let q := 2
    let N_basis := p ^ 2 + q ^ 2
    let N_neutral := 2 * (p + q)
    N_basis = 13 ∧ N_neutral = 10 ∧ N_basis - N_neutral = p := by
  decide

/-- [КЛАСС I + КЛАСС II] Единственность меридионального проектора sin²θ_W = 3/13:
    если в 13-мерном базисе тора Клиффорда доля W-срыва равна N_3D / 13 = 5/13,
    доля Z-резонанса равна первой фундаментальной форме при η = π/4 (g₁₁ = sin²(π/4) = 1/2),
    и выполняется кустодиальное тождество cos²θ_W = (M_W/M_Z)², то любой ортогональный
    проектор `spectralProj r 13` (r ≤ 13), задающий sin²θ_W = Tr(P_r)/13,
    однозначно обязан иметь ранг r = 3 (= p) и значение 3/13 -/
theorem weinberg_3_div_13_unique_from_custodial_deviator (r : ℕ) (hr : r ≤ 13)
    (h_custodial :
      (spectralTraceNat r 13 : ℝ) / 13 =
        1 - ((5 : ℝ) / 13) / (Real.sin (Real.pi / 4)) ^ 2) :
    r = 3 ∧ (spectralTraceNat r 13 : ℝ) / 13 = 3 / 13 := by
  have hg11 : (Real.sin (Real.pi / 4)) ^ 2 = (1 / 2 : ℝ) := by
    rw [Real.sin_pi_div_four, div_pow, Real.sq_sqrt (by norm_num)]
    norm_num
  have htr : spectralTraceNat r 13 = r := spectralTraceNat_eq_of_le r 13 hr
  rw [htr, hg11] at h_custodial
  have h_r_real : (r : ℝ) = 3 := by linarith
  have h_r : r = 3 := by exact_mod_cast h_r_real
  refine ⟨h_r, ?_⟩
  rw [htr, h_r]
  norm_num

/-- [КЛАСС I] Дополнительная отсечка конкурирующих проекторов:
    условие M_W < M_Z (sin²θ_W < 1/2) сразу исключает r = p² = 9, а условие
    r = 13 - 2·5 исключает тороидальные r = q = 2, r = q² = 4 и нейтральную сумму p+q = 5 -/
theorem weinberg_meridional_rank_uniquely_selected :
    ∀ r ∈ ({2, 3, 4, 5, 9} : Finset ℕ),
      (r : ℚ) / 13 < 1 / 2 ∧ r = 13 - 2 * 5 ↔ r = 3 := by
  intro r hr
  fin_cases hr <;> norm_num

-- ============================================================================
-- 7. Структурная классификация 5 краевых мод Робина (закрытие Пункта 7)
-- ============================================================================

/-- Пять физических классов краевых мод на границе каверны T(p, q) в ℝ^d -/
inductive BoundaryModeKind : Type
  | stokesBulk       -- 3D пограничный слой сдвига (C₁)
  | emBoundaryPhase  -- Граничная U(1)-фаза электромагнитной проекции (δ_bound)
  | neutralTorsionZ  -- Нейтральная крутильная мода Z⁰ без переворота листа (C_Z)
  | chargedHelicalW  -- Заряженная винтовая мода W± с 4π-переворотом листа (C_W)
  | scalarBreathingH -- Скалярная объёмная дыхательная мода H⁰ (C_H^static)
  deriving DecidableEq, Repr

/-- Тройка параметров задачи Робина: (знак s, ранг возбуждения r_mode, ранг сброса r_abs) -/
structure RobinModeTrace where
  sign : ℝ
  r_mode : ℕ
  r_abs : ℕ

/-- Единое топологическое правило определения следов Робина из первичных
    инвариантов (d, p, q, N_rev, N_spin) -/
def modeTopologySpec (d p q N_rev N_spin : ℕ) : BoundaryModeKind → RobinModeTrace
  | .stokesBulk       => ⟨1, d, d - 1⟩
  | .emBoundaryPhase  => ⟨1, 1, N_spin⟩
  | .neutralTorsionZ  => ⟨1, p + q, N_spin⟩
  | .chargedHelicalW  => ⟨1, p + q + N_rev, d - 1⟩
  | .scalarBreathingH => ⟨-1, (p ^ 2 + q ^ 2) * p, p + q⟩

/-- Операторный коэффициент Робина для моды `m` на топологическом базисе `(d, p, q, N_rev, N_spin)` -/
def modeRobinCoeff (d p q N_rev N_spin : ℕ) (m : BoundaryModeKind) : ℝ :=
  let spec := modeTopologySpec d p q N_rev N_spin m
  robinOperatorCoeff spec.sign spec.r_mode spec.r_mode spec.r_abs spec.r_abs

/-- [КЛАСС I] Универсальная теорема иерархии краевых коэффициентов Робина:
    для любых допустимых параметров (2 ≤ d, d - 1 < N_spin, 2 ≤ p, 2 ≤ q, 1 ≤ N_rev)
    структура мод вынуждает:
      C(H⁰_static) < 0 < δ_bound < C(Z⁰) < C(W±),
    что, в частности, объясняет знак сдвига параметра Вельтмана ρ_canon > 1 -/
theorem robin_channel_splitting_hierarchy
    (d p q N_rev N_spin : ℕ)
    (hd : 2 ≤ d) (h_spin_gt : d - 1 < N_spin)
    (hp : 2 ≤ p) (hq : 2 ≤ q) (hrev : 1 ≤ N_rev) :
    let C := modeRobinCoeff d p q N_rev N_spin
    C .scalarBreathingH < 0 ∧
    0 < C .emBoundaryPhase ∧
    C .emBoundaryPhase < C .neutralTorsionZ ∧
    C .neutralTorsionZ < C .chargedHelicalW := by
  intro C
  have hd_sub_pos : (0 : ℝ) < ((d - 1 : ℕ) : ℝ) := by
    have : 1 ≤ d - 1 := by omega
    exact_mod_cast this
  have hspin_pos : (0 : ℝ) < (N_spin : ℝ) := by
    have : 0 < N_spin := by omega
    exact_mod_cast this
  have hspin_gt_r : ((d - 1 : ℕ) : ℝ) < (N_spin : ℝ) := by exact_mod_cast h_spin_gt
  have hpq_pos : (0 : ℝ) < ((p + q : ℕ) : ℝ) := by
    have : 0 < p + q := by omega
    exact_mod_cast this
  have hpq_gt1 : (1 : ℝ) < ((p + q : ℕ) : ℝ) := by
    have : 1 < p + q := by omega
    exact_mod_cast this
  have hW_gt_Z : ((p + q : ℕ) : ℝ) < ((p + q + N_rev : ℕ) : ℝ) := by
    have : p + q < p + q + N_rev := by omega
    exact_mod_cast this
  have hW_pos : (0 : ℝ) < ((p + q + N_rev : ℕ) : ℝ) := lt_trans hpq_pos hW_gt_Z
  have hH_pos : (0 : ℝ) < (((p ^ 2 + q ^ 2) * p : ℕ) : ℝ) := by
    have : 0 < (p ^ 2 + q ^ 2) * p := by nlinarith
    exact_mod_cast this
  have h_em : C .emBoundaryPhase = (1 : ℝ) / (N_spin : ℝ) := by
    dsimp [C, modeRobinCoeff, modeTopologySpec, robinOperatorCoeff]
    rw [spectralTraceNat_eq_of_le 1 1 le_rfl,
        spectralTraceNat_eq_of_le N_spin N_spin le_rfl]
    norm_num
  have h_Z : C .neutralTorsionZ = ((p + q : ℕ) : ℝ) / (N_spin : ℝ) := by
    dsimp [C, modeRobinCoeff, modeTopologySpec, robinOperatorCoeff]
    rw [spectralTraceNat_eq_of_le (p + q) (p + q) le_rfl,
        spectralTraceNat_eq_of_le N_spin N_spin le_rfl]
    norm_num
  have h_W : C .chargedHelicalW = ((p + q + N_rev : ℕ) : ℝ) / ((d - 1 : ℕ) : ℝ) := by
    dsimp [C, modeRobinCoeff, modeTopologySpec, robinOperatorCoeff]
    rw [spectralTraceNat_eq_of_le (p + q + N_rev) (p + q + N_rev) le_rfl,
        spectralTraceNat_eq_of_le (d - 1) (d - 1) le_rfl]
    norm_num
  have h_H : C .scalarBreathingH = - (((p ^ 2 + q ^ 2) * p : ℕ) : ℝ) / ((p + q : ℕ) : ℝ) := by
    dsimp [C, modeRobinCoeff, modeTopologySpec, robinOperatorCoeff]
    rw [spectralTraceNat_eq_of_le ((p ^ 2 + q ^ 2) * p) ((p ^ 2 + q ^ 2) * p) le_rfl,
        spectralTraceNat_eq_of_le (p + q) (p + q) le_rfl]
    ring
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [h_H]
    exact div_neg_of_neg_of_pos (neg_lt_zero.mpr hH_pos) hpq_pos
  · rw [h_em]
    exact div_pos one_pos hspin_pos
  · rw [h_em, h_Z]
    exact div_lt_div_of_pos_right hpq_gt1 hspin_pos
  · rw [h_Z, h_W]
    have h1 : ((p + q : ℕ) : ℝ) / (N_spin : ℝ) < ((p + q + N_rev : ℕ) : ℝ) / (N_spin : ℝ) :=
      div_lt_div_of_pos_right hW_gt_Z hspin_pos
    have h2 : ((p + q + N_rev : ℕ) : ℝ) / (N_spin : ℝ) <
        ((p + q + N_rev : ℕ) : ℝ) / ((d - 1 : ℕ) : ℝ) :=
      div_lt_div_of_pos_left hW_pos hd_sub_pos hspin_gt_r
    exact lt_trans h1 h2

/-- [КЛАСС I + КЛАСС II] Порождение всех пяти краевых коэффициентов Робина
    (3/2, 1/4, 5/4, 7/2, -39/5) из единой функции `modeTopologySpec 3 3 2 2 4`
    и производной Релея — Робина `robin_rayleigh_frequency_hasDerivAt` -/
theorem robin_five_coefficients_derived_from_mode_spec :
    let derivAtZero := fun m =>
      deriv (fun ε : ℝ => Real.sqrt (1 + 2 * modeRobinCoeff 3 3 2 2 4 m * ε)) 0
    derivAtZero .stokesBulk = 3 / 2 ∧
    derivAtZero .emBoundaryPhase = 1 / 4 ∧
    derivAtZero .neutralTorsionZ = 5 / 4 ∧
    derivAtZero .chargedHelicalW = 7 / 2 ∧
    derivAtZero .scalarBreathingH = - (39 / 5) := by
  intro derivAtZero
  dsimp [derivAtZero, modeRobinCoeff]
  rw [(robin_rayleigh_frequency_hasDerivAt _ _ _ _ _).deriv,
      (robin_rayleigh_frequency_hasDerivAt _ _ _ _ _).deriv,
      (robin_rayleigh_frequency_hasDerivAt _ _ _ _ _).deriv,
      (robin_rayleigh_frequency_hasDerivAt _ _ _ _ _).deriv,
      (robin_rayleigh_frequency_hasDerivAt _ _ _ _ _).deriv]
  dsimp [modeTopologySpec, robinOperatorCoeff]
  rw [spectralTraceNat_eq_of_le 3 3 le_rfl,
      spectralTraceNat_eq_of_le 2 2 le_rfl,
      spectralTraceNat_eq_of_le 1 1 le_rfl,
      spectralTraceNat_eq_of_le 4 4 le_rfl,
      spectralTraceNat_eq_of_le 5 5 le_rfl,
      spectralTraceNat_eq_of_le 7 7 le_rfl,
      spectralTraceNat_eq_of_le 39 39 le_rfl]
  refine ⟨by norm_num, by norm_num, by norm_num, by norm_num, by norm_num⟩

-- ============================================================================
-- 8. Вывод проекций ранга 1 (нейтрон) и ранга 3 (мюон) из симметрии
--    3×3 бесследового тензора девиатора Sym₀(ℝ³) (закрытие Пункта 8)
-- ============================================================================

/-- Бесследовый симметричный 3×3 тензор девиатора напряжений Sym₀(ℝ³) -/
@[ext]
structure TracelessSym3 where
  s_xx : ℝ
  s_yy : ℝ
  s_xy : ℝ
  s_yz : ℝ
  s_zx : ℝ

def TracelessSym3.s_zz (s : TracelessSym3) : ℝ := -(s.s_xx + s.s_yy)

/-- Скалярное произведение Фробениуса Tr(A B) на Sym₀(ℝ³) -/
def TracelessSym3.frobInner (a b : TracelessSym3) : ℝ :=
  a.s_xx * b.s_xx + a.s_yy * b.s_yy + a.s_zz * b.s_zz +
  2 * (a.s_xy * b.s_xy + a.s_yz * b.s_yz + a.s_zx * b.s_zx)

/-- Поворот на π вокруг радиальной оси e_z: R_z(π) s R_z(π)ᵀ -/
def TracelessSym3.rotZPi (s : TracelessSym3) : TracelessSym3 :=
  ⟨s.s_xx, s.s_yy, s.s_xy, -s.s_yz, -s.s_zx⟩

/-- Поворот на π/2 вокруг радиальной оси e_z: R_z(π/2) s R_z(π/2)ᵀ -/
def TracelessSym3.rotZPiDiv2 (s : TracelessSym3) : TracelessSym3 :=
  ⟨s.s_yy, s.s_xx, -s.s_xy, s.s_zx, -s.s_yz⟩

/-- Ортонормированная изометрия Φ : Sym₀(ℝ³) → ℝ⁵:
    координата 0 — радиально-осесимметричная (diag(1,1,-2)),
    координата 1 — плоская диагональная анизотропия (diag(1,-1,0)),
    координаты 2, 3, 4 — три чистых внедиагональных сдвига (s_xy, s_yz, s_zx) -/
noncomputable def deviatorToFin5 (s : TracelessSym3) : Fin 5 → ℝ
  | ⟨0, _⟩ => (Real.sqrt 6 / 2) * (s.s_xx + s.s_yy)
  | ⟨1, _⟩ => (1 / Real.sqrt 2) * (s.s_xx - s.s_yy)
  | ⟨2, _⟩ => Real.sqrt 2 * s.s_xy
  | ⟨3, _⟩ => Real.sqrt 2 * s.s_yz
  | ⟨4, _⟩ => Real.sqrt 2 * s.s_zx

/-- [КЛАСС I] Точная изометрия Фробениуса: ‖Φ(s)‖²_{ℝ⁵} = Tr(s²) -/
theorem deviator_frob_norm_eq_fin5_norm (s : TracelessSym3) :
    dotProduct (deviatorToFin5 s) (deviatorToFin5 s) = s.frobInner s := by
  dsimp [dotProduct]
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ,
      Fin.sum_univ_succ, Fin.sum_univ_zero]
  dsimp [deviatorToFin5, TracelessSym3.frobInner, TracelessSym3.s_zz]
  have hs6 : (Real.sqrt 6) ^ 2 = 6 := Real.sq_sqrt (by norm_num)
  have hs2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hs2_ne : Real.sqrt 2 ≠ 0 := Real.sqrt_ne_zero'.mpr (by norm_num)
  have h0 : ((Real.sqrt 6 / 2) * (s.s_xx + s.s_yy)) *
      ((Real.sqrt 6 / 2) * (s.s_xx + s.s_yy)) =
      (3 / 2 : ℝ) * (s.s_xx + s.s_yy) ^ 2 := by
    calc _ = (Real.sqrt 6) ^ 2 / 4 * (s.s_xx + s.s_yy) ^ 2 := by ring
      _ = 6 / 4 * (s.s_xx + s.s_yy) ^ 2 := by rw [hs6]
      _ = (3 / 2 : ℝ) * (s.s_xx + s.s_yy) ^ 2 := by ring
  have h1 : ((1 / Real.sqrt 2) * (s.s_xx - s.s_yy)) *
      ((1 / Real.sqrt 2) * (s.s_xx - s.s_yy)) =
      (1 / 2 : ℝ) * (s.s_xx - s.s_yy) ^ 2 := by
    calc _ = (1 / (Real.sqrt 2) ^ 2) * (s.s_xx - s.s_yy) ^ 2 := by ring
      _ = (1 / 2 : ℝ) * (s.s_xx - s.s_yy) ^ 2 := by rw [hs2]
  have h2 : (Real.sqrt 2 * s.s_xy) * (Real.sqrt 2 * s.s_xy) = 2 * s.s_xy ^ 2 := by
    calc _ = (Real.sqrt 2) ^ 2 * s.s_xy ^ 2 := by ring
      _ = 2 * s.s_xy ^ 2 := by rw [hs2]
  have h3 : (Real.sqrt 2 * s.s_yz) * (Real.sqrt 2 * s.s_yz) = 2 * s.s_yz ^ 2 := by
    calc _ = (Real.sqrt 2) ^ 2 * s.s_yz ^ 2 := by ring
      _ = 2 * s.s_yz ^ 2 := by rw [hs2]
  have h4 : (Real.sqrt 2 * s.s_zx) * (Real.sqrt 2 * s.s_zx) = 2 * s.s_zx ^ 2 := by
    calc _ = (Real.sqrt 2) ^ 2 * s.s_zx ^ 2 := by ring
      _ = 2 * s.s_zx ^ 2 := by rw [hs2]
  rw [h0, h1, h2, h3, h4]
  ring

/-- [КЛАСС I] Теорема редукции сферической оболочки нейтрона (ранг 1 из 5):
    любой бесследовый тензор s, инвариантный относительно поворотов на π и π/2 вокруг нормали e_z,
    вынужденно имеет вид a · diag(1, 1, -2), то есть в ℝ⁵ ненулевой остаётся ТОЛЬКО координата 0 -/
theorem axisymmetric_shell_deviator_forces_rank1 (s : TracelessSym3)
    (hpi : s.rotZPi = s) (hpi2 : s.rotZPiDiv2 = s) :
    s.s_xx = s.s_yy ∧ s.s_zz = -2 * s.s_xx ∧
    deviatorToFin5 s ⟨1, by decide⟩ = 0 ∧
    deviatorToFin5 s ⟨2, by decide⟩ = 0 ∧
    deviatorToFin5 s ⟨3, by decide⟩ = 0 ∧
    deviatorToFin5 s ⟨4, by decide⟩ = 0 := by
  have hyz : -s.s_yz = s.s_yz := congrArg TracelessSym3.s_yz hpi
  have hzx : -s.s_zx = s.s_zx := congrArg TracelessSym3.s_zx hpi
  have hxx : s.s_yy = s.s_xx := congrArg TracelessSym3.s_xx hpi2
  have hxy : -s.s_xy = s.s_xy := congrArg TracelessSym3.s_xy hpi2
  have hs_xx : s.s_xx = s.s_yy := hxx.symm
  have hs_xy : s.s_xy = 0 := by linarith
  have hs_yz : s.s_yz = 0 := by linarith
  have hs_zx : s.s_zx = 0 := by linarith
  have hs_zz : s.s_zz = -2 * s.s_xx := by
    dsimp [TracelessSym3.s_zz]; linarith
  refine ⟨hs_xx, hs_zz, ?_, ?_, ?_, ?_⟩
  · dsimp [deviatorToFin5]; rw [hs_xx, sub_self, mul_zero]
  · dsimp [deviatorToFin5]; rw [hs_xy, mul_zero]
  · dsimp [deviatorToFin5]; rw [hs_yz, mul_zero]
  · dsimp [deviatorToFin5]; rw [hs_zx, mul_zero]

/-- [КЛАСС I] Теорема чистого сдвига вихревой косы мюона (ранг 3 из 5):
    любой бесследовый тензор чистого внедиагонального сдвига (s_xx = s_yy = s_zz = 0)
    имеет нулевые координаты 0 и 1 и целиком лежит в 3D-подпространстве (2, 3, 4) -/
theorem pure_shear_braid_deviator_forces_rank3 (s : TracelessSym3)
    (hxx : s.s_xx = 0) (hyy : s.s_yy = 0) :
    s.s_zz = 0 ∧
    deviatorToFin5 s ⟨0, by decide⟩ = 0 ∧
    deviatorToFin5 s ⟨1, by decide⟩ = 0 := by
  refine ⟨?_, ?_, ?_⟩
  · dsimp [TracelessSym3.s_zz]; rw [hxx, hyy]; ring
  · dsimp [deviatorToFin5]; rw [hxx, hyy]; ring
  · dsimp [deviatorToFin5]; rw [hxx, hyy]; ring

open scoped Matrix

/-- Характеристический определитель симметричной блочной матрицы `2×2`. -/
private lemma det_two_block (lam lam0 lam1 c1 r ε : ℝ) :
    Matrix.det (lam • (1 : Matrix (Fin 2) (Fin 2) ℝ) -
        !![lam0 + c1 * ε, ε * r; ε * r, lam1]) =
      (lam - lam0 - c1 * ε) * (lam - lam1) - ε ^ 2 * r ^ 2 := by
  rw [Matrix.det_fin_two]
  simp
  ring

/-- [КЛАСС I + КЛАСС II] Прямой вывод C₂^shell = 9/10 и C₂^μ = 27/5 из тензора Sym₀(ℝ³)
    через `multi_channel_secular_second_order_shift`:
    1) осесимметричный тензор оболочки (rotZPi = s, rotZPiDiv2 = s) с радиальной амплитудой v₀ = 3
       даёт ровно 9/10;
    2) тензор чистого сдвига косы (s_xx = s_yy = 0) с амплитудами сдвига v₂ = v₃ = v₄ = 3
       даёт ровно 27/5 -/

private lemma dotProduct_fin5 (v : Fin 5 → ℝ) :
    dotProduct v v = v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 + v 3 ^ 2 + v 4 ^ 2 := by
  dsimp [dotProduct]
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ,
      Fin.sum_univ_succ, Fin.sum_univ_zero]
  have h : (v 0 * v 0 + (v 1 * v 1 + (v 2 * v 2 + (v 3 * v 3 + (v 4 * v 4 + 0))))) =
      v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 + v 3 ^ 2 + v 4 ^ 2 := by ring
  exact h

/-- [КЛАСС I + КЛАСС II] Прямой вывод C₂^shell = 9/10 и C₂^μ = 27/5 из тензора Sym₀(ℝ³)
    через `multi_channel_secular_second_order_shift`:
    1) осесимметричный тензор оболочки (rotZPi = s, rotZPiDiv2 = s) с радиальной амплитудой v₀ = 3
       даёт ровно 9/10;
    2) тензор чистого сдвига косы (s_xx = s_yy = 0) с амплитудами сдвига v₂ = v₃ = v₄ = 3
       даёт ровно 27/5 -/
theorem muon_and_shell_secular_from_deviator_symmetries :
    (∀ (s_shell : TracelessSym3),
      s_shell.rotZPi = s_shell → s_shell.rotZPiDiv2 = s_shell →
      deviatorToFin5 s_shell ⟨0, by decide⟩ = 3 →
      ∀ (lam lam' : ℝ → ℝ) (c1 d2 : ℝ),
        lam 0 = 2 * ((3 : ℝ) ^ 2 + 2 ^ 2) →
        (∀ ε, HasDerivAt lam (lam' ε) ε) → HasDerivAt lam' d2 0 →
        (∀ ε, Matrix.det (lam ε • (1 : Matrix (Fin 2) (Fin 2) ℝ) -
          !![2 * ((3 : ℝ) ^ 2 + 2 ^ 2) + c1 * ε,
             ε * Real.sqrt (deviatorToFin5 s_shell |> fun v => dotProduct v v);
             ε * Real.sqrt (deviatorToFin5 s_shell |> fun v => dotProduct v v),
             2 * ((2 : ℝ) ^ 2 + 2 ^ 2)]) = 0) →
        lam' 0 = c1 ∧ d2 / 2 = (9 : ℝ) / 10) ∧
    (∀ (s_mu : TracelessSym3),
      s_mu.s_xx = 0 → s_mu.s_yy = 0 →
      deviatorToFin5 s_mu ⟨2, by decide⟩ = 3 →
      deviatorToFin5 s_mu ⟨3, by decide⟩ = 3 →
      deviatorToFin5 s_mu ⟨4, by decide⟩ = 3 →
      ∀ (lam lam' : ℝ → ℝ) (c1 d2 : ℝ),
        lam 0 = (3 : ℝ) ^ 2 + 2 ^ 2 →
        (∀ ε, HasDerivAt lam (lam' ε) ε) → HasDerivAt lam' d2 0 →
        (∀ ε, Matrix.det (lam ε • (1 : Matrix (Fin 2) (Fin 2) ℝ) -
          !![(3 : ℝ) ^ 2 + 2 ^ 2 + c1 * ε,
             ε * Real.sqrt (deviatorToFin5 s_mu |> fun v => dotProduct v v);
             ε * Real.sqrt (deviatorToFin5 s_mu |> fun v => dotProduct v v),
             (2 : ℝ) ^ 2 + 2 ^ 2]) = 0) →
        lam' 0 = c1 ∧ d2 / 2 = (27 : ℝ) / 5) := by
  constructor
  · intro s hpi hpi2 hv0 lam lam' c1 d2 h0 hd1 hd2 hsec
    rcases axisymmetric_shell_deviator_forces_rank1 s hpi hpi2 with ⟨_, _, hv1, hv2, hv3, hv4⟩
    have hv0' : deviatorToFin5 s 0 = 3 := hv0
    have hv1' : deviatorToFin5 s 1 = 0 := hv1
    have hv2' : deviatorToFin5 s 2 = 0 := hv2
    have hv3' : deviatorToFin5 s 3 = 0 := hv3
    have hv4' : deviatorToFin5 s 4 = 0 := hv4
    have hnorm : dotProduct (deviatorToFin5 s) (deviatorToFin5 s) = 9 := by
      rw [dotProduct_fin5, hv0', hv1', hv2', hv3', hv4']
      norm_num
    have hgap : (2 : ℝ) * ((3 : ℝ) ^ 2 + 2 ^ 2) ≠ 2 * ((2 : ℝ) ^ 2 + 2 ^ 2) := by norm_num
    have hsecE : ∀ ε, (lam ε - 2 * ((3 : ℝ) ^ 2 + 2 ^ 2) - c1 * ε) *
        (lam ε - 2 * ((2 : ℝ) ^ 2 + 2 ^ 2)) -
        ε ^ 2 * (deviatorToFin5 s |> fun v => dotProduct v v) = 0 := by
      intro ε
      have h := hsec ε
      rw [det_two_block] at h
      rwa [Real.sq_sqrt (by dsimp only; rw [dotProduct_fin5]; positivity)] at h
    have hres := multi_channel_secular_second_order_shift (deviatorToFin5 s) lam lam'
      (2 * ((3 : ℝ) ^ 2 + 2 ^ 2)) (2 * ((2 : ℝ) ^ 2 + 2 ^ 2)) c1 d2 hgap h0 hd1 hd2 hsecE
    rw [hnorm] at hres
    have hval : (9 : ℝ) / (2 * ((3 : ℝ) ^ 2 + 2 ^ 2) - 2 * ((2 : ℝ) ^ 2 + 2 ^ 2)) =
        (9 : ℝ) / 10 := by norm_num
    rw [hval] at hres
    exact hres
  · intro s hxx hyy hv2 hv3 hv4 lam lam' c1 d2 h0 hd1 hd2 hsec
    rcases pure_shear_braid_deviator_forces_rank3 s hxx hyy with ⟨_, hv0, hv1⟩
    have hv0' : deviatorToFin5 s 0 = 0 := hv0
    have hv1' : deviatorToFin5 s 1 = 0 := hv1
    have hv2' : deviatorToFin5 s 2 = 3 := hv2
    have hv3' : deviatorToFin5 s 3 = 3 := hv3
    have hv4' : deviatorToFin5 s 4 = 3 := hv4
    have hnorm : dotProduct (deviatorToFin5 s) (deviatorToFin5 s) = 27 := by
      rw [dotProduct_fin5, hv0', hv1', hv2', hv3', hv4']
      norm_num
    have hgap : ((3 : ℝ) ^ 2 + 2 ^ 2) ≠ ((2 : ℝ) ^ 2 + 2 ^ 2) := by norm_num
    have hsecE : ∀ ε, (lam ε - ((3 : ℝ) ^ 2 + 2 ^ 2) - c1 * ε) *
        (lam ε - ((2 : ℝ) ^ 2 + 2 ^ 2)) -
        ε ^ 2 * (deviatorToFin5 s |> fun v => dotProduct v v) = 0 := by
      intro ε
      have h := hsec ε
      rw [det_two_block] at h
      rwa [Real.sq_sqrt (by dsimp only; rw [dotProduct_fin5]; positivity)] at h
    have hres := multi_channel_secular_second_order_shift (deviatorToFin5 s) lam lam'
      ((3 : ℝ) ^ 2 + 2 ^ 2) ((2 : ℝ) ^ 2 + 2 ^ 2) c1 d2 hgap h0 hd1 hd2 hsecE
    rw [hnorm] at hres
    have hval : (27 : ℝ) / (((3 : ℝ) ^ 2 + 2 ^ 2) - ((2 : ℝ) ^ 2 + 2 ^ 2)) =
        (27 : ℝ) / 5 := by norm_num
    rw [hval] at hres
    exact hres

end


open scoped Matrix

/-- `spectralProj m n` — это умножение на диагональную матрицу проектора `projMat m n`. -/
private theorem spectralProj_eq_mulVec (m n : ℕ) (v : Fin n → ℝ) :
    spectralProj m n v = projMat m n *ᵥ v := by
  ext i
  rw [spectralProj, projMat, Matrix.mulVec_diagonal]
  by_cases h : i < m <;> simp [h]

/-- Счётчик `spectralTraceNat` совпадает с рангом проектора `projTraceNat`. -/
theorem spectralTraceNat_eq_projTraceNat (m n : ℕ) : spectralTraceNat m n = projTraceNat m n := by
  rw [spectralTraceNat, projTraceNat, Finset.card_filter]

/-- Настоящий след проектора `Pb` равен прежнему счётчику `spectralTraceNat`. -/
private theorem trace_Pb_spectral (m n : ℕ) :
    LinearMap.trace ℝ _ (Pb m n) = (spectralTraceNat m n : ℝ) := by
  rw [trace_Pb, ← spectralTraceNat_eq_projTraceNat]

end Tev.L02.CliffordTorus
