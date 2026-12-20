import Mathlib
import tev.L00_Basis.RealAnalysisBounds
import tev.L03_Leptons_Neutrinos.KoideUniversal
import tev.L03_Leptons_Neutrinos.NeutrinoSector
import tev.L04_Hadrons_Nuclear.MesonNambuStrongCKM
import tev.L04_Hadrons_Nuclear.NuclearDroplet
import tev.L05_Electroweak.ElectroweakCanonical
import tev.L06_Gravity_Cosmology.GravityCascade
import tev.L06_Gravity_Cosmology.CosmologyMOND

/-!
# СЛОЙ L07: БЕЗРАЗМЕРНОЕ ЯДРО (M_p = 1, ЕДИНСТВЕННЫЙ НЕПРЕРЫВНЫЙ ВХОД α)
Сборка всех безразмерных предсказаний поверх слоёв L03–L06 без дублирования доказательств.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.unusedVariables false

namespace Tev.L07.DimensionlessCore

noncomputable section

open scoped BigOperators
open Tev.L00.RealAnalysisBounds
open Tev.L03 KoideUniversal NeutrinoSector
open Tev.L04 MesonNambuStrongCKM NuclearDroplet
open Tev.L05 ElectroweakCanonical
open Tev.L06 GravityCascade CosmologyMOND

structure DimensionlessAnchor where
  α : ℝ
  hα_pos : 0 < α
  hα_small : α < 1 / 100

lemma alpha_div_pi_bounds (anc : DimensionlessAnchor) :
    0 < anc.α / Real.pi ∧ anc.α / Real.pi < 1 / 300 := by
  have hpi : (3 : ℝ) < Real.pi := Real.pi_gt_three
  constructor
  · exact div_pos anc.hα_pos Real.pi_pos
  · have h1 : anc.α / Real.pi < anc.α / 3 := div_lt_div_of_pos_left anc.hα_pos (by norm_num) hpi
    linarith [anc.hα_small]

private lemma sqrt2_bounds : (141 / 100 : ℝ) < Real.sqrt 2 ∧ Real.sqrt 2 < (142 / 100 : ℝ) := by
  constructor
  · rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 141 / 100)]; exact Real.sqrt_lt_sqrt (by positivity) (by norm_num)
  · rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 142 / 100)]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)

private lemma sqrt3_bounds : (173 / 100 : ℝ) < Real.sqrt 3 ∧ Real.sqrt 3 < (174 / 100 : ℝ) := by
  constructor
  · rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 173 / 100)]; exact Real.sqrt_lt_sqrt (by positivity) (by norm_num)
  · rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 174 / 100)]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)

-- ============================================================================
-- 1. Единый сектор заряженных лептонов Коидэ (без моста m_e)
-- ============================================================================

def chargedLeptonBareOverMp (k : Fin 3) : ℝ :=
  (1 / 3 : ℝ) * (1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (k.val : ℝ) / 3)) ^ 2

private lemma charged_lepton_brackets :
    let r := fun k : Fin 3 => 1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (k.val : ℝ) / 3)
    ((145 / 10000 : ℝ) < r 1 ∧ r 1 < 1 / 20) ∧
    (1 / 2 < r 2 ∧ r 2 < 6 / 10) ∧
    (2 < r 0) := by
  intro r
  have h_cos_ub : Real.cos (2 / 9 : ℝ) ≤ 1 := Real.cos_le_one _
  have h_cos_lb : (79 / 81 : ℝ) ≤ Real.cos (2 / 9 : ℝ) := by
    have h := one_sub_cos_le_half_sq (2 / 9 : ℝ) (by norm_num); linarith
  have h_sin_ub : Real.sin (2 / 9 : ℝ) ≤ 2 / 9 := Real.sin_le (by norm_num)
  have h_sin_lb : (482 / 2187 : ℝ) ≤ Real.sin (2 / 9 : ℝ) := by
    have h := sin_ge_sub_cube_nonneg (2 / 9 : ℝ) (by norm_num); linarith
  have h_s2 := sqrt2_bounds
  have h_s3 := sqrt3_bounds
  have h_s2_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hc0 : Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (0 : ℝ) / 3) = Real.cos (2 / 9 : ℝ) := by norm_num
  have hc1 : Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (1 : ℝ) / 3) =
      - (1 / 2 : ℝ) * Real.cos (2 / 9 : ℝ) - (Real.sqrt 3 / 2) * Real.sin (2 / 9 : ℝ) := by
    rw [show (2 / 9 : ℝ) + 2 * Real.pi * (1 : ℝ) / 3 = (2 / 9 : ℝ) + 2 * Real.pi / 3 by ring,
        Real.cos_add, cos_two_pi_div_three, sin_two_pi_div_three]; ring
  have hc2 : Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (2 : ℝ) / 3) =
      - (1 / 2 : ℝ) * Real.cos (2 / 9 : ℝ) + (Real.sqrt 3 / 2) * Real.sin (2 / 9 : ℝ) := by
    rw [show (2 / 9 : ℝ) + 2 * Real.pi * (2 : ℝ) / 3 = (2 / 9 : ℝ) + 4 * Real.pi / 3 by ring,
        Real.cos_add, cos_four_pi_div_three, sin_four_pi_div_three]; ring
  have h_prod_hi : (Real.sqrt 3 / 2) * Real.sin (2 / 9 : ℝ) ≤ (174 / 200 : ℝ) * (2 / 9) :=
    mul_le_mul (by linarith) h_sin_ub (by linarith) (by norm_num)
  have h_prod_lo : (173 / 200 : ℝ) * (482 / 2187 : ℝ) ≤ (Real.sqrt 3 / 2) * Real.sin (2 / 9 : ℝ) :=
    mul_le_mul (by linarith) h_sin_lb (by norm_num) (by linarith)
  have hc1_lo : -(694 / 1000 : ℝ) < Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (1 : ℝ) / 3) := by rw [hc1]; linarith
  have hc1_hi : Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (1 : ℝ) / 3) < -(678 / 1000 : ℝ) := by rw [hc1]; linarith
  have hc2_lo : -(31 / 100 : ℝ) < Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (2 : ℝ) / 3) := by rw [hc2]; linarith
  have hc2_hi : Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (2 : ℝ) / 3) < -(29 / 100 : ℝ) := by rw [hc2]; linarith
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_⟩
  · have h_bound : (145 / 10000 : ℝ) < 1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (1 : ℝ) / 3) := by
      have h_step := mul_lt_mul_of_pos_left hc1_lo h_s2_pos
      have h_bd : 1 - (694 / 1000 : ℝ) * (142 / 100 : ℝ) < 1 - (694 / 1000 : ℝ) * Real.sqrt 2 := by linarith [h_s2.2]
      nlinarith
    simpa [r] using h_bound
  · have h_bound : 1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (1 : ℝ) / 3) < 1 / 20 := by
      have h_step := mul_lt_mul_of_pos_left hc1_hi h_s2_pos
      have h_bd : 1 - (678 / 1000 : ℝ) * Real.sqrt 2 < 1 - (678 / 1000 : ℝ) * (141 / 100 : ℝ) := by linarith [h_s2.1]
      nlinarith
    simpa [r] using h_bound
  · have h_bound : (1 / 2 : ℝ) < 1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (2 : ℝ) / 3) := by
      have h_step := mul_lt_mul_of_pos_left hc2_lo h_s2_pos
      have h_bd : 1 - (31 / 100 : ℝ) * (142 / 100 : ℝ) < 1 - (31 / 100 : ℝ) * Real.sqrt 2 := by linarith [h_s2.2]
      nlinarith
    simpa [r] using h_bound
  · have h_bound : 1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (2 : ℝ) / 3) < 6 / 10 := by
      have h_step := mul_lt_mul_of_pos_left hc2_hi h_s2_pos
      have h_bd : 1 - (29 / 100 : ℝ) * Real.sqrt 2 < 1 - (29 / 100 : ℝ) * (141 / 100 : ℝ) := by linarith [h_s2.1]
      nlinarith
    simpa [r] using h_bound
  · have h_bound : 2 < 1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (0 : ℝ) / 3) := by
      rw [hc0]; have h_step := mul_le_mul_of_nonneg_left h_cos_lb (le_of_lt h_s2_pos)
      have h_bd : (79 / 81 : ℝ) * (141 / 100 : ℝ) < (79 / 81 : ℝ) * Real.sqrt 2 := by linarith [h_s2.1]
      nlinarith
    simpa [r] using h_bound

theorem charged_lepton_bare_hierarchy :
    0 < chargedLeptonBareOverMp 1 ∧
    chargedLeptonBareOverMp 1 < chargedLeptonBareOverMp 2 ∧
    chargedLeptonBareOverMp 2 < chargedLeptonBareOverMp 0 := by
  have hb := charged_lepton_brackets; dsimp at hb
  rcases hb with ⟨⟨hr1_lo, hr1_hi⟩, ⟨hr2_lo, hr2_hi⟩, hr0_lo⟩
  dsimp [chargedLeptonBareOverMp]
  let r1 := 1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (1 : ℝ) / 3)
  let r2 := 1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (2 : ℝ) / 3)
  let r0 := 1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (0 : ℝ) / 3)
  have h_pos1 : 0 < r1 := by dsimp [r1]; linarith
  have h_pos2 : 0 < r2 := by dsimp [r2]; linarith
  have h_pos0 : 0 < r0 := by dsimp [r0]; linarith
  refine ⟨?_, ?_, ?_⟩
  · have h_sq : 0 < (1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (((1 : Fin 3).val : ℝ)) / 3)) ^ 2 := by
      simpa [r1] using sq_pos_of_pos h_pos1
    exact mul_pos (by norm_num) h_sq
  · have h_sq12 : r1 ^ 2 < r2 ^ 2 := by nlinarith [hr1_hi, h_pos1, hr2_lo]
    dsimp [r1, r2] at h_sq12; linarith
  · have h_sq20 : r2 ^ 2 < r0 ^ 2 := by nlinarith [hr2_hi, h_pos2, hr0_lo]
    dsimp [r2, r0] at h_sq20; linarith

def chargedLeptonFirstOrderOverMp (α : ℝ) (k : Fin 3) : ℝ :=
  chargedLeptonBareOverMp k * (1 + (3 / 2 : ℝ) * (α / Real.pi))

theorem charged_lepton_first_order_hierarchy (anc : DimensionlessAnchor) :
    0 < chargedLeptonFirstOrderOverMp anc.α 1 ∧
    chargedLeptonFirstOrderOverMp anc.α 1 < chargedLeptonFirstOrderOverMp anc.α 2 ∧
    chargedLeptonFirstOrderOverMp anc.α 2 < chargedLeptonFirstOrderOverMp anc.α 0 := by
  have hx := alpha_div_pi_bounds anc
  have hf_pos : 0 < 1 + (3 / 2 : ℝ) * (anc.α / Real.pi) := by linarith [hx.1]
  have hbare := charged_lepton_bare_hierarchy
  dsimp [chargedLeptonFirstOrderOverMp]
  exact ⟨mul_pos hbare.1 hf_pos,
         mul_lt_mul_of_pos_right hbare.2.1 hf_pos,
         mul_lt_mul_of_pos_right hbare.2.2 hf_pos⟩

theorem charged_lepton_first_order_koide_exact (anc : DimensionlessAnchor) :
    (∑ k : Fin 3, chargedLeptonFirstOrderOverMp anc.α k) /
      (∑ k : Fin 3, Real.sqrt (chargedLeptonFirstOrderOverMp anc.α k)) ^ 2 = 2 / 3 := by
  have hx := alpha_div_pi_bounds anc
  let f : ℝ := 1 + (3 / 2 : ℝ) * (anc.α / Real.pi)
  have hf_pos : 0 < f := by dsimp [f]; linarith [hx.1]
  have hb := charged_lepton_brackets; dsimp at hb
  rcases hb with ⟨⟨hr1_lo, _⟩, ⟨hr2_lo, _⟩, hr0_lo⟩
  have hr_nonneg : ∀ k : Fin 3,
      0 ≤ 1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (k.val : ℝ) / 3) := by
    intro k; fin_cases k <;> linarith
  let μ : ℝ := Real.sqrt (f / 3)
  have hμ_pos : 0 < μ := Real.sqrt_pos.mpr (by linarith)
  have hμ_sq : μ ^ 2 = f / 3 := Real.sq_sqrt (by linarith)
  let c : Fin 3 → ℝ := fun k => Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (k.val : ℝ) / 3)
  let r : Fin 3 → ℝ := fun k => μ * (1 + Real.sqrt 2 * c k)
  have h_eq1 : (∑ k : Fin 3, chargedLeptonFirstOrderOverMp anc.α k) = ∑ k : Fin 3, (r k) ^ 2 := by
    refine Finset.sum_congr rfl (fun k _ => ?_)
    dsimp [chargedLeptonFirstOrderOverMp, chargedLeptonBareOverMp, r, c]
    rw [mul_pow, hμ_sq]; dsimp [f]; ring
  have h_eq2 : (∑ k : Fin 3, Real.sqrt (chargedLeptonFirstOrderOverMp anc.α k)) = ∑ k : Fin 3, r k := by
    refine Finset.sum_congr rfl (fun k _ => ?_)
    dsimp [chargedLeptonFirstOrderOverMp, chargedLeptonBareOverMp, r, c, μ]
    have h_rew :
        (1 / 3 : ℝ) * (1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (k.val : ℝ) / 3)) ^ 2 *
          (1 + (3 / 2 : ℝ) * (anc.α / Real.pi)) =
        (f / 3) * (1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (k.val : ℝ) / 3)) ^ 2 := by
      dsimp [f]; ring
    rw [h_rew, Real.sqrt_mul (by linarith), Real.sqrt_sq (hr_nonneg k)]
  rw [h_eq1, h_eq2]
  exact koide_2_div_3_universal μ (2 / 9) (ne_of_gt hμ_pos)

def electronMassOverMp (α : ℝ) : ℝ := chargedLeptonFirstOrderOverMp α 1
def muonMassOverMp (α : ℝ) : ℝ :=
  chargedLeptonBareOverMp 2 * (1 + (3 / 2 : ℝ) * (α / Real.pi) + (27 / 5 : ℝ) * (α / Real.pi) ^ 2)
def tauMassOverMp (α : ℝ) : ℝ := chargedLeptonFirstOrderOverMp α 0

theorem charged_lepton_dressed_hierarchy (anc : DimensionlessAnchor) :
    0 < electronMassOverMp anc.α ∧
    electronMassOverMp anc.α < muonMassOverMp anc.α ∧
    muonMassOverMp anc.α < tauMassOverMp anc.α := by
  have hx := alpha_div_pi_bounds anc
  have h_ord1 := charged_lepton_first_order_hierarchy anc
  have h_bare2_pos : 0 < chargedLeptonBareOverMp 2 :=
    lt_trans charged_lepton_bare_hierarchy.1 charged_lepton_bare_hierarchy.2.1
  have h_p2_pos : 0 < chargedLeptonBareOverMp 2 * ((27 / 5 : ℝ) * (anc.α / Real.pi) ^ 2) :=
    mul_pos h_bare2_pos (mul_pos (by norm_num) (sq_pos_of_pos hx.1))
  have h_mu_eq : muonMassOverMp anc.α =
      chargedLeptonFirstOrderOverMp anc.α 2 +
        chargedLeptonBareOverMp 2 * ((27 / 5 : ℝ) * (anc.α / Real.pi) ^ 2) := by
    dsimp [muonMassOverMp, chargedLeptonFirstOrderOverMp]; ring
  have h_e_lt_mu : electronMassOverMp anc.α < muonMassOverMp anc.α := by
    dsimp [electronMassOverMp]; linarith [h_ord1.2.1]
  have hb := charged_lepton_brackets; dsimp at hb
  rcases hb with ⟨_, ⟨hr2_lo, hr2_hi⟩, hr0_lo⟩
  have h_mu_bare_hi : chargedLeptonBareOverMp 2 < 3 / 25 := by
    dsimp [chargedLeptonBareOverMp]
    have hr2_hi' : 1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (((2 : Fin 3).val : ℝ)) / 3) < 6 / 10 := by
      simpa using hr2_hi
    have hr2_lo' : (1 / 2 : ℝ) < 1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (((2 : Fin 3).val : ℝ)) / 3) := by
      simpa using hr2_lo
    have h_sq' : (1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (2 : ℝ) / 3)) ^ 2 < (6 / 10 : ℝ) ^ 2 := by
      simpa using (show (1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (((2 : Fin 3).val : ℝ)) / 3)) ^ 2 < (6 / 10 : ℝ) ^ 2 by nlinarith)
    nlinarith [h_sq']
  have h_tau_bare_lo : (4 / 3 : ℝ) < chargedLeptonBareOverMp 0 := by
    dsimp [chargedLeptonBareOverMp]
    have hr0_lo' : (2 : ℝ) < 1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (((0 : Fin 3).val : ℝ)) / 3) := by
      simpa using hr0_lo
    have h_sq' : (2 : ℝ) ^ 2 < (1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (0 : ℝ) / 3)) ^ 2 := by
      simpa using (show (2 : ℝ) ^ 2 < (1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (((0 : Fin 3).val : ℝ)) / 3)) ^ 2 by nlinarith)
    nlinarith [h_sq']
  have h_x_sq : (anc.α / Real.pi) ^ 2 < 1 / 90000 := by nlinarith [hx.1, hx.2]
  have h_rad_mu_hi : 1 + (3 / 2 : ℝ) * (anc.α / Real.pi) + (27 / 5 : ℝ) * (anc.α / Real.pi) ^ 2 < 2 := by linarith
  have h_rad_mu_pos : 0 < 1 + (3 / 2 : ℝ) * (anc.α / Real.pi) + (27 / 5 : ℝ) * (anc.α / Real.pi) ^ 2 := by
    have : 0 ≤ (anc.α / Real.pi) ^ 2 := sq_nonneg _; linarith
  have h_mu_hi : muonMassOverMp anc.α < 6 / 25 := by
    dsimp [muonMassOverMp]
    have hm1 := mul_lt_mul_of_pos_right h_mu_bare_hi h_rad_mu_pos
    have hm2 := mul_lt_mul_of_pos_left h_rad_mu_hi (by norm_num : (0 : ℝ) < 3 / 25)
    linarith
  have h_tau_lo : (4 / 3 : ℝ) < tauMassOverMp anc.α := by
    dsimp [tauMassOverMp, chargedLeptonFirstOrderOverMp]
    have hm := mul_lt_mul_of_pos_left (by linarith [hx.1] : 1 < 1 + (3 / 2 : ℝ) * (anc.α / Real.pi))
      (by linarith : 0 < chargedLeptonBareOverMp 0)
    linarith
  exact ⟨h_ord1.1, h_e_lt_mu, lt_trans h_mu_hi (lt_trans (by norm_num : (6 / 25 : ℝ) < 4 / 3) h_tau_lo)⟩

-- ============================================================================
-- 2. Барионы, ядерный каскад (от M_p), ЭС-ветка 1, гравитация и Look-Elsewhere
-- ============================================================================

def deltaMnpOverMp (α : ℝ) : ℝ := (3 / 16 : ℝ) * α * (1 + α / Real.pi) + (45 / 338 : ℝ) * α ^ 2
def neutronMassOverMp (α : ℝ) : ℝ := 1 + deltaMnpOverMp α
def lambdaHyperonOverMp (α : ℝ) : ℝ := 1 + (5 / 3 : ℝ) * muonMassOverMp α

theorem baryon_mass_hierarchy_dimless (anc : DimensionlessAnchor) :
    1 < neutronMassOverMp anc.α ∧
    neutronMassOverMp anc.α < lambdaHyperonOverMp anc.α ∧
    (V_ud anc.α) ^ 2 + (V_us anc.α) ^ 2 = 1 ∧
    0 < alpha_s_MZ anc.α := by
  have hx := alpha_div_pi_bounds anc
  have h_mu_lo : (1 / 12 : ℝ) < muonMassOverMp anc.α := by
    dsimp [muonMassOverMp, chargedLeptonBareOverMp]
    have hb := charged_lepton_brackets; dsimp at hb
    have hr2_lo' : (1 / 2 : ℝ) < 1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (((2 : Fin 3).val : ℝ)) / 3) := by
      simpa using hb.2.1.1
    have h_sq' : (1 / 2 : ℝ) ^ 2 < (1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (2 : ℝ) / 3)) ^ 2 := by
      simpa using (show (1 / 2 : ℝ) ^ 2 < (1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (((2 : Fin 3).val : ℝ)) / 3)) ^ 2 by nlinarith)
    have h_rad : 1 < 1 + (3 / 2 : ℝ) * (anc.α / Real.pi) + (27 / 5 : ℝ) * (anc.α / Real.pi) ^ 2 := by
      have : 0 ≤ (anc.α / Real.pi) ^ 2 := sq_nonneg _; linarith
    have h_bare_pos : 0 < (1 / 3 : ℝ) * (1 + Real.sqrt 2 * Real.cos ((2 / 9 : ℝ) + 2 * Real.pi * (2 : ℝ) / 3)) ^ 2 := by
      nlinarith [h_sq']
    have hm := mul_lt_mul_of_pos_left h_rad h_bare_pos
    nlinarith [h_sq', hm]
  have h_a_sq : anc.α ^ 2 < 1 / 10000 := by nlinarith [anc.hα_pos, anc.hα_small]
  have h_delta_pos : 0 < deltaMnpOverMp anc.α := by
    dsimp [deltaMnpOverMp]
    exact add_pos (mul_pos (mul_pos (by norm_num) anc.hα_pos) (by linarith [hx.1]))
      (mul_pos (by norm_num) (sq_pos_of_pos anc.hα_pos))
  have h_delta_ub : deltaMnpOverMp anc.α < 1 / 100 := by
    dsimp [deltaMnpOverMp]
    have h1 : (3 / 16 : ℝ) * anc.α * (1 + anc.α / Real.pi) < (3 / 16 : ℝ) * (1 / 100) * 2 := by
      have ha1 := mul_lt_mul_of_pos_left anc.hα_small (by norm_num : (0 : ℝ) < 3 / 16)
      have hb1 : 1 + anc.α / Real.pi < 2 := by linarith [hx.2]
      have hm := mul_lt_mul_of_pos_right ha1 (by linarith [hx.1] : 0 < 1 + anc.α / Real.pi)
      have hm2 := mul_lt_mul_of_pos_left hb1 (by norm_num : (0 : ℝ) < (3 / 16 : ℝ) * (1 / 100))
      linarith
    linarith [anc.hα_small]
  exact ⟨by dsimp [neutronMassOverMp]; linarith,
         by dsimp [neutronMassOverMp, lambdaHyperonOverMp]; linarith,
         ckm_first_row_unitarity anc.α,
         alpha_s_MZ_pos anc.α anc.hα_pos⟩

def nambuQuantumOverMp (α : ℝ) : ℝ := (5 / 67 : ℝ) / (1 - (4 / 3 : ℝ) * α ^ 2)
def pionCoulombFactor (α : ℝ) : ℝ := 1 - (1 / 2 : ℝ) * α * (1 - 2 * α / Real.pi)
def pionMassDressedOverMp (α : ℝ) : ℝ := 2 * nambuQuantumOverMp α * pionCoulombFactor α
def E0PiOverMp (α : ℝ) : ℝ := pionMassDressedOverMp α / 2
def deuteronBindingOverMp (α : ℝ) : ℝ := (3 / 14 : ℝ) * ((pionMassDressedOverMp α) ^ 2 / 2)

theorem nuclear_dimless_cascade_bounds (anc : DimensionlessAnchor) :
    0 < nambuQuantumOverMp anc.α ∧
    0 < E0PiOverMp anc.α ∧
    E0PiOverMp anc.α < nambuQuantumOverMp anc.α ∧
    0 < deuteronBindingOverMp anc.α := by
  have hx := alpha_div_pi_bounds anc
  have h_a_sq : anc.α ^ 2 < 1 / 10000 := by nlinarith [anc.hα_pos, anc.hα_small]
  have hE0_pos : 0 < nambuQuantumOverMp anc.α := by
    dsimp [nambuQuantumOverMp]; exact div_pos (by norm_num) (by linarith)
  have h_cf_pos : 0 < pionCoulombFactor anc.α := by
    dsimp [pionCoulombFactor]
    have h_two : 2 * anc.α / Real.pi = 2 * (anc.α / Real.pi) := by ring
    have h1 : 0 < 1 - 2 * anc.α / Real.pi := by rw [h_two]; linarith [hx.2]
    have h2 : 1 - 2 * anc.α / Real.pi < 1 := by rw [h_two]; linarith [hx.1]
    have h_prod_lt : (1 / 2 : ℝ) * anc.α * (1 - 2 * anc.α / Real.pi) < 1 := by
      calc (1 / 2 : ℝ) * anc.α * (1 - 2 * anc.α / Real.pi)
          < (1 / 2 : ℝ) * anc.α := by simpa using mul_lt_mul_of_pos_left h2 (by linarith [anc.hα_pos])
        _ < 1 := by nlinarith [anc.hα_small]
    linarith
  have h_cf_lt1 : pionCoulombFactor anc.α < 1 := by
    dsimp [pionCoulombFactor]
    have h_two : 2 * anc.α / Real.pi = 2 * (anc.α / Real.pi) := by ring
    have h1 : 0 < 1 - 2 * anc.α / Real.pi := by rw [h_two]; linarith [hx.2]
    linarith [mul_pos (by linarith [anc.hα_pos] : 0 < (1 / 2 : ℝ) * anc.α) h1]
  have hE0pi_eq : E0PiOverMp anc.α = nambuQuantumOverMp anc.α * pionCoulombFactor anc.α := by
    dsimp [E0PiOverMp, pionMassDressedOverMp]; ring
  exact ⟨hE0_pos,
         by rw [hE0pi_eq]; exact mul_pos hE0_pos h_cf_pos,
         by rw [hE0pi_eq]; nlinarith,
         by dsimp [deuteronBindingOverMp, pionMassDressedOverMp]
            have : 0 < 2 * nambuQuantumOverMp anc.α * pionCoulombFactor anc.α := mul_pos (by linarith) h_cf_pos
            positivity⟩

theorem manifest_planck_subharmonic_and_look_elsewhere (anc : DimensionlessAnchor) :
    (0 < alphaG_refined anc.α ∧
     protonToPlanckMassRatio anc.α =
       Real.sqrt (Real.sqrt 3) * anc.α ^ 9 * Real.sqrt (1 - (21 / 5 : ℝ) * (anc.α / Real.pi)) ∧
     (Real.sqrt (Real.sqrt 3)) ^ 4 = 3) ∧
    (0 < baryonAsymmetry anc.α) ∧
    ((1 : ℚ) / 254) ^ 10 < (1 : ℚ) / 10 ^ 24 := by
  have hx := alpha_div_pi_bounds anc
  have h_sub := manifest_planck_subharmonic anc.α anc.hα_pos
  exact ⟨⟨alphaG_refined_positive anc.α anc.hα_pos (by linarith [hx.2]), h_sub.1, h_sub.2⟩,
         baryon_asymmetry_pos anc.α anc.hα_pos,
         by norm_num⟩

end

end Tev.L07.DimensionlessCore
