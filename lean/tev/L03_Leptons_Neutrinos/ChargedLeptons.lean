import Mathlib
import tev.L00_Basis.SpinCovering
import tev.L01_Continuum.FrenkelYield
import tev.L03_Leptons_Neutrinos.KoideUniversal

/-!
# СЛОЙ L03: ЗАРЯЖЕННЫЕ ЛЕПТОНЫ — ВИРИАЛ ЛАУЭ, ТОРОИДАЛЬНЫЕ ПРУЖИНЫ, СПИН, g-2 И МЮОН C₂
Объединяет `TevLaueEquipartition` + TASK-01, TASK-07 (`TevAnalyticalUpgradesA`),
`TevLeptonTorus`, `TevLeptonMonopole`, `TevMuonSpectrum` и аномалию (g-2) из `TevMesonAnomaly`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L03.ChargedLeptons

noncomputable section

open Tev.L00 SpinCovering
open Tev.L01 FrenkelYield

-- ============================================================================
-- 1. Вириал Лауэ 50/50 (вывод через HasDerivAt) и равновесие кольца r₀/R_e = α
-- ============================================================================

def scaledSolitonEnergy (E_circ E_tail l : ℝ) : ℝ :=
  l * E_circ + l⁻¹ * E_tail

theorem laue_virial_hasDerivAt (E_circ E_tail : ℝ) :
    HasDerivAt (scaledSolitonEnergy E_circ E_tail) (E_circ - E_tail) 1 := by
  have h1 : HasDerivAt (fun l : ℝ => l * E_circ) E_circ 1 := by
    have h := (hasDerivAt_id (1 : ℝ)).mul_const E_circ; rw [one_mul] at h; exact h
  have h2 : HasDerivAt (fun l : ℝ => l⁻¹ * E_tail) (- E_tail) 1 := by
    have h := (hasDerivAt_inv (one_ne_zero : (1 : ℝ) ≠ 0)).mul_const E_tail
    have h_eq : (-((1 : ℝ) ^ 2)⁻¹) * E_tail = - E_tail := by norm_num
    rw [h_eq] at h; exact h
  have h_sum := h1.add h2
  have h_eq2 : E_circ + (- E_tail) = E_circ - E_tail := by ring
  rw [h_eq2] at h_sum; exact h_sum

theorem laue_virial_stationarity_iff (E_circ E_tail : ℝ) :
    deriv (scaledSolitonEnergy E_circ E_tail) 1 = 0 ↔ E_circ = E_tail := by
  rw [(laue_virial_hasDerivAt E_circ E_tail).deriv]
  exact sub_eq_zero

theorem laue_equipartition_derived (E_circ E_tail : ℝ)
    (h_stat : deriv (scaledSolitonEnergy E_circ E_tail) 1 = 0) :
    let E_rest := scaledSolitonEnergy E_circ E_tail 1
    E_circ = E_tail ∧ E_circ = E_rest / 2 ∧ E_tail = E_rest / 2 := by
  intro E_rest
  have h_eq : E_circ = E_tail := (laue_virial_stationarity_iff E_circ E_tail).mp h_stat
  have h_rest : E_rest = E_circ + E_tail := by
    dsimp [E_rest, scaledSolitonEnergy]; norm_num
  refine ⟨h_eq, by linarith, by linarith⟩

theorem laue_virial_strict_minimum (E₀ l : ℝ) (hE : 0 < E₀) (hl_pos : 0 < l) (hl_ne : l ≠ 1) :
    scaledSolitonEnergy E₀ E₀ 1 < scaledSolitonEnergy E₀ E₀ l := by
  dsimp [scaledSolitonEnergy]
  have h_div_pos : 0 < (l - 1) ^ 2 / l := div_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr hl_ne)) hl_pos
  have hl_ne0 : l ≠ 0 := ne_of_gt hl_pos
  have h_id : (l * E₀ + l⁻¹ * E₀) - (1 * E₀ + 1⁻¹ * E₀) = E₀ * ((l - 1) ^ 2 / l) := by
    have h_comm : l⁻¹ * E₀ = E₀ / l := by rw [mul_comm, div_eq_mul_inv]
    rw [inv_one, one_mul, h_comm, ← mul_div_assoc, eq_div_iff hl_ne0]
    calc (l * E₀ + E₀ / l - (E₀ + E₀)) * l
        = l ^ 2 * E₀ + E₀ * (l / l) - 2 * E₀ * l := by ring
      _ = l ^ 2 * E₀ + E₀ * 1 - 2 * E₀ * l := by rw [div_self hl_ne0]
      _ = E₀ * (l - 1) ^ 2 := by ring
  have h_pos_diff : 0 < E₀ * ((l - 1) ^ 2 / l) := mul_pos hE h_div_pos
  linarith

def ringBalanceEnergy (E₀ α x : ℝ) : ℝ :=
  (1 / 2 : ℝ) * E₀ * (x / α + α / x)

theorem ring_balance_hasDerivAt (E₀ α x : ℝ) (hx : x ≠ 0) :
    HasDerivAt (ringBalanceEnergy E₀ α) ((1 / 2 : ℝ) * E₀ * (1 / α - α / x ^ 2)) x := by
  have h1 : HasDerivAt (fun t : ℝ => t / α) (1 / α) x := (hasDerivAt_id x).div_const α
  have h2 : HasDerivAt (fun t : ℝ => α / t) (- α / x ^ 2) x := by
    have h := (hasDerivAt_inv hx).const_mul α
    have h_fn : (fun t : ℝ => α * t⁻¹) = (fun t : ℝ => α / t) := by ext t; rw [div_eq_mul_inv]
    have h_eq : α * (- (x ^ 2)⁻¹) = - α / x ^ 2 := by rw [div_eq_mul_inv]; ring
    rw [h_fn, h_eq] at h; exact h
  have h_sum := (h1.add h2).const_mul ((1 / 2 : ℝ) * E₀)
  have h_eq2 : (1 / 2 : ℝ) * E₀ * (1 / α + (- α / x ^ 2)) =
      (1 / 2 : ℝ) * E₀ * (1 / α - α / x ^ 2) := by ring
  rw [h_eq2] at h_sum; exact h_sum

theorem ring_equilibrium_aspect_iff (E₀ α x : ℝ) (hE : 0 < E₀) (hα : 0 < α) (hx : 0 < x) :
    deriv (ringBalanceEnergy E₀ α) x = 0 ↔ x = α := by
  rw [(ring_balance_hasDerivAt E₀ α x (ne_of_gt hx)).deriv]
  have h_halfE : (1 / 2 : ℝ) * E₀ ≠ 0 := by linarith
  constructor
  · intro h_dz
    have h_eq_div : 1 / α = α / x ^ 2 := sub_eq_zero.mp ((mul_eq_zero.mp h_dz).resolve_left h_halfE)
    have h_sq : x ^ 2 = α ^ 2 := by
      have h_mul := congrArg (fun t => t * (α * x ^ 2)) h_eq_div
      have hα_ne : α ≠ 0 := ne_of_gt hα
      have hx2_ne : x ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt hx)
      calc x ^ 2 = (1 / α) * (α * x ^ 2) := by rw [one_div, inv_mul_cancel_left₀ hα_ne]
        _ = (α / x ^ 2) * (α * x ^ 2) := h_mul
        _ = α * α * (x ^ 2 / x ^ 2) := by ring
        _ = α * α * 1 := by rw [div_self hx2_ne]
        _ = α ^ 2 := by ring
    nlinarith
  · intro h_xα; subst h_xα
    have hx_ne : x ≠ 0 := ne_of_gt hx
    have h_sub : 1 / x - x / x ^ 2 = 0 := by
      have : x / x ^ 2 = 1 / x := by rw [sq, div_mul_eq_div_div, div_self hx_ne]
      rw [this, sub_self]
    rw [h_sub, mul_zero]

theorem ring_equilibrium_strict_minimum (E₀ α x : ℝ)
    (hE : 0 < E₀) (hα : 0 < α) (hx : 0 < x) (hx_ne : x ≠ α) :
    ringBalanceEnergy E₀ α α < ringBalanceEnergy E₀ α x := by
  dsimp [ringBalanceEnergy]
  have h_pos_term : 0 < (1 / 2 : ℝ) * E₀ * ((x - α) ^ 2 / (α * x)) :=
    mul_pos (by linarith) (div_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr hx_ne)) (mul_pos hα hx))
  have hα_ne : α ≠ 0 := ne_of_gt hα
  have hx_ne0 : x ≠ 0 := ne_of_gt hx
  have h_sum : x / α + α / x - (1 + 1) = (x ^ 2 - 2 * α * x + α ^ 2) / (α * x) := by
    rw [eq_div_iff (mul_ne_zero hα_ne hx_ne0)]
    calc (x / α + α / x - (1 + 1)) * (α * x)
        = x ^ 2 * (α / α) + α ^ 2 * (x / x) - 2 * α * x := by ring
      _ = x ^ 2 * 1 + α ^ 2 * 1 - 2 * α * x := by rw [div_self hα_ne, div_self hx_ne0]
      _ = x ^ 2 - 2 * α * x + α ^ 2 := by ring
  have h_diff : (1 / 2 : ℝ) * E₀ * (x / α + α / x) - (1 / 2 : ℝ) * E₀ * (α / α + α / α) =
      (1 / 2 : ℝ) * E₀ * ((x - α) ^ 2 / (α * x)) := by
    rw [div_self hα_ne]
    calc (1 / 2 : ℝ) * E₀ * (x / α + α / x) - (1 / 2 : ℝ) * E₀ * (1 + 1)
        = (1 / 2 : ℝ) * E₀ * (x / α + α / x - (1 + 1)) := by ring
      _ = (1 / 2 : ℝ) * E₀ * ((x ^ 2 - 2 * α * x + α ^ 2) / (α * x)) := by rw [h_sum]
      _ = (1 / 2 : ℝ) * E₀ * ((x - α) ^ 2 / (α * x)) := by ring
  linarith

theorem ring_equilibrium_yields_frenkel_mises (E₀ G₀ r₀ R_e α : ℝ)
    (hE : 0 < E₀) (hα : 0 < α) (hr : 0 < r₀) (hR : 0 < R_e)
    (h_eq : deriv (ringBalanceEnergy E₀ α) (r₀ / R_e) = 0) :
    r₀ / R_e = α ∧
    toroidalContourYieldStress G₀ r₀ R_e = macroYieldStress α G₀ := by
  have hx : 0 < r₀ / R_e := div_pos hr hR
  have h_aspect : r₀ / R_e = α := (ring_equilibrium_aspect_iff E₀ α (r₀ / R_e) hE hα hx).mp h_eq
  refine ⟨h_aspect, ?_⟩
  rw [toroidal_core_contour_integral, h_aspect]
  dsimp [macroYieldStress]

-- ============================================================================
-- 2. Классификация лептонных торов и сжатые пружины поколений
-- ============================================================================

inductive DefectTopology | Torus2D | Knot3D deriving DecidableEq

def baryonNumber : DefectTopology → ℤ
  | DefectTopology.Torus2D => 0
  | DefectTopology.Knot3D  => 1

theorem zero_baryon_iff_torus (t : DefectTopology) :
    baryonNumber t = 0 ↔ t = DefectTopology.Torus2D := by
  cases t <;> decide

theorem leptons_are_not_knots : baryonNumber DefectTopology.Torus2D = 0 := by
  rw [zero_baryon_iff_torus]

theorem proton_distinct_from_lepton :
    baryonNumber DefectTopology.Knot3D ≠ baryonNumber DefectTopology.Torus2D := by
  dsimp [baryonNumber]; decide

def turns_along (n : ℕ) : ℕ := 2 * n - 1
def turns_across (n : ℕ) : ℕ := n

theorem electron_spring : turns_along 1 = 1 ∧ turns_across 1 = 1 := by decide
theorem muon_spring : turns_along 2 = 3 ∧ turns_across 2 = 2 := by decide
theorem tau_spring : turns_along 3 = 5 ∧ turns_across 3 = 3 := by decide

def springWinding (n : ℕ) : ℚ := (turns_along n : ℚ) / (turns_across n : ℚ)
theorem electron_winding : springWinding 1 = 1 := by norm_num [springWinding, turns_along, turns_across]
theorem muon_winding : springWinding 2 = 3 / 2 := by norm_num [springWinding, turns_along, turns_across]
theorem tau_winding : springWinding 3 = 5 / 3 := by norm_num [springWinding, turns_along, turns_across]

def springExcessTension (n : ℕ) : ℚ := springWinding n - 1
theorem electron_is_ground_state : springExcessTension 1 = 0 := by
  norm_num [springExcessTension, springWinding, turns_along, turns_across]
theorem muon_spring_has_excess_tension : springExcessTension 2 = 1 / 2 := by
  norm_num [springExcessTension, springWinding, turns_along, turns_across]
theorem tau_spring_has_highest_tension : springExcessTension 2 < springExcessTension 3 := by
  norm_num [springExcessTension, springWinding, turns_along, turns_across]

def ringRadius (hbar_c m : ℝ) : ℝ := hbar_c / m
def torusAspectRatio (n : ℕ) (α : ℝ) : ℝ := (springWinding n : ℝ) * α
def coreRadius (n : ℕ) (α R : ℝ) : ℝ := torusAspectRatio n α * R

theorem electron_core_is_classical_radius (α R : ℝ) : coreRadius 1 α R = α * R := by
  dsimp [coreRadius, torusAspectRatio]; rw [electron_winding]; ring

theorem aspect_ratio_exact (n : ℕ) (α R : ℝ) (hR : R ≠ 0) :
    coreRadius n α R / R = torusAspectRatio n α := by
  dsimp [coreRadius]; exact mul_div_cancel_right₀ (torusAspectRatio n α) hR

theorem tau_is_relatively_thickest_torus (α : ℝ) (hα : 0 < α) :
    torusAspectRatio 1 α < torusAspectRatio 2 α ∧ torusAspectRatio 2 α < torusAspectRatio 3 α := by
  have he : torusAspectRatio 1 α = 1 * α := by
    dsimp [torusAspectRatio]; rw [electron_winding]; ring
  have hμ : torusAspectRatio 2 α = (3 / 2 : ℝ) * α := by
    dsimp [torusAspectRatio]; rw [muon_winding]; norm_num
  have hτ : torusAspectRatio 3 α = (5 / 3 : ℝ) * α := by
    dsimp [torusAspectRatio]; rw [tau_winding]; norm_num
  rw [he, hμ, hτ]; constructor <;> linarith

theorem ring_radius_monotone_decreasing (hbar_c m1 m2 : ℝ)
    (hh : 0 < hbar_c) (hm1 : 0 < m1) (hm12 : m1 < m2) :
    ringRadius hbar_c m2 < ringRadius hbar_c m1 := div_lt_div_of_pos_left hh hm1 hm12

theorem physical_core_absolute_hierarchy
    (hbar_c me mμ mτ α : ℝ) (hh : 0 < hbar_c) (hα : 0 < α) (hme : 0 < me)
    (h_mu_mass : (3 / 2 : ℝ) * me < mμ) (h_tau_mass : (10 / 9 : ℝ) * mμ < mτ) :
    let r_e := coreRadius 1 α (ringRadius hbar_c me)
    let r_μ := coreRadius 2 α (ringRadius hbar_c mμ)
    let r_τ := coreRadius 3 α (ringRadius hbar_c mτ)
    r_τ < r_μ ∧ r_μ < r_e := by
  intro r_e r_μ r_τ
  have hr_e : r_e = α * hbar_c / me := by
    dsimp [r_e, coreRadius, torusAspectRatio, ringRadius]; rw [electron_winding]; ring
  have hr_μ : r_μ = (3 / 2 : ℝ) * (α * hbar_c) / mμ := by
    dsimp [r_μ, coreRadius, torusAspectRatio, ringRadius]; rw [muon_winding]; ring
  have hr_τ : r_τ = (5 / 3 : ℝ) * (α * hbar_c) / mτ := by
    dsimp [r_τ, coreRadius, torusAspectRatio, ringRadius]; rw [tau_winding]; ring
  have h_num : 0 < α * hbar_c := mul_pos hα hh
  have hmμ : 0 < mμ := by linarith
  have hmτ : 0 < mτ := by linarith
  constructor
  · rw [hr_τ, hr_μ]
    have h_eq1 : (5 / 3 : ℝ) * (α * hbar_c) / mτ = ((5 / 3 : ℝ) / mτ) * (α * hbar_c) := by ring
    have h_eq2 : (3 / 2 : ℝ) * (α * hbar_c) / mμ = ((3 / 2 : ℝ) / mμ) * (α * hbar_c) := by ring
    rw [h_eq1, h_eq2]; apply mul_lt_mul_of_pos_right _ h_num
    rw [div_lt_iff₀ hmτ]
    have h_assoc1 : (3 / 2 : ℝ) / mμ * mτ = ((3 / 2 : ℝ) * mτ) / mμ := by ring
    rw [h_assoc1, lt_div_iff₀ hmμ]; linarith [h_tau_mass]
  · rw [hr_μ, hr_e]
    have h_eq1 : (3 / 2 : ℝ) * (α * hbar_c) / mμ = ((3 / 2 : ℝ) / mμ) * (α * hbar_c) := by ring
    have h_eq2 : α * hbar_c / me = (1 / me) * (α * hbar_c) := by ring
    rw [h_eq1, h_eq2]; apply mul_lt_mul_of_pos_right _ h_num
    rw [div_lt_iff₀ hmμ]
    have h_assoc2 : 1 / me * mμ = mμ / me := by ring
    rw [h_assoc2, lt_div_iff₀ hme]; exact h_mu_mass

inductive ThreadChirality | RightHanded | LeftHanded deriving DecidableEq
def threadSign : ThreadChirality → ℤ | .RightHanded => 1 | .LeftHanded => -1
def conjugateChirality : ThreadChirality → ThreadChirality
  | .RightHanded => .LeftHanded | .LeftHanded => .RightHanded

theorem thread_annihilation_cancellation (c : ThreadChirality) :
    threadSign c + threadSign (conjugateChirality c) = 0 := by cases c <;> rfl

-- ============================================================================
-- 3. Монополь, спин 1/2, g-фактор Дирака, аномалия Швингера и (g-2)
-- ============================================================================

theorem gauss_cavitation_boundary_flux (flux_inf flux_core bulk_integral : ℝ)
    (h_bulk : bulk_integral = 0) (h_ostrog : flux_inf - flux_core = bulk_integral) :
    flux_inf = flux_core := by linarith

def topologicalChargeFromCovering (n : ℕ) : ℚ := (n : ℚ) / 2
def elementaryChargeUnits : ℚ := topologicalChargeFromCovering spinor_covering_turns

theorem charge_is_unit_iff_two_sheeted (n : ℕ) :
    topologicalChargeFromCovering n = 1 ↔ n = 2 := by
  dsimp [topologicalChargeFromCovering]
  constructor
  · intro h
    have hq : (n : ℚ) = 2 := by linarith
    exact_mod_cast hq
  · rintro rfl
    norm_num

theorem electron_charge_is_one : elementaryChargeUnits = 1 := by
  dsimp [elementaryChargeUnits]; rw [charge_is_unit_iff_two_sheeted]; rfl

def leptonSpin : ℚ := 1 / (spinor_covering_turns : ℚ)
theorem lepton_spin_is_half : leptonSpin = 1 / 2 := by norm_num [leptonSpin, spinor_covering_turns]

def diracGFactor : ℚ := 2 * (spinor_covering_turns : ℚ) / 2
theorem dirac_g_factor_exact : diracGFactor = 2 := by norm_num [diracGFactor, spinor_covering_turns]

def schwingerAnomalyLeading (α : ℝ) : ℝ := α / (2 * Real.pi)
theorem schwinger_anomaly_positive (α : ℝ) (hα : 0 < α) : 0 < schwingerAnomalyLeading α :=
  div_pos hα (mul_pos (by norm_num) Real.pi_pos)

theorem total_g_factor_greater_than_two (α : ℝ) (hα : 0 < α) :
    2 < 2 * (1 + schwingerAnomalyLeading α) := by
  linarith [schwinger_anomaly_positive α hα]

def hbar_from_vortex (Mp c lambda_p : ℝ) : ℝ := Mp * c * lambda_p
theorem spin_half_from_double_covering (Mp c lambda_p : ℝ) :
    let hbar := hbar_from_vortex Mp c lambda_p
    hbar / 2 = (1 / 2 : ℝ) * hbar := by intro hbar; ring

def schwinger_C1_coeff : ℚ := 1 / 2

def lepton_anomaly_ratio : ℚ := ((15 : ℚ) - 1) / ((6 : ℚ) - 1)
theorem lepton_anomaly_ratio_exact : lepton_anomaly_ratio = 14 / 5 := by
  dsimp [lepton_anomaly_ratio]; norm_num

-- ============================================================================
-- 4. Прецизионная спектроскопия мюона 2-го порядка (C₂ = 27/5)
-- ============================================================================

structure MuonModelParams where
  m_mu_bare : ℝ
  α : ℝ
  pi : ℝ
  hbare : 0 < m_mu_bare
  hα : 0 < α
  hpi : 0 < pi

def C1_coeff : ℝ := 3 / 2
def C2_coeff : ℝ := 27 / 5

def m_mu_order1 (p : MuonModelParams) : ℝ := p.m_mu_bare * (1 + C1_coeff * (p.α / p.pi))
def m_mu_order2 (p : MuonModelParams) : ℝ :=
  p.m_mu_bare * (1 + C1_coeff * (p.α / p.pi) + C2_coeff * (p.α / p.pi) ^ 2)
def delta_P2_contribution (p : MuonModelParams) : ℝ :=
  p.m_mu_bare * C2_coeff * (p.α / p.pi) ^ 2

theorem C1_exact_value : C1_coeff = (3 : ℝ) / 2 := rfl
theorem C2_exact_value : C2_coeff = (27 : ℝ) / 5 := rfl

theorem muon_mass_order_additive (p : MuonModelParams) :
    m_mu_order2 p = m_mu_order1 p + delta_P2_contribution p := by
  unfold m_mu_order2 m_mu_order1 delta_P2_contribution; ring

theorem delta_P2_strictly_positive (p : MuonModelParams) :
    0 < delta_P2_contribution p := by
  unfold delta_P2_contribution C2_coeff
  have h_sq : 0 < (p.α / p.pi) ^ 2 := pow_pos (div_pos p.hα p.hpi) 2
  exact mul_pos (mul_pos p.hbare (by norm_num)) h_sq

theorem muon_dressed_heavier_than_order1 (p : MuonModelParams) :
    m_mu_order1 p < m_mu_order2 p := by
  linarith [muon_mass_order_additive p, delta_P2_strictly_positive p]

/-- Число фазовых ячеек на поверхности вихревого тора поколения n: p(n) · q(n) = (2n - 1)n -/
def torusPhaseCells (n : ℕ) : ℕ := turns_along n * turns_across n

theorem torus_phase_cells_values :
    torusPhaseCells 1 = 1 ∧ torusPhaseCells 2 = 6 ∧ torusPhaseCells 3 = 15 := by
  dsimp [torusPhaseCells, turns_along, turns_across]
  decide

theorem torus_phase_cells_factorization (n : ℕ) (hn : 1 ≤ n) :
    (torusPhaseCells n : ℤ) - 1 = ((n : ℤ) - 1) * (2 * (n : ℤ) + 1) := by
  dsimp [torusPhaseCells, turns_along, turns_across]
  have h2n : ((2 * n - 1 : ℕ) : ℤ) = 2 * (n : ℤ) - 1 := by omega
  rw [h2n]
  ring

/-- [КЛАСС I + КЛАСС II] Вывод отношения избыточных аномалий (g-2) тяжёлых лептонов
    Δa_τ / Δa_μ = 14/5 напрямую из намоток тора (2n-1)n относительно электрона n = 1 -/
theorem lepton_anomaly_ratio_from_cells (κ : ℝ) (hκ : κ ≠ 0) :
    (κ * ((torusPhaseCells 3 : ℝ) - (torusPhaseCells 1 : ℝ))) /
      (κ * ((torusPhaseCells 2 : ℝ) - (torusPhaseCells 1 : ℝ))) = 14 / 5 := by
  rcases torus_phase_cells_values with ⟨h1, h2, h3⟩
  rw [h1, h2, h3]
  field_simp [hκ]
  norm_num

/-- Идеальный сдвиговый предел прочности Френкеля на длине волны сдвига -/
def frenkelShearLimit (G₀ : ℝ) : ℝ := G₀ / (2 * Real.pi)

/-- Плотность импедансного увлечения границы раздела фаз на единицу длины контура -/
def boundaryLayerSlipDensity (α : ℝ) : ℝ := α / (2 * Real.pi)

/-- [КЛАСС I] Вывод аномалии Швингера a_e = α/(2π):
    1) Отношение предела текучести Мизеса к пределу Френкеля равно 2πα;
    2) Контурный интеграл плотности сдвига по замкнутой окружности S¹ радиуса R > 0,
       нормированный на длину контура 2πR, тождественно равен α/(2π). -/
theorem schwinger_anomaly_derived_from_frenkel_contour_integral
    (G₀ α R : ℝ) (hG : G₀ ≠ 0) (hR : 0 < R) :
    let σ_yield := α * G₀
    let τ_F := frenkelShearLimit G₀
    let C := 2 * Real.pi * R
    (σ_yield / τ_F = 2 * Real.pi * α) ∧
    ((1 / C) * ∫ _θ in (0 : ℝ)..(2 * Real.pi), boundaryLayerSlipDensity α * R = α / (2 * Real.pi)) := by
  intro σ_yield τ_F C
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  constructor
  · dsimp [σ_yield, τ_F, frenkelShearLimit]
    field_simp [hG, hpi]
  · dsimp [C, boundaryLayerSlipDensity]
    have hR_ne : R ≠ 0 := ne_of_gt hR
    have h_const : (∫ _θ in (0 : ℝ)..(2 * Real.pi), α / (2 * Real.pi) * R) =
        (2 * Real.pi) * (α / (2 * Real.pi) * R) := by
      rw [intervalIntegral.integral_const, sub_zero, smul_eq_mul]
    rw [h_const]
    field_simp [hR_ne, hpi]

-- ============================================================================
-- Закрытие Пунктов 10 и 11 (знаменатель 144 и уникальность витков мюона (3,2))
-- ============================================================================

/-- [КЛАСС I + КЛАСС II] Геометрическое происхождение знаменателя 144 = (d · N_spin)²
    в двухпетлевом разложении КЭД как НОК((d·N_rev)², N_spin²) = НОК(36, 16)
    и тождество калибровочных секторов КЭД 119/36 - 31/16 = 197/144 -/
theorem g2_denominator_from_phase_space :
    let d := 3
    let N_spin := 4
    let N_rev := 2
    (d * N_spin) ^ 2 = 144 ∧
    Nat.lcm ((d * N_rev) ^ 2) (N_spin ^ 2) = 144 ∧
    (119 / 36 : ℚ) - (31 / 16 : ℚ) = 197 / 144 := by
  refine ⟨by decide, by decide, by norm_num⟩

/-- [КЛАСС I] Единственность совпадения витков поколений с трилистником (3,2):
    среди всех n ≥ 1 условие (turns_along n, turns_across n) = (3, 2)
    выполняется ТОГДА И ТОЛЬКО ТОГДА, когда n = 2 (мюон) -/
theorem winding_matches_trefoil_iff_muon (n : ℕ) :
    turns_along n = 3 ∧ turns_across n = 2 ↔ n = 2 := by
  dsimp [turns_along, turns_across]
  omega

/-- Электрон (n=1) — ненапряжённое основное состояние (1,1) без избыточного натяжения
    и без 3-витковой полоидальной косы; тау (n=3) — мода (5,3) -/
theorem electron_and_tau_do_not_match_trefoil_braid :
    (turns_along 1 : ℚ) / (turns_across 1 : ℚ) - 1 = 0 ∧
    ¬ (turns_along 1 = 3 ∧ turns_across 1 = 2) ∧
    (turns_along 3 = 5 ∧ turns_across 3 = 3) ∧
    ¬ (turns_along 3 = 3 ∧ turns_across 3 = 2) := by
  dsimp [turns_along, turns_across]
  refine ⟨by norm_num, by decide, by decide, by decide⟩

-- ============================================================================
-- 5. Масштаб суммы масс лептонов: ∑m = N_rev · M_p
-- ============================================================================

/-- Число оборотов спинорного накрытия (двулистное накрытие Spin(3) → SO(3)): N_rev = 2. -/
def revTurns : ℕ := spinor_covering_turns

theorem revTurns_eq_two : revTurns = 2 := rfl

/-- Масштаб лептонной ячейки: `M_cell = M_p / d` при `d = 3` (C₃-разбиение трилистника).
    Формальный шаг разбиения --- `cell_mass_from_c3_partition` ниже; физические
    предпосылки (энергия протонного трилистника равна `M_p`, лептонная ячейка ---
    одна пучность) в ядре не выведены. -/
def leptonCellMass (M_p : ℝ) : ℝ := M_p / 3

/-- Сумма масс трёх поколений Коидэ через инварианты: `6μ² = N_rev · d · μ²` при `d = 3`,
    `N_rev = 2` (частный случай `charged_lepton_sum_mass_const`). -/
theorem koide_sum_mass_eq_rev_dim_cell (μ θ : ℝ) :
    Tev.L03.KoideUniversal.chargedLeptonSumMass μ θ = (revTurns : ℝ) * 3 * μ ^ 2 := by
  rw [Tev.L03.KoideUniversal.charged_lepton_sum_mass_const, revTurns_eq_two]
  norm_num

/-- Мост масштаба: при `μ² = M_cell = M_p/3` сумма масс равна `N_rev · M_p`. -/
theorem lepton_sum_mass_eq_rev_Mp (μ M_p : ℝ) (hμ : μ ^ 2 = leptonCellMass M_p) (θ : ℝ) :
    Tev.L03.KoideUniversal.chargedLeptonSumMass μ θ = (revTurns : ℝ) * M_p := by
  rw [koide_sum_mass_eq_rev_dim_cell, hμ, leptonCellMass, revTurns_eq_two]
  ring

/-- Обратное направление: равенство `∑m = N_rev · M_p` равносильно `μ² = M_cell`. -/
theorem cell_mass_iff_sum_mass (μ M_p : ℝ) (θ : ℝ) :
    μ ^ 2 = leptonCellMass M_p ↔
      Tev.L03.KoideUniversal.chargedLeptonSumMass μ θ = (revTurns : ℝ) * M_p := by
  rw [koide_sum_mass_eq_rev_dim_cell, leptonCellMass, revTurns_eq_two]
  constructor
  · intro h
    rw [h]; ring
  · intro h
    norm_num at h
    rw [eq_div_iff (by norm_num : (3 : ℝ) ≠ 0)]
    linarith

/-- Итоговая форма: `∑m = 2 M_p`. -/
theorem lepton_sum_mass_eq_two_Mp (μ M_p : ℝ) (hμ : μ ^ 2 = leptonCellMass M_p) (θ : ℝ) :
    Tev.L03.KoideUniversal.chargedLeptonSumMass μ θ = 2 * M_p := by
  rw [lepton_sum_mass_eq_rev_Mp μ M_p hμ θ, revTurns_eq_two]
  norm_num

/-- Коэффициент `2` в `∑m = 2M_p` есть комбинация доказанных инвариантов: `6/3 = N_rev`. -/
theorem six_cells_div_three_is_rev : (6 : ℝ) / 3 = (revTurns : ℝ) := by
  rw [revTurns_eq_two]; norm_num

/-- Формальный шаг `M_cell = M_p/3`: если три пучности равны и их сумма равна `M_p`,
    то каждая равна `M_p/3`. Физические предпосылки (полная энергия трилистника
    равна `M_p`, лептонная ячейка --- одна пучность) остаются за пределами ядра. -/
theorem cell_mass_from_c3_partition (E : Fin 3 → ℝ) (M_p : ℝ)
    (h : E 0 = E 1 ∧ E 1 = E 2) (h_total : ∑ j, E j = M_p) :
    E 0 = leptonCellMass M_p := by
  have h1 : E 1 = E 0 := h.1.symm
  have h2 : E 2 = E 0 := h.2.symm.trans h.1.symm
  have hsum : (∑ j, E j) = 3 * E 0 := by
    rw [Fin.sum_univ_three, h1, h2]; ring
  rw [h_total] at hsum
  dsimp [leptonCellMass]
  linarith

/-- Полная цепочка: C₃-разбиение энергии трилистника и равенство `μ²` энергии
    пучности дают `∑m = 2M_p` (механизм `M_cell = M_p/3` остаётся предпосылкой). -/
theorem lepton_sum_mass_eq_two_Mp_from_c3 (E : Fin 3 → ℝ) (M_p μ : ℝ) (θ : ℝ)
    (h : E 0 = E 1 ∧ E 1 = E 2) (h_total : ∑ j, E j = M_p) (hμ : μ ^ 2 = E 0) :
    Tev.L03.KoideUniversal.chargedLeptonSumMass μ θ = 2 * M_p := by
  have hcell : E 0 = leptonCellMass M_p := cell_mass_from_c3_partition E M_p h h_total
  exact lepton_sum_mass_eq_two_Mp μ M_p (by rw [hμ, hcell]) θ

/-- Вириал Лауэ при равновесии кольца расщепляет покоящуюся энергию на две равные доли
    `E_circ = E_tail = E_rest/2`, то есть даёт множитель 2 (двухсекторное равновесие,
    согласующееся с `N_rev = 2`), но не 3: доля `1/3` при `E_rest ≠ 0` невозможна. -/
theorem laue_halves_not_thirds (E_circ E_tail : ℝ)
    (h_stat : deriv (scaledSolitonEnergy E_circ E_tail) 1 = 0)
    (h_rest : scaledSolitonEnergy E_circ E_tail 1 ≠ 0) :
    E_circ = scaledSolitonEnergy E_circ E_tail 1 / 2 ∧
    E_circ ≠ scaledSolitonEnergy E_circ E_tail 1 / 3 := by
  have h := laue_equipartition_derived E_circ E_tail h_stat
  have h2 : E_circ = scaledSolitonEnergy E_circ E_tail 1 / 2 := h.2.1
  refine ⟨h2, ?_⟩
  intro hcon
  have : scaledSolitonEnergy E_circ E_tail 1 = 0 := by linarith
  exact h_rest this

-- ============================================================================
-- 6. Проверки масштаба: Q = 2/3 не несёт масштабной информации
-- ============================================================================

/-- При `Q = 2/3` равенства `M_cell = M_p/3` и `∑m = 2M_p` эквивалентны перестановке
    `6 = 2·3`; это не независимый вывод масштаба. -/
theorem Q_scale_rearrangement (M_cell M_p : ℝ) :
    M_cell = M_p / 3 ↔ 6 * M_cell = 2 * M_p := by
  constructor <;> intro h <;> linarith

/-- Фиксация `Q = 2/3` не ограничивает `μ`: отношение Коидэ одинаково для всех
    масштабов (`koide_charged_ratio_const`), поэтому оно не может вывести `M_cell = M_p/3`. -/
theorem koide_Q_carries_no_scale (μ θ : ℝ) (hμ : μ ≠ 0) :
    Tev.L03.KoideUniversal.koideChargedRatio μ θ = 2 / 3 :=
  Tev.L03.KoideUniversal.koide_charged_ratio_const μ θ hμ

/-- Однородность суммы масс: масштаб входит квадратично. -/
theorem sum_mass_scales_quadratically (c μ θ : ℝ) :
    Tev.L03.KoideUniversal.chargedLeptonSumMass (c * μ) θ =
      c ^ 2 * Tev.L03.KoideUniversal.chargedLeptonSumMass μ θ := by
  rw [Tev.L03.KoideUniversal.charged_lepton_sum_mass_const,
    Tev.L03.KoideUniversal.charged_lepton_sum_mass_const]
  ring

/-- Нормировка `μ² = M_p/3` автоматически даёт `∑m = 2M_p`: это тождество `∑ r_k² = 6`,
    делённое на 3, а не вывод масштаба (ср. `DimensionlessCore.chargedLeptonBareOverMp`,
    где коэффициент `1/3` стоит в определении). -/
theorem bare_normalization_gives_two (M_p : ℝ) (hMp : 0 ≤ M_p) (θ : ℝ) :
    Tev.L03.KoideUniversal.chargedLeptonSumMass (Real.sqrt (M_p / 3)) θ = 2 * M_p := by
  rw [Tev.L03.KoideUniversal.charged_lepton_sum_mass_const]
  have h : (Real.sqrt (M_p / 3)) ^ 2 = M_p / 3 := Real.sq_sqrt (by linarith)
  rw [h]; ring

/-- Сумма энергий узлов триады `T(1,1), T(3,2), T(5,3)` к энергии трилистника: `1013/268`.
    Это одна из естественных «сравнительных» величин; она не равна ни `N_rev = 2`,
    ни `1/3`. -/
theorem triad_energy_ratio :
    (Tev.L00.TrefoilVariational.knotEnergy 1 1 + Tev.L00.TrefoilVariational.knotEnergy 3 2 +
      Tev.L00.TrefoilVariational.knotEnergy 5 3) / Tev.L00.TrefoilVariational.knotEnergy 3 2 =
      1013 / 268 := by
  dsimp [Tev.L00.TrefoilVariational.knotEnergy]; norm_num

theorem triad_energy_ratio_ne_rev :
    (Tev.L00.TrefoilVariational.knotEnergy 1 1 + Tev.L00.TrefoilVariational.knotEnergy 3 2 +
      Tev.L00.TrefoilVariational.knotEnergy 5 3) / Tev.L00.TrefoilVariational.knotEnergy 3 2 ≠
      (revTurns : ℚ) := by
  rw [triad_energy_ratio, revTurns_eq_two]; norm_num

theorem triad_energy_ratio_ne_third :
    (Tev.L00.TrefoilVariational.knotEnergy 1 1 + Tev.L00.TrefoilVariational.knotEnergy 3 2 +
      Tev.L00.TrefoilVariational.knotEnergy 5 3) / Tev.L00.TrefoilVariational.knotEnergy 3 2 ≠
      1 / 3 := by
  rw [triad_energy_ratio]; norm_num

/-- Произведение винтовых отношений триады: `W(1)·W(2)·W(3) = 5/2`, что не равно `N_rev`. -/
theorem lepton_triad_winding_product :
    springWinding 1 * springWinding 2 * springWinding 3 = 5 / 2 := by
  rw [electron_winding, muon_winding, tau_winding]; norm_num

theorem lepton_triad_winding_product_ne_rev :
    springWinding 1 * springWinding 2 * springWinding 3 ≠ (revTurns : ℚ) := by
  rw [lepton_triad_winding_product, revTurns_eq_two]; norm_num

/-- «Одна треть на полоидальную ячейку»: `I(3,2)/3 = 67/15`, что не равно `N_rev`. -/
theorem trefoil_third :
    Tev.L00.TrefoilVariational.knotEnergy 3 2 / 3 = 67 / 15 := by
  rw [Tev.L00.TrefoilVariational.trefoil_energy]; norm_num

/-- Поправка `δ_p = −(4/3)α²` к масштабу: относительный сдвиг равен ровно `(4/3)α²`. -/
theorem laue_relative_shift (α : ℝ) :
    (1 - (4 / 3) * α ^ 2) - 1 = - ((4 / 3) * α ^ 2) := by ring

/-- При `α ≥ 1/138` поправка `(4/3)α²` больше `1/15000`, то есть больше относительных
    точностей `m_μ` (`375·10⁻⁶/105.658375`) и `m_τ` (`0.09/1776.93`): масштаб с такой
    поправкой опровергается обеими массами. -/
theorem laue_virial_shift_exceeds_lepton_precision (α : ℝ) (hα : 1 / 138 ≤ α) :
    (4 / 3) * α ^ 2 > 1 / 15000 ∧
    (375 / 1000000 : ℝ) / (105658375 / 1000000) < 1 / 15000 ∧
    (9 / 100 : ℝ) / (177693 / 100) < 1 / 15000 := by
  refine ⟨?_, by norm_num, by norm_num⟩
  nlinarith [hα, sq_nonneg α]

/-- Классификация свидетельства для формулы: выведено в ядре, анзац/эффективное
    замыкание или опровергнуто. -/
inductive EvidenceClass
  | kernelDerived
  | ansatzOrEffectiveClosure
  | refuted
  deriving DecidableEq, Repr

/-- Статус масштабного соотношения `μ² = M_cell = M_p/3`: не выведено. -/
def leptonScaleEvidence : EvidenceClass := EvidenceClass.ansatzOrEffectiveClosure

theorem leptonScale_not_derived : leptonScaleEvidence ≠ EvidenceClass.kernelDerived := by
  decide

end


namespace Koide

/-- [КЛАСС III: условный анзац] Отношение суммарных поперечных и продольных витков тройки
    поколений лептонов (n = 1, 2, 3) равно (1+2+3)/(1+3+5) = 6/9 = 2/3, а нормированный
    на 3 поколения коллективный угол составляет (1/3) · (6/9) = 2/9.
    Числа P = 9, Q = 6 введены как анзац; это НЕ вывод лептонного угла из протонного
    узла T(3,2) и не доказательство θ₀ = 2/9 (Уровень Б, Класс III). -/
theorem lepton_triplet_winding_ratio_two_ninths :
    let P_lept : ℚ := turns_along 1 + turns_along 2 + turns_along 3
    let Q_lept : ℚ := turns_across 1 + turns_across 2 + turns_across 3
    P_lept = 9 ∧ Q_lept = 6 ∧ Q_lept / P_lept = 2 / 3 ∧ (1 / 3 : ℚ) * (Q_lept / P_lept) = 2 / 9 := by
  dsimp [turns_along, turns_across]
  norm_num

/-- Амплитуда легчайшего лептона (k = 1) на окружности Лоде -/
noncomputable def koideElectronAmplitude (θ : ℝ) : ℝ :=
  1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi / 3)

/-- [КЛАСС I] Критическая точка безмассового электрона θ_crit = π/12:
    1) в точке θ = π/12 амплитуда электрона тождественно равна нулю (m_e = 0);
    2) её производная в этой точке равна ровно -1, так что при малом сдвиге Δθ = π/12 - θ₀
       отношение √(m_e / M_scale) в первом порядке равно Δθ -/
theorem koide_critical_zero_electron_pi_div_12 :
    koideElectronAmplitude (Real.pi / 12) = 0 ∧
    HasDerivAt koideElectronAmplitude (-1) (Real.pi / 12) := by
  have h_ang : Real.pi / 12 + 2 * Real.pi / 3 = Real.pi - Real.pi / 4 := by ring
  have h_cos34 : Real.cos (Real.pi / 12 + 2 * Real.pi / 3) = - (Real.sqrt 2 / 2) := by
    rw [h_ang, Real.cos_pi_sub, Real.cos_pi_div_four]
  have h_sin34 : Real.sin (Real.pi / 12 + 2 * Real.pi / 3) = Real.sqrt 2 / 2 := by
    rw [h_ang, Real.sin_pi_sub, Real.sin_pi_div_four]
  have h_sq2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  constructor
  · dsimp [koideElectronAmplitude]
    rw [h_cos34]
    calc 1 + Real.sqrt 2 * -(Real.sqrt 2 / 2)
        = 1 - (Real.sqrt 2) ^ 2 / 2 := by ring
      _ = 1 - 2 / 2 := by rw [h_sq2]
      _ = 0 := by norm_num
  · have h_arg : HasDerivAt (fun θ : ℝ => θ + 2 * Real.pi / 3) 1 (Real.pi / 12) :=
      (hasDerivAt_id (Real.pi / 12)).add_const (2 * Real.pi / 3)
    have h_mul := ((h_arg.cos).const_mul (Real.sqrt 2)).const_add 1
    have h_val : Real.sqrt 2 * (-Real.sin (Real.pi / 12 + 2 * Real.pi / 3) * 1) = -1 := by
      rw [h_sin34]
      calc Real.sqrt 2 * (-(Real.sqrt 2 / 2) * 1)
          = - ((Real.sqrt 2) ^ 2 / 2) := by ring
        _ = - (2 / 2) := by rw [h_sq2]
        _ = -1 := by norm_num
    rw [h_val] at h_mul
    exact h_mul


/-- C₃-тождество: сумма трёх равноотстоящих фаз косинуса равна нулю при любом θ.
    Отсюда вектор `√m` лежит в плоскости, ортогональной `(1,1,1)`. -/
theorem cos_three_phase_sum (θ : ℝ) :
    (∑ k : Fin 3, Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) = 0 := by
  rw [Fin.sum_univ_three]
  simp only [Fin.val_zero, Fin.val_one, Fin.val_two, Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one,
    mul_zero, zero_div, add_zero]
  rw [show θ + 2 * Real.pi * 1 / 3 = θ + 2 * Real.pi / 3 by ring,
    show θ + 2 * Real.pi * 2 / 3 = θ + 4 * Real.pi / 3 by ring,
    Real.cos_add, Real.cos_add,
    Tev.L03.KoideUniversal.cos_two_pi_div_three, Tev.L03.KoideUniversal.sin_two_pi_div_three,
    Tev.L03.KoideUniversal.cos_four_pi_div_three, Tev.L03.KoideUniversal.sin_four_pi_div_three]
  ring

/-- C₃-тождество для квадратов: `∑ cos²(θ+2πk/3) = 3/2` при любом θ. Вместе с предыдущим
    это даёт `Q = 2/3` для ЛЮБОГО θ (поэтому инвариант Коидэ универсален — и для нейтрино). -/
theorem cos_three_phase_sq_sum (θ : ℝ) :
    (∑ k : Fin 3, Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3) ^ 2) = 3 / 2 := by
  rw [Fin.sum_univ_three]
  simp only [Fin.val_zero, Fin.val_one, Fin.val_two, Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one,
    mul_zero, zero_div, add_zero]
  rw [show θ + 2 * Real.pi * 1 / 3 = θ + 2 * Real.pi / 3 by ring,
    show θ + 2 * Real.pi * 2 / 3 = θ + 4 * Real.pi / 3 by ring,
    Real.cos_add, Real.cos_add,
    Tev.L03.KoideUniversal.cos_two_pi_div_three, Tev.L03.KoideUniversal.sin_two_pi_div_three,
    Tev.L03.KoideUniversal.cos_four_pi_div_three, Tev.L03.KoideUniversal.sin_four_pi_div_three]
  have hcs : Real.cos θ ^ 2 + Real.sin θ ^ 2 = 1 := Real.cos_sq_add_sin_sq θ
  have h3 : (Real.sqrt 3) ^ 2 = 3 := Real.sq_sqrt (by norm_num)
  nlinarith [hcs, h3]


/-! ## 2-мерное представление плоскости `⟂ (1,1,1)` -/

/-- Вещественная часть фазового вектора `k ↦ cos(2πk/3)`. -/
noncomputable def genRe : Fin 3 → ℝ := ![1, -1/2, -1/2]
/-- Мнимая часть фазового вектора `k ↦ sin(2πk/3)`. -/
noncomputable def genIm : Fin 3 → ℝ := ![0, Real.sqrt 3/2, -Real.sqrt 3/2]

lemma genRe_norm : dotProduct genRe genRe = 3/2 := by
  simp [dotProduct, genRe, Fin.sum_univ_three]; ring
lemma genIm_norm : dotProduct genIm genIm = 3/2 := by
  simp only [dotProduct, genIm, Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val, Fin.isValue]
  nlinarith [Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 3)]
lemma genRe_genIm : dotProduct genRe genIm = 0 := by
  simp [dotProduct, genRe, genIm, Fin.sum_univ_three]; ring

/-- Ориентация собственного вектора `2×2`-блока: для симметричного `[[α,β],[β,δ]]`
с собственным значением `λ` и вектором `(c,s)` имеет место `β·s = (λ−α)·c`. -/
theorem two_by_two_eigenvector_relation (α β δ l c s : ℝ)
    (h1 : α * c + β * s = l * c) (_h2 : β * c + δ * s = l * s) :
    β * s = (l - α) * c := by linarith


/-- Сумма масс трёх гармоник не зависит от угла `θ` (поворот по окружности Коидэ сохраняет
    `∑m`): `∑_k [μ(1+√2cos(θ+2πk/3))]² = 6μ²`. Это и есть «коррекция угла при неизменной
    сумме масс». -/
theorem sum_three_harmonic_masses (μ θ : ℝ) :
    (∑ k : Fin 3, (μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))) ^ 2)
      = 6 * μ ^ 2 := by
  have h1 := cos_three_phase_sum θ
  have h2 := cos_three_phase_sq_sum θ
  have hsq2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hexp : ∀ k : Fin 3, (μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))) ^ 2
      = μ ^ 2 + 2 * μ ^ 2 * Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)
        + 2 * μ ^ 2 * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2 := by
    intro k
    have hk : (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2
        = 1 + 2 * Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)
          + 2 * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2 := by nlinarith [hsq2]
    calc (μ * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3))) ^ 2
        = μ ^ 2 * (1 + Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2 := by ring
      _ = μ ^ 2 * (1 + 2 * Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)
            + 2 * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2) := by rw [hk]
      _ = μ ^ 2 + 2 * μ ^ 2 * Real.sqrt 2 * Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)
            + 2 * μ ^ 2 * (Real.cos (θ + 2 * Real.pi * (k : ℝ) / 3)) ^ 2 := by ring
  rw [Finset.sum_congr rfl (fun k _ => hexp k), Finset.sum_add_distrib, Finset.sum_add_distrib,
    ← Finset.mul_sum, ← Finset.mul_sum, h1, h2]
  simp only [Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
  ring

end Koide

end Tev.L03.ChargedLeptons
