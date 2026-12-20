import Mathlib
import tev.L00_Basis.TrefoilVariational

/-!
# СЛОЙ L04: КВАНТ НАМБУ (ОТ M_p), МЕЗОНЫ, CKM И СИЛЬНАЯ СВЯЗЬ α_s = 2/17
Объединяет мезонный сектор `TevMesonAnomaly` (без лептонного g-2, ушедшего в L03),
`TevCKM` и `TevStrongRunning`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L04.MesonNambuStrongCKM

noncomputable section

def antinodes_p : ℕ := 3
def windings_q : ℕ := 2
def spinor_dim : ℕ := 4
def spinor_rev : ℕ := 2

-- ============================================================================
-- 1. Квант Намбу E₀ (напрямую из M_p и I(3,2)=67/5) и мезоны π, K, ρ
-- ============================================================================

def nambuQuantum (Mp α : ℝ) : ℝ :=
  (5 / 67 : ℝ) * Mp / (1 - (4 / 3 : ℝ) * α ^ 2)

def pion_mode : ℕ := 2
def kaon_mode : ℕ := 7
def rho_mode : ℕ := 11

def pionMass (Mp α : ℝ) : ℝ := pion_mode * nambuQuantum Mp α
def kaonMass (Mp α : ℝ) : ℝ := kaon_mode * nambuQuantum Mp α
def rhoMass (Mp α : ℝ) : ℝ := rho_mode * nambuQuantum Mp α

theorem pion_mass_is_two_E0 (Mp α : ℝ) : pionMass Mp α = 2 * nambuQuantum Mp α := rfl
theorem kaon_mass_is_seven_E0 (Mp α : ℝ) : kaonMass Mp α = 7 * nambuQuantum Mp α := rfl
theorem rho_mass_is_eleven_E0 (Mp α : ℝ) : rhoMass Mp α = 11 * nambuQuantum Mp α := rfl

def a_mu_HVP_narrow (α m_mu M_rho : ℝ) : ℝ :=
  (2 / 3 : ℝ) * (α / Real.pi) ^ 2 * (m_mu / M_rho) ^ 2

theorem a_mu_HVP_narrow_pos (α m_mu M_rho : ℝ)
    (hα : 0 < α) (hm : 0 < m_mu) (hM : 0 < M_rho) :
    0 < a_mu_HVP_narrow α m_mu M_rho := by
  dsimp [a_mu_HVP_narrow]
  have h_frac1 : 0 < α / Real.pi := div_pos hα Real.pi_pos
  have h_frac2 : 0 < m_mu / M_rho := div_pos hm hM
  positivity

-- ============================================================================
-- 2. Матрица смешивания кварков CKM и угол Кабиббо
-- ============================================================================

def lode_angle : ℚ := (windings_q : ℚ) / (antinodes_p ^ 2 : ℚ)
theorem lode_angle_exact : lode_angle = 2 / 9 := by
  dsimp [lode_angle, windings_q, antinodes_p]; norm_num

def cabibboAngle (α : ℝ) : ℝ := (2 / 9 : ℝ) + (spinor_rev : ℝ) * (α / Real.pi)

theorem cabibbo_angle_pos (α : ℝ) (hα : 0 < α) : 0 < cabibboAngle α := by
  dsimp [cabibboAngle, spinor_rev]
  have : 0 < α / Real.pi := div_pos hα Real.pi_pos
  positivity

def V_us (α : ℝ) : ℝ := Real.sin (cabibboAngle α)
def V_ud (α : ℝ) : ℝ := Real.cos (cabibboAngle α)

theorem ckm_first_row_unitarity (α : ℝ) : (V_ud α) ^ 2 + (V_us α) ^ 2 = 1 := by
  dsimp [V_ud, V_us]; linarith [Real.sin_sq_add_cos_sq (cabibboAngle α)]

def wolfenstein_A : ℝ := Real.sqrt (2 / 3)
theorem wolfenstein_A_sq : wolfenstein_A ^ 2 = 2 / 3 := by
  dsimp [wolfenstein_A]; exact Real.sq_sqrt (by norm_num)

def V_cb (α : ℝ) : ℝ := wolfenstein_A * (V_us α) ^ 2
theorem V_cb_nonneg (α : ℝ) : 0 ≤ V_cb α := by
  dsimp [V_cb, wolfenstein_A]; exact mul_nonneg (Real.sqrt_nonneg _) (sq_nonneg _)

def tan_delta_CP : ℝ := (antinodes_p : ℝ) / Real.sqrt (windings_q : ℝ)
theorem tan_delta_CP_sq : tan_delta_CP ^ 2 = 9 / 2 := by
  dsimp [tan_delta_CP, antinodes_p, windings_q]
  rw [div_pow, Real.sq_sqrt (by norm_num)]; norm_num

-- ============================================================================
-- 3. Сильное взаимодействие α_s = 2/17 и конфайнмент
-- ============================================================================

def strongBaseDim : ℕ := (antinodes_p ^ 2 + windings_q ^ 2) + spinor_dim
theorem strong_base_is_17 : strongBaseDim = 17 := by
  dsimp [strongBaseDim, antinodes_p, windings_q, spinor_dim]

def alpha_s_tree : ℚ := (spinor_rev : ℚ) / (strongBaseDim : ℚ)
theorem alpha_s_tree_exact : alpha_s_tree = 2 / 17 := by
  dsimp [alpha_s_tree, spinor_rev]; rw [strong_base_is_17]; norm_num

def alpha_s_MZ (α : ℝ) : ℝ := (2 / 17 : ℝ) * (1 + (3 / 2 : ℝ) * (α / Real.pi))
theorem alpha_s_MZ_pos (α : ℝ) (hα : 0 < α) : 0 < alpha_s_MZ α := by
  dsimp [alpha_s_MZ]; have : 0 < α / Real.pi := div_pos hα Real.pi_pos; positivity

def linearConfinementPotential (σ_string r : ℝ) : ℝ := σ_string * r
theorem confinement_force_monotone (σ_string r₁ r₂ : ℝ)
    (hσ : 0 < σ_string) (hr : r₁ < r₂) :
    linearConfinementPotential σ_string r₁ < linearConfinementPotential σ_string r₂ :=
  mul_lt_mul_of_pos_left hr hσ

def coreShearModulus (G0 r0 r : ℝ) : ℝ := G0 * (r ^ 2 / (r ^ 2 + r0 ^ 2))
theorem asymptotic_freedom_at_origin (G0 r0 : ℝ) : coreShearModulus G0 r0 0 = 0 := by
  dsimp [coreShearModulus]; ring

/-- Релятивистская энтальпия Лауэ w = E + p_rad при изотропном давлении сдвиговой волны p_rad = E / 3 -/
def laueEnthalpyRatio (E : ℝ) : ℝ := (E + E / 3) / E

theorem laue_enthalpy_is_four_thirds (E : ℝ) (hE : E ≠ 0) :
    laueEnthalpyRatio E = 4 / 3 := by
  dsimp [laueEnthalpyRatio]
  field_simp [hE]
  norm_num

/-- [КЛАСС I] Точные границы разложения энтальпийного фактора кванта Намбу (1 - (4/3)α²)⁻¹
    для всех физических α ∈ [0, 1/10]:
      1 + (4/3)α² ≤ (1 - (4/3)α²)⁻¹ ≤ 1 + (4/3)α² + 2α⁴ -/
theorem nambu_laue_enthalpy_shift_bounds (α : ℝ) (hα0 : 0 ≤ α) (hα1 : α ≤ 1 / 10) :
    1 + (4 / 3 : ℝ) * α ^ 2 ≤ 1 / (1 - (4 / 3 : ℝ) * α ^ 2) ∧
    1 / (1 - (4 / 3 : ℝ) * α ^ 2) ≤ 1 + (4 / 3 : ℝ) * α ^ 2 + 2 * α ^ 4 := by
  set u : ℝ := (4 / 3 : ℝ) * α ^ 2
  have hu0 : 0 ≤ u := by dsimp [u]; positivity
  have hα_sq : α ^ 2 ≤ 1 / 100 := by nlinarith
  have hu_ub : u ≤ 4 / 300 := by dsimp [u]; linarith
  have h_den : 0 < 1 - u := by linarith
  constructor
  · rw [le_div_iff₀ h_den]; nlinarith [sq_nonneg u]
  · rw [div_le_iff₀ h_den]
    have h_diff : (1 + u + 2 * α ^ 4) * (1 - u) - 1 =
        α ^ 4 * (2 * (1 - u) - 16 / 9) := by
      dsimp [u]; ring
    have h_pos_fac : 0 ≤ 2 * (1 - u) - 16 / 9 := by linarith
    have h_a4 : 0 ≤ α ^ 4 := pow_nonneg hα0 4
    have h_prod : 0 ≤ α ^ 4 * (2 * (1 - u) - 16 / 9) := mul_nonneg h_a4 h_pos_fac
    linarith

theorem nambu_quantum_bounds (Mp α : ℝ) (hMp : 0 < Mp) (hα0 : 0 ≤ α) (hα1 : α ≤ 1 / 10) :
    (5 / 67 : ℝ) * Mp * (1 + (4 / 3 : ℝ) * α ^ 2) ≤ nambuQuantum Mp α ∧
    nambuQuantum Mp α ≤ (5 / 67 : ℝ) * Mp * (1 + (4 / 3 : ℝ) * α ^ 2 + 2 * α ^ 4) := by
  have hb := nambu_laue_enthalpy_shift_bounds α hα0 hα1
  have hc : 0 < (5 / 67 : ℝ) * Mp := by positivity
  have h_eq : nambuQuantum Mp α = (5 / 67 : ℝ) * Mp * (1 / (1 - (4 / 3 : ℝ) * α ^ 2)) := by
    dsimp [nambuQuantum]; ring
  rw [h_eq]
  exact ⟨mul_le_mul_of_nonneg_left hb.1 (le_of_lt hc),
         mul_le_mul_of_nonneg_left hb.2 (le_of_lt hc)⟩

/-- [КЛАСС II] Происхождение мезонных гармоник (2, 7, 11) из инвариантов трилистника:
    - π (псевдоскалярный диполь): N_rev = 2;
    - K (странный диполь): p + q + N_rev = 7;
    - ρ (векторная мода с вычетом спинорной связи): (p² + q²) - N_rev = 11. -/
theorem meson_harmonics_from_trefoil_topology :
    pion_mode = spinor_rev ∧
    kaon_mode = antinodes_p + windings_q + spinor_rev ∧
    rho_mode = (antinodes_p ^ 2 + windings_q ^ 2) - spinor_rev := by
  dsimp [pion_mode, kaon_mode, rho_mode, antinodes_p, windings_q, spinor_rev]
  decide

theorem meson_mass_hierarchy (Mp α : ℝ) (hMp : 0 < Mp) (hα : |α| ≤ 1 / 10) :
    0 < pionMass Mp α ∧ pionMass Mp α < kaonMass Mp α ∧ kaonMass Mp α < rhoMass Mp α := by
  have hα_sq : α ^ 2 ≤ 1 / 100 := by
    have h_abs := abs_le.mp hα
    nlinarith
  have hE0 : 0 < nambuQuantum Mp α := by
    dsimp [nambuQuantum]
    exact div_pos (by positivity) (by linarith)
  dsimp [pionMass, kaonMass, rhoMass, pion_mode, kaon_mode, rho_mode]
  refine ⟨by linarith, by linarith, by linarith⟩

-- ============================================================================
-- 4. Закрытие Пунктов 14 и 15 (вириальный вывод E₀ и единственность α_s = 2/17)
-- ============================================================================

/-- [КЛАСС I + КЛАСС II] Вывод кванта Намбу E₀ как единственного решения
    уравнения самосогласованного вириального равновесия трилистника:
      I(3,2) · E₀ · (1 - (w / E) α²) = M_p,
    где I(3,2) = 67/5 (L00), а w/E = 1 + 1/3 = 4/3 — энтальпия Лауэ. -/
theorem nambu_quantum_unique_virial_solution (Mp α E₀ : ℝ) (hα : α ^ 2 < 3 / 4) :
    Tev.L00.TrefoilVariational.knotEnergy 3 2 * E₀ *
      (1 - laueEnthalpyRatio 1 * α ^ 2) = Mp ↔
    E₀ = nambuQuantum Mp α := by
  have h_tref : Tev.L00.TrefoilVariational.knotEnergy 3 2 = (67 / 5 : ℝ) := by
    rw [Tev.L00.TrefoilVariational.trefoil_energy]; norm_num
  have h_laue : laueEnthalpyRatio 1 = (4 / 3 : ℝ) :=
    laue_enthalpy_is_four_thirds 1 one_ne_zero
  have h3_ne : 3 - 4 * α ^ 2 ≠ 0 := by linarith
  have h_den_eq : 1 - (4 / 3 : ℝ) * α ^ 2 = (3 - 4 * α ^ 2) / 3 := by ring
  rw [h_tref, h_laue, h_den_eq]
  dsimp [nambuQuantum]
  rw [h_den_eq]
  constructor
  · intro h
    rw [← h]
    field_simp [h3_ne]
  · intro h
    rw [h]
    field_simp [h3_ne]

/-- [КЛАСС I + КЛАСС II] Однозначный отбор числителя 2 в α_s^(0) = 2/17:
    среди структурных рангов r ∈ {1, 2, 3, 4, 5} в пространстве (13 + 4)
    одновременные условия спинорной полноты (spinor_rev ≤ r),
    ортогональности меридиану ЭМ-проектора (r ≠ antinodes_p) и
    иерархии ниже слабого угла на масштабе M_Z (r/17 < 3/13)
    выделяют ТОЛЬКО r = windings_q = 2, откуда α_s^(0) = 2/17 -/
theorem strong_numerator_uniquely_selected :
    (∀ r ∈ ({1, 2, 3, 4, 5} : Finset ℕ),
      (spinor_rev ≤ r ∧ r ≠ antinodes_p ∧
       (r : ℚ) / (strongBaseDim : ℚ) < (antinodes_p : ℚ) / 13) ↔
      r = windings_q) ∧
    (windings_q : ℚ) / (strongBaseDim : ℚ) = alpha_s_tree := by
  rw [strong_base_is_17, alpha_s_tree_exact]
  dsimp [spinor_rev, antinodes_p, windings_q]
  constructor
  · intro r hr
    fin_cases hr <;> norm_num
  · norm_num

end

end Tev.L04.MesonNambuStrongCKM
