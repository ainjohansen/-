import Mathlib
import tev.L00_Basis.DeviatorAlgebra
import tev.L00_Basis.RealAnalysisBounds
import tev.L02_Topology_Quantum.CliffordTorus
import tev.L03_Leptons_Neutrinos.KoideUniversal

/-!
# СЛОЙ L03: НЕЙТРИННЫЙ СЕКТОР — 8/15, θ₁₃, ЗАПРЕТ 0ν2β И АНАЛИТИЧЕСКАЯ ИЕРАРХИЯ
Объединяет `TevNeutrino`, оператор редукции из `TevRefinements` и полный
тригонометрический вывод нормальной иерархии из `TevDimensionlessCore` (без заглушек).
-/

set_option linter.style.openClassical false
set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L03.NeutrinoSector

noncomputable section

open scoped BigOperators
open Classical
open Tev.L00 DeviatorAlgebra RealAnalysisBounds
open Tev.L03 KoideUniversal

-- ============================================================================
-- 1. Редукция девиатора 5 → 3, Q_ν = 8/15 и оператор C₂^(A1) = 9/10
-- ============================================================================

def dim_space : ℕ := 3
def dim_frenet_1D (d : ℕ) : ℕ := d

def amplitude_sq_1D (d : ℕ) : ℚ := 2 * (dim_frenet_1D d : ℚ) / (dim_deviator d : ℚ)
theorem amplitude_sq_exact : amplitude_sq_1D dim_space = 6 / 5 := by
  dsimp [amplitude_sq_1D, dim_frenet_1D, dim_space]
  rw [DeviatorAlgebra.deviator_dim_is_five]
  norm_num

def koide_formula (A_sq : ℚ) : ℚ := (1 + A_sq / 2) / 3
theorem koide_neutrino_derived : koide_formula (amplitude_sq_1D dim_space) = 8 / 15 := by
  rw [amplitude_sq_exact]; dsimp [koide_formula]; norm_num

def N_3D_q : ℚ := 5
def N_1D_q : ℚ := 3
def reduction_projector : ℚ := N_1D_q / N_3D_q
def A_1D_sq : ℚ := 2 * reduction_projector
def C1_bulk_stokes : ℚ := 3 / 2
def C2_A1_candidate : ℚ := C1_bulk_stokes * reduction_projector

theorem neutrino_same_reduction_operator :
    C2_A1_candidate = (1 / 2 : ℚ) * C1_bulk_stokes * A_1D_sq := by
  norm_num [C2_A1_candidate, A_1D_sq, C1_bulk_stokes, reduction_projector, N_1D_q, N_3D_q]

-- ============================================================================
-- 2. Реакторный угол θ₁₃ и топологический запрет майорановской массы 0ν2β
-- ============================================================================

def reactorAngleSin2 : ℝ := (1 - Real.sqrt (11 / 12)) / 2

theorem reactor_angle_double_angle_identity :
    4 * reactorAngleSin2 * (1 - reactorAngleSin2) = 1 / 12 := by
  dsimp [reactorAngleSin2]
  have h_sq : (Real.sqrt (11 / 12)) ^ 2 = 11 / 12 := Real.sq_sqrt (by norm_num)
  calc 4 * ((1 - Real.sqrt (11 / 12)) / 2) * (1 - (1 - Real.sqrt (11 / 12)) / 2)
      = 1 - (Real.sqrt (11 / 12)) ^ 2 := by ring
    _ = 1 - 11 / 12 := by rw [h_sq]
    _ = 1 / 12 := by norm_num

theorem reactor_angle_pos : 0 < reactorAngleSin2 := by
  dsimp [reactorAngleSin2]
  have h_lt : Real.sqrt (11 / 12) < 1 := by
    rw [← Real.sqrt_one]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
  linarith

theorem reactor_angle_upper_bound : reactorAngleSin2 < 1 / 20 := by
  dsimp [reactorAngleSin2]
  have h_gt : (9 / 10 : ℝ) < Real.sqrt (11 / 12) := by
    have h_sq_lt : ((9 : ℝ) / 10) ^ 2 < 11 / 12 := by norm_num
    have h_sqrt := Real.sqrt_lt_sqrt (by norm_num : (0 : ℝ) ≤ (9 / 10) ^ 2) h_sq_lt
    rwa [Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 9 / 10)] at h_sqrt
  linarith

structure VortexCirculation where quantum : ℤ
def neutrinoFilament : VortexCirculation := ⟨1⟩
def antineutrinoFilament : VortexCirculation := ⟨-1⟩
def doubleBetaCirculationJump (w1 w2 : VortexCirculation) : ℤ := w1.quantum - w2.quantum

theorem majorana_transition_has_circulation_jump :
    doubleBetaCirculationJump neutrinoFilament antineutrinoFilament ≠ 0 := by
  dsimp [doubleBetaCirculationJump, neutrinoFilament, antineutrinoFilament]; decide

/-- Сохранение топологической циркуляции при пересоединении нити:
суммарная циркуляция входа равна суммарной циркуляции выхода. -/
def CirculationConserved (w_in w_out : VortexCirculation) : Prop :=
  w_in.quantum = w_out.quantum

/-- Закон сохранения циркуляции запрещает 0ν2β: переход ν → ν̄ меняет
циркуляцию на 2, а без источника циркуляции она сохраняется. -/
theorem majorana_decay_forbidden_by_conservation :
    ¬ CirculationConserved neutrinoFilament antineutrinoFilament := by
  intro h
  apply majorana_transition_has_circulation_jump
  dsimp [CirculationConserved] at h
  dsimp [doubleBetaCirculationJump]
  rw [h]
  ring

def effectiveMajoranaMass (transition_allowed : Prop) : ℝ :=
  if transition_allowed then 1 else 0

/-- Эффективная майорановская масса зануляется как следствие закона
сохранения циркуляции (`majorana_decay_forbidden_by_conservation`), а не
подстановкой константы. -/
theorem majorana_mass_identically_zero :
    effectiveMajoranaMass
      (doubleBetaCirculationJump neutrinoFilament antineutrinoFilament = 0) = 0 := by
  dsimp [effectiveMajoranaMass]
  have h : ¬ (doubleBetaCirculationJump neutrinoFilament antineutrinoFilament = 0) :=
    majorana_transition_has_circulation_jump
  simp only [h, ite_false]

-- ============================================================================
-- 3. Масштаб M_ν и аналитический тригонометрический вывод нормальной иерархии
-- ============================================================================

def neutrinoMassScale (Mp α : ℝ) : ℝ :=
  (2 * (α ^ 5) * (Mp / 3)) / (1 + 1 / (6 * Real.pi))

theorem neutrino_mass_scale_pos (Mp α : ℝ) (hMp : 0 < Mp) (hα : 0 < α) :
    0 < neutrinoMassScale Mp α := by
  dsimp [neutrinoMassScale]
  exact div_pos (by positivity) (by have := Real.pi_pos; positivity)

def neutrinoLodeDelta (α : ℝ) : ℝ :=
  (2 / 3 : ℝ) + (3 / 2 : ℝ) * (α / Real.pi) + (9 / 10 : ℝ) * (α / Real.pi) ^ 2

def neutrinoLodeAngle (α : ℝ) : ℝ := Real.pi - neutrinoLodeDelta α

def neutrinoMassScaleOverMp (α : ℝ) : ℝ :=
  ((2 : ℝ) * α ^ 5 / 3) / (1 + 1 / (6 * Real.pi))

def neutrinoMassOverMp (α : ℝ) (k : Fin 3) : ℝ :=
  neutrinoMassScaleOverMp α *
    (1 + Real.sqrt (6 / 5 : ℝ) * Real.cos (neutrinoLodeAngle α + 2 * Real.pi * (k.val : ℝ) / 3)) ^ 2

private lemma neutrino_r_bounds (α : ℝ) (hα_pos : 0 < α) (hα_lt : α < 1 / 100) :
    let r := fun k : Fin 3 =>
      1 + Real.sqrt (6 / 5 : ℝ) * Real.cos (neutrinoLodeAngle α + 2 * Real.pi * (k.val : ℝ) / 3)
    (0 < r 0 ∧ r 0 < 23 / 100) ∧
    (9 / 20 < r 1 ∧ r 1 < 1) ∧
    (194 / 100 < r 2) := by
  intro r
  have hpi_gt : (3 : ℝ) < Real.pi := Real.pi_gt_three
  have hpi_lt : Real.pi < (324 / 100 : ℝ) := pi_lt_324
  have hx1 : 0 < α / Real.pi := div_pos hα_pos Real.pi_pos
  have hx2 : α / Real.pi < 1 / 300 := by
    have h1 : α / Real.pi < α / 3 := div_lt_div_of_pos_left hα_pos (by norm_num) hpi_gt
    linarith
  let δ := neutrinoLodeDelta α
  have h_ang_def : neutrinoLodeAngle α = Real.pi - δ := rfl
  have hx_sq : (α / Real.pi) ^ 2 < 1 / 90000 := by nlinarith
  have hδ_lo : Real.pi / 6 < δ := by
    dsimp [δ, neutrinoLodeDelta]; have hsq0 : 0 ≤ (α / Real.pi) ^ 2 := sq_nonneg _; linarith
  have hδ_hi : δ < Real.pi / 4 := by dsimp [δ, neutrinoLodeDelta]; linarith
  have hc0_eq : Real.cos (neutrinoLodeAngle α + 2 * Real.pi * (0 : ℝ) / 3) = - Real.cos δ := by
    rw [h_ang_def, show Real.pi - δ + 2 * Real.pi * (0 : ℝ) / 3 = Real.pi - δ by ring, Real.cos_pi_sub]
  have hc1_eq : Real.cos (neutrinoLodeAngle α + 2 * Real.pi * (1 : ℝ) / 3) =
      Real.cos (Real.pi / 3 + δ) := by
    rw [h_ang_def]
    have ha : Real.pi - δ + 2 * Real.pi * (1 : ℝ) / 3 =
        Real.pi + (Real.pi - (Real.pi / 3 + δ)) := by ring
    rw [ha, Real.cos_add, Real.cos_pi, Real.sin_pi, Real.cos_pi_sub]; ring
  have hc2_eq : Real.cos (neutrinoLodeAngle α + 2 * Real.pi * (2 : ℝ) / 3) =
      Real.cos (Real.pi / 3 - δ) := by
    rw [h_ang_def]
    have ha : Real.pi - δ + 2 * Real.pi * (2 : ℝ) / 3 =
        Real.pi + (Real.pi + (Real.pi / 3 - δ)) := by ring
    rw [ha, Real.cos_add, Real.cos_pi, Real.sin_pi, Real.cos_add, Real.cos_pi, Real.sin_pi]; ring
  have h_cosδ_hi : Real.cos δ < Real.sqrt 3 / 2 := by
    rw [← Real.cos_pi_div_six]
    exact Real.cos_lt_cos_of_nonneg_of_le_pi (by linarith) (by linarith) hδ_lo
  have h_cosδ_lo : Real.sqrt 2 / 2 < Real.cos δ := by
    rw [← Real.cos_pi_div_four]
    exact Real.cos_lt_cos_of_nonneg_of_le_pi (by linarith) (by linarith) hδ_hi
  have h_c1_lo : - (1 / 2 : ℝ) < Real.cos (Real.pi / 3 + δ) := by
    rw [← cos_two_pi_div_three]
    exact Real.cos_lt_cos_of_nonneg_of_le_pi (by linarith) (by linarith) (by linarith)
  have h_c1_hi : Real.cos (Real.pi / 3 + δ) < 0 := by
    rw [← Real.cos_pi_div_two]
    exact Real.cos_lt_cos_of_nonneg_of_le_pi (by linarith) (by linarith) (by linarith)
  have h_c2_lo : Real.sqrt 3 / 2 < Real.cos (Real.pi / 3 - δ) := by
    rw [← Real.cos_pi_div_six]
    exact Real.cos_lt_cos_of_nonneg_of_le_pi (by linarith) (by linarith) (by linarith)
  have h_m1 : Real.sqrt (6 / 5 : ℝ) * (Real.sqrt 3 / 2) = Real.sqrt (9 / 10 : ℝ) := by
    have h_sq : (Real.sqrt (6 / 5 : ℝ) * (Real.sqrt 3 / 2)) ^ 2 = (9 / 10 : ℝ) := by
      rw [mul_pow, div_pow, Real.sq_sqrt (by norm_num), Real.sq_sqrt (by norm_num)]; norm_num
    calc Real.sqrt (6 / 5 : ℝ) * (Real.sqrt 3 / 2)
        = Real.sqrt ((Real.sqrt (6 / 5 : ℝ) * (Real.sqrt 3 / 2)) ^ 2) := (Real.sqrt_sq (by positivity)).symm
      _ = Real.sqrt (9 / 10 : ℝ) := by rw [h_sq]
  have h_m2 : Real.sqrt (6 / 5 : ℝ) * (Real.sqrt 2 / 2) = Real.sqrt (3 / 5 : ℝ) := by
    have h_sq : (Real.sqrt (6 / 5 : ℝ) * (Real.sqrt 2 / 2)) ^ 2 = (3 / 5 : ℝ) := by
      rw [mul_pow, div_pow, Real.sq_sqrt (by norm_num), Real.sq_sqrt (by norm_num)]; norm_num
    calc Real.sqrt (6 / 5 : ℝ) * (Real.sqrt 2 / 2)
        = Real.sqrt ((Real.sqrt (6 / 5 : ℝ) * (Real.sqrt 2 / 2)) ^ 2) := (Real.sqrt_sq (by positivity)).symm
      _ = Real.sqrt (3 / 5 : ℝ) := by rw [h_sq]
  have h_910_lt : Real.sqrt (9 / 10 : ℝ) < 1 := by
    rw [← Real.sqrt_one]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
  have h_910_gt : (94 / 100 : ℝ) < Real.sqrt (9 / 10 : ℝ) := by
    rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 94 / 100)]; exact Real.sqrt_lt_sqrt (by positivity) (by norm_num)
  have h_35_gt : (77 / 100 : ℝ) < Real.sqrt (3 / 5 : ℝ) := by
    rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 77 / 100)]; exact Real.sqrt_lt_sqrt (by positivity) (by norm_num)
  have h_65_lt : Real.sqrt (6 / 5 : ℝ) < 11 / 10 := by
    rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 11 / 10)]; exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
  have h_65_pos : 0 < Real.sqrt (6 / 5 : ℝ) := Real.sqrt_pos.mpr (by norm_num)
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_⟩
  · have h_bound : 0 < 1 + Real.sqrt (6 / 5 : ℝ) *
        Real.cos (neutrinoLodeAngle α + 2 * Real.pi * (0 : ℝ) / 3) := by
      rw [hc0_eq]; have h_lt := mul_lt_mul_of_pos_left h_cosδ_hi h_65_pos; linarith [h_m1, h_910_lt]
    simpa [r] using h_bound
  · have h_bound : 1 + Real.sqrt (6 / 5 : ℝ) *
        Real.cos (neutrinoLodeAngle α + 2 * Real.pi * (0 : ℝ) / 3) < 23 / 100 := by
      rw [hc0_eq]; have h_gt := mul_lt_mul_of_pos_left h_cosδ_lo h_65_pos; linarith [h_m2, h_35_gt]
    simpa [r] using h_bound
  · have h_bound : 9 / 20 < 1 + Real.sqrt (6 / 5 : ℝ) *
        Real.cos (neutrinoLodeAngle α + 2 * Real.pi * (1 : ℝ) / 3) := by
      rw [hc1_eq]; have h_gt1 := mul_lt_mul_of_pos_left h_c1_lo h_65_pos; linarith [h_65_lt]
    simpa [r] using h_bound
  · have h_bound : 1 + Real.sqrt (6 / 5 : ℝ) *
        Real.cos (neutrinoLodeAngle α + 2 * Real.pi * (1 : ℝ) / 3) < 1 := by
      rw [hc1_eq]; have h_neg := mul_neg_of_pos_of_neg h_65_pos h_c1_hi; linarith
    simpa [r] using h_bound
  · have h_bound : 194 / 100 < 1 + Real.sqrt (6 / 5 : ℝ) *
        Real.cos (neutrinoLodeAngle α + 2 * Real.pi * (2 : ℝ) / 3) := by
      rw [hc2_eq]; have h_gt := mul_lt_mul_of_pos_left h_c2_lo h_65_pos; linarith [h_m1, h_910_gt]
    simpa [r] using h_bound

theorem neutrino_normal_hierarchy_analytic (α : ℝ) (hα_pos : 0 < α) (hα_lt : α < 1 / 100) :
    0 < neutrinoMassOverMp α 0 ∧
    neutrinoMassOverMp α 0 < neutrinoMassOverMp α 1 ∧
    neutrinoMassOverMp α 1 < neutrinoMassOverMp α 2 ∧
    49 * neutrinoMassOverMp α 0 < neutrinoMassOverMp α 2 := by
  have hb := neutrino_r_bounds α hα_pos hα_lt
  dsimp at hb
  rcases hb with ⟨⟨hr0_pos, hr0_ub⟩, ⟨hr1_lo, hr1_ub⟩, hr2_lo⟩
  let r0 := 1 + Real.sqrt (6 / 5 : ℝ) * Real.cos (neutrinoLodeAngle α + 2 * Real.pi * (((0 : Fin 3).val : ℝ)) / 3)
  let r1 := 1 + Real.sqrt (6 / 5 : ℝ) * Real.cos (neutrinoLodeAngle α + 2 * Real.pi * (((1 : Fin 3).val : ℝ)) / 3)
  let r2 := 1 + Real.sqrt (6 / 5 : ℝ) * Real.cos (neutrinoLodeAngle α + 2 * Real.pi * (((2 : Fin 3).val : ℝ)) / 3)
  have hM_pos : 0 < neutrinoMassScaleOverMp α := by
    dsimp [neutrinoMassScaleOverMp]
    exact div_pos (by have := pow_pos hα_pos 5; positivity) (by have := Real.pi_pos; positivity)
  have hr0_pos' : 0 < r0 := by simpa [r0] using hr0_pos
  have hr0_ub' : r0 < 23 / 100 := by simpa [r0] using hr0_ub
  have hr1_lo' : 9 / 20 < r1 := by simpa [r1] using hr1_lo
  have hr1_ub' : r1 < 1 := by simpa [r1] using hr1_ub
  have hr2_lo' : 194 / 100 < r2 := by simpa [r2] using hr2_lo
  have hsq_01 : r0 ^ 2 < r1 ^ 2 := by nlinarith [hr0_pos', hr0_ub', hr1_lo']
  have hsq_12 : r1 ^ 2 < r2 ^ 2 := by nlinarith [hr1_lo', hr1_ub', hr2_lo']
  have hsq_gap : 49 * r0 ^ 2 < r2 ^ 2 := by nlinarith [hr0_pos', hr0_ub', hr2_lo']
  dsimp [neutrinoMassOverMp]
  refine ⟨mul_pos hM_pos (sq_pos_of_pos hr0_pos'),
          mul_lt_mul_of_pos_left hsq_01 hM_pos,
          mul_lt_mul_of_pos_left hsq_12 hM_pos,
          ?_⟩
  calc 49 * (neutrinoMassScaleOverMp α * r0 ^ 2)
      = neutrinoMassScaleOverMp α * (49 * r0 ^ 2) := by ring
    _ < neutrinoMassScaleOverMp α * r2 ^ 2 := mul_lt_mul_of_pos_left hsq_gap hM_pos

theorem neutrino_sum_and_koide_exact (α : ℝ) (hα_pos : 0 < α) (hα_lt : α < 1 / 100) :
    (∑ k : Fin 3, neutrinoMassOverMp α k) / neutrinoMassScaleOverMp α = 24 / 5 ∧
    (∑ k : Fin 3, neutrinoMassOverMp α k) /
      (∑ k : Fin 3, Real.sqrt (neutrinoMassOverMp α k)) ^ 2 = 8 / 15 := by
  have hM_pos : 0 < neutrinoMassScaleOverMp α := by
    dsimp [neutrinoMassScaleOverMp]
    exact div_pos (by have := pow_pos hα_pos 5; positivity) (by have := Real.pi_pos; positivity)
  have hM_ne : neutrinoMassScaleOverMp α ≠ 0 := ne_of_gt hM_pos
  have hb := neutrino_r_bounds α hα_pos hα_lt
  dsimp at hb
  rcases hb with ⟨⟨hr0_pos, _⟩, ⟨hr1_lo, _⟩, hr2_lo⟩
  let c : Fin 3 → ℝ := fun k => Real.cos (neutrinoLodeAngle α + 2 * Real.pi * (k.val : ℝ) / 3)
  have h_r_pos : ∀ k : Fin 3, 0 < 1 + Real.sqrt (6 / 5 : ℝ) * c k := by
    intro k; fin_cases k
    · exact hr0_pos
    · exact lt_trans (by norm_num) hr1_lo
    · exact lt_trans (by norm_num) hr2_lo
  constructor
  · have h_sum0 := three_phase_cos_sum_universal (neutrinoLodeAngle α)
    have h_sumsq := three_phase_cos_sq_sum_universal (neutrinoLodeAngle α)
    rw [Fin.sum_univ_three] at h_sum0 h_sumsq
    rw [Fin.sum_univ_three]
    dsimp [neutrinoMassOverMp]
    have h_sq65 : (Real.sqrt (6 / 5 : ℝ)) ^ 2 = 6 / 5 := Real.sq_sqrt (by norm_num)
    have h_br :
        (1 + Real.sqrt (6 / 5 : ℝ) * c 0) ^ 2 +
        (1 + Real.sqrt (6 / 5 : ℝ) * c 1) ^ 2 +
        (1 + Real.sqrt (6 / 5 : ℝ) * c 2) ^ 2 = 24 / 5 := by
      calc (1 + Real.sqrt (6 / 5 : ℝ) * c 0) ^ 2 +
           (1 + Real.sqrt (6 / 5 : ℝ) * c 1) ^ 2 +
           (1 + Real.sqrt (6 / 5 : ℝ) * c 2) ^ 2
          = 3 + 2 * Real.sqrt (6 / 5 : ℝ) * (c 0 + c 1 + c 2) +
              (Real.sqrt (6 / 5 : ℝ)) ^ 2 * (c 0 ^ 2 + c 1 ^ 2 + c 2 ^ 2) := by ring
        _ = 3 + 2 * Real.sqrt (6 / 5 : ℝ) * 0 + (6 / 5 : ℝ) * (3 / 2) := by
              rw [h_sum0, h_sumsq, h_sq65]
        _ = 24 / 5 := by ring
    change (neutrinoMassScaleOverMp α * (1 + Real.sqrt (6 / 5 : ℝ) * c 0) ^ 2 +
            neutrinoMassScaleOverMp α * (1 + Real.sqrt (6 / 5 : ℝ) * c 1) ^ 2 +
            neutrinoMassScaleOverMp α * (1 + Real.sqrt (6 / 5 : ℝ) * c 2) ^ 2) /
           neutrinoMassScaleOverMp α = 24 / 5
    rw [← mul_add, ← mul_add, h_br, mul_div_cancel_left₀ _ hM_ne]
  · let μ := Real.sqrt (neutrinoMassScaleOverMp α)
    have hμ_pos : 0 < μ := Real.sqrt_pos.mpr hM_pos
    have hμ_ne : μ ≠ 0 := ne_of_gt hμ_pos
    have hμ_sq : μ ^ 2 = neutrinoMassScaleOverMp α := Real.sq_sqrt (le_of_lt hM_pos)
    let r : Fin 3 → ℝ := fun k => μ * (1 + Real.sqrt (6 / 5 : ℝ) * c k)
    have h_eq1 : (∑ k : Fin 3, neutrinoMassOverMp α k) = ∑ k : Fin 3, (r k) ^ 2 := by
      refine Finset.sum_congr rfl ?_
      intro k _; dsimp [neutrinoMassOverMp, r, c]; rw [mul_pow, hμ_sq]
    have h_eq2 : (∑ k : Fin 3, Real.sqrt (neutrinoMassOverMp α k)) = ∑ k : Fin 3, r k := by
      refine Finset.sum_congr rfl ?_
      intro k _; dsimp [neutrinoMassOverMp, r, c, μ]
      rw [Real.sqrt_mul (le_of_lt hM_pos), Real.sqrt_sq (le_of_lt (h_r_pos k))]
    rw [h_eq1, h_eq2]
    exact koide_neutrino_8_div_15_universal μ (neutrinoLodeAngle α) hμ_ne

-- ============================================================================
-- 4. [КЛАСС I] Полный 2D-интеграл по сфере S² для редукции девиатора 5 → 3
--    (настоящий вывод дробей 1/15, 1/5, 4/5 и Q_ν = 8/15)
-- ============================================================================

private lemma integral_const_two_pi (c : ℝ) :
    ∫ _φ in (0 : ℝ)..(2 * Real.pi), c = c * (2 * Real.pi) := by
  rw [intervalIntegral.integral_const, smul_eq_mul]
  ring

private lemma integral_cos_sq_two_pi :
    ∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.cos φ) ^ 2 = Real.pi := by
  have h_deriv : ∀ φ ∈ Set.uIcc (0 : ℝ) (2 * Real.pi),
      HasDerivAt (fun x : ℝ => x / 2 + Real.sin (2 * x) / 4) ((Real.cos φ) ^ 2) φ := by
    intro φ _
    have h1 : HasDerivAt (fun x : ℝ => x / 2) (1 / 2 : ℝ) φ := (hasDerivAt_id φ).div_const 2
    have h_arg : HasDerivAt (fun x : ℝ => 2 * x) 2 φ := by
      have h := (hasDerivAt_id φ).const_mul 2; rw [mul_one] at h; exact h
    have h2 : HasDerivAt (fun x : ℝ => Real.sin (2 * x) / 4) (Real.cos (2 * φ) * 2 / 4) φ :=
      ((Real.hasDerivAt_sin (2 * φ)).comp φ h_arg).div_const 4
    have h_sum := h1.add h2
    have h_cos2 : Real.cos (2 * φ) = (Real.cos φ) ^ 2 - (Real.sin φ) ^ 2 := by
      rw [show 2 * φ = φ + φ by ring, Real.cos_add]; ring
    have h_sc := Real.cos_sq_add_sin_sq φ
    have h_eq : (1 / 2 : ℝ) + Real.cos (2 * φ) * 2 / 4 = (Real.cos φ) ^ 2 := by
      rw [h_cos2]; linarith
    rw [h_eq] at h_sum; exact h_sum
  have h_cont : ContinuousOn (fun φ : ℝ => (Real.cos φ) ^ 2) (Set.uIcc 0 (2 * Real.pi)) :=
    (Real.continuous_cos.pow 2).continuousOn
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv h_cont.intervalIntegrable]
  have h_sin4 : Real.sin (2 * (2 * Real.pi)) = 0 := by
    rw [show 2 * (2 * Real.pi) = ((4 : ℕ) : ℝ) * Real.pi by norm_num; ring]
    exact Real.sin_nat_mul_pi 4
  rw [h_sin4, mul_zero, Real.sin_zero]; ring

private lemma integral_sin_sq_two_pi :
    ∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.sin φ) ^ 2 = Real.pi := by
  have h_rew : (fun φ : ℝ => (Real.sin φ) ^ 2) = fun φ => 1 - (Real.cos φ) ^ 2 := by
    ext φ; linarith [Real.cos_sq_add_sin_sq φ]
  have hc1 : IntervalIntegrable (fun _ : ℝ => (1 : ℝ)) MeasureTheory.volume 0 (2 * Real.pi) :=
    continuousOn_const.intervalIntegrable
  have hc2 : IntervalIntegrable (fun φ : ℝ => (Real.cos φ) ^ 2) MeasureTheory.volume 0 (2 * Real.pi) :=
    (Real.continuous_cos.pow 2).continuousOn.intervalIntegrable
  rw [h_rew, intervalIntegral.integral_sub hc1 hc2, integral_const_two_pi, integral_cos_sq_two_pi]
  ring

private lemma integral_cos_sq_mul_sin_sq_two_pi :
    ∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.cos φ) ^ 2 * (Real.sin φ) ^ 2 = Real.pi / 4 := by
  have h_deriv : ∀ φ ∈ Set.uIcc (0 : ℝ) (2 * Real.pi),
      HasDerivAt (fun x : ℝ => x / 8 - Real.sin (4 * x) / 32)
        ((Real.cos φ) ^ 2 * (Real.sin φ) ^ 2) φ := by
    intro φ _
    have h1 : HasDerivAt (fun x : ℝ => x / 8) (1 / 8 : ℝ) φ := (hasDerivAt_id φ).div_const 8
    have h_arg : HasDerivAt (fun x : ℝ => 4 * x) 4 φ := by
      have h := (hasDerivAt_id φ).const_mul 4; rw [mul_one] at h; exact h
    have h2 : HasDerivAt (fun x : ℝ => Real.sin (4 * x) / 32) (Real.cos (4 * φ) * 4 / 32) φ :=
      ((Real.hasDerivAt_sin (4 * φ)).comp φ h_arg).div_const 32
    have h_sub := h1.sub h2
    have h_cos4 : Real.cos (4 * φ) = 1 - 8 * (Real.cos φ) ^ 2 * (Real.sin φ) ^ 2 := by
      have ha : 4 * φ = 2 * φ + 2 * φ := by ring
      have hb : 2 * φ = φ + φ := by ring
      rw [ha, Real.cos_add, hb, Real.cos_add, Real.sin_add]
      have hsc := Real.cos_sq_add_sin_sq φ
      calc (Real.cos φ * Real.cos φ - Real.sin φ * Real.sin φ) *
             (Real.cos φ * Real.cos φ - Real.sin φ * Real.sin φ) -
           (Real.sin φ * Real.cos φ + Real.cos φ * Real.sin φ) *
             (Real.sin φ * Real.cos φ + Real.cos φ * Real.sin φ)
          = ((Real.cos φ) ^ 2 + (Real.sin φ) ^ 2) ^ 2 - 8 * (Real.cos φ) ^ 2 * (Real.sin φ) ^ 2 := by ring
        _ = 1 - 8 * (Real.cos φ) ^ 2 * (Real.sin φ) ^ 2 := by rw [hsc]; ring
    have h_eq : (1 / 8 : ℝ) - Real.cos (4 * φ) * 4 / 32 = (Real.cos φ) ^ 2 * (Real.sin φ) ^ 2 := by
      rw [h_cos4]; ring
    rw [h_eq] at h_sub; exact h_sub
  have h_cont : ContinuousOn (fun φ : ℝ => (Real.cos φ) ^ 2 * (Real.sin φ) ^ 2)
      (Set.uIcc 0 (2 * Real.pi)) :=
    ((Real.continuous_cos.pow 2).mul (Real.continuous_sin.pow 2)).continuousOn
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv h_cont.intervalIntegrable]
  have h_sin8 : Real.sin (4 * (2 * Real.pi)) = 0 := by
    rw [show 4 * (2 * Real.pi) = ((8 : ℕ) : ℝ) * Real.pi by norm_num; ring]
    exact Real.sin_nat_mul_pi 8
  rw [h_sin8, mul_zero, Real.sin_zero]; ring

private lemma integral_cos_pow_four_two_pi :
    ∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.cos φ) ^ 4 = 3 * Real.pi / 4 := by
  have h_rew : (fun φ : ℝ => (Real.cos φ) ^ 4) =
      fun φ => (Real.cos φ) ^ 2 - (Real.cos φ) ^ 2 * (Real.sin φ) ^ 2 := by
    ext φ
    have hsc := Real.cos_sq_add_sin_sq φ
    calc (Real.cos φ) ^ 4 = (Real.cos φ) ^ 2 * ((Real.cos φ) ^ 2 + (Real.sin φ) ^ 2) -
          (Real.cos φ) ^ 2 * (Real.sin φ) ^ 2 := by ring
      _ = (Real.cos φ) ^ 2 * 1 - (Real.cos φ) ^ 2 * (Real.sin φ) ^ 2 := by rw [hsc]
      _ = (Real.cos φ) ^ 2 - (Real.cos φ) ^ 2 * (Real.sin φ) ^ 2 := by ring
  have hc1 : IntervalIntegrable (fun φ : ℝ => (Real.cos φ) ^ 2) MeasureTheory.volume 0 (2 * Real.pi) :=
    (Real.continuous_cos.pow 2).continuousOn.intervalIntegrable
  have hc2 : IntervalIntegrable (fun φ : ℝ => (Real.cos φ) ^ 2 * (Real.sin φ) ^ 2)
      MeasureTheory.volume 0 (2 * Real.pi) :=
    ((Real.continuous_cos.pow 2).mul (Real.continuous_sin.pow 2)).continuousOn.intervalIntegrable
  rw [h_rew, intervalIntegral.integral_sub hc1 hc2, integral_cos_sq_two_pi,
      integral_cos_sq_mul_sin_sq_two_pi]
  ring

private lemma integral_sin_pow_four_two_pi :
    ∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.sin φ) ^ 4 = 3 * Real.pi / 4 := by
  have h_rew : (fun φ : ℝ => (Real.sin φ) ^ 4) =
      fun φ => (Real.sin φ) ^ 2 - (Real.cos φ) ^ 2 * (Real.sin φ) ^ 2 := by
    ext φ
    have hsc := Real.cos_sq_add_sin_sq φ
    calc (Real.sin φ) ^ 4 = (Real.sin φ) ^ 2 * ((Real.cos φ) ^ 2 + (Real.sin φ) ^ 2) -
          (Real.cos φ) ^ 2 * (Real.sin φ) ^ 2 := by ring
      _ = (Real.sin φ) ^ 2 * 1 - (Real.cos φ) ^ 2 * (Real.sin φ) ^ 2 := by rw [hsc]
      _ = (Real.sin φ) ^ 2 - (Real.cos φ) ^ 2 * (Real.sin φ) ^ 2 := by ring
  have hc1 : IntervalIntegrable (fun φ : ℝ => (Real.sin φ) ^ 2) MeasureTheory.volume 0 (2 * Real.pi) :=
    (Real.continuous_sin.pow 2).continuousOn.intervalIntegrable
  have hc2 : IntervalIntegrable (fun φ : ℝ => (Real.cos φ) ^ 2 * (Real.sin φ) ^ 2)
      MeasureTheory.volume 0 (2 * Real.pi) :=
    ((Real.continuous_cos.pow 2).mul (Real.continuous_sin.pow 2)).continuousOn.intervalIntegrable
  rw [h_rew, intervalIntegral.integral_sub hc1 hc2, integral_sin_sq_two_pi,
      integral_cos_sq_mul_sin_sq_two_pi]
  ring

private lemma integral_sin_zero_pi :
    ∫ θ in (0 : ℝ)..Real.pi, Real.sin θ = 2 := by
  have h_deriv : ∀ θ ∈ Set.uIcc (0 : ℝ) Real.pi,
      HasDerivAt (fun x : ℝ => - Real.cos x) (Real.sin θ) θ := by
    intro θ _; have h := (Real.hasDerivAt_cos θ).neg; simp only [neg_neg] at h; exact h
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv
    Real.continuous_sin.continuousOn.intervalIntegrable, Real.cos_pi, Real.cos_zero]
  ring

private lemma integral_cos_sq_sin_zero_pi :
    ∫ θ in (0 : ℝ)..Real.pi, (Real.cos θ) ^ 2 * Real.sin θ = 2 / 3 := by
  have h_deriv : ∀ θ ∈ Set.uIcc (0 : ℝ) Real.pi,
      HasDerivAt (fun x : ℝ => - (1 / 3 : ℝ) * (Real.cos x) ^ 3) ((Real.cos θ) ^ 2 * Real.sin θ) θ := by
    intro θ _
    have h3 := ((Real.hasDerivAt_cos θ).pow 3).const_mul (- (1 / 3 : ℝ))
    have h_pow : (3 : ℕ) - 1 = 2 := rfl
    rw [h_pow] at h3; push_cast at h3
    have h_eq : - (1 / 3 : ℝ) * (3 * (Real.cos θ) ^ 2 * (- Real.sin θ)) =
        (Real.cos θ) ^ 2 * Real.sin θ := by ring
    rw [h_eq] at h3; exact h3
  have h_cont : ContinuousOn (fun θ : ℝ => (Real.cos θ) ^ 2 * Real.sin θ) (Set.uIcc 0 Real.pi) :=
    ((Real.continuous_cos.pow 2).mul Real.continuous_sin).continuousOn
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv h_cont.intervalIntegrable,
    Real.cos_pi, Real.cos_zero]
  ring

private lemma integral_cos_pow_four_sin_zero_pi :
    ∫ θ in (0 : ℝ)..Real.pi, (Real.cos θ) ^ 4 * Real.sin θ = 2 / 5 := by
  have h_deriv : ∀ θ ∈ Set.uIcc (0 : ℝ) Real.pi,
      HasDerivAt (fun x : ℝ => - (1 / 5 : ℝ) * (Real.cos x) ^ 5) ((Real.cos θ) ^ 4 * Real.sin θ) θ := by
    intro θ _
    have h5 := ((Real.hasDerivAt_cos θ).pow 5).const_mul (- (1 / 5 : ℝ))
    have h_pow : (5 : ℕ) - 1 = 4 := rfl
    rw [h_pow] at h5; push_cast at h5
    have h_eq : - (1 / 5 : ℝ) * (5 * (Real.cos θ) ^ 4 * (- Real.sin θ)) =
        (Real.cos θ) ^ 4 * Real.sin θ := by ring
    rw [h_eq] at h5; exact h5
  have h_cont : ContinuousOn (fun θ : ℝ => (Real.cos θ) ^ 4 * Real.sin θ) (Set.uIcc 0 Real.pi) :=
    ((Real.continuous_cos.pow 4).mul Real.continuous_sin).continuousOn
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h_deriv h_cont.intervalIntegrable,
    Real.cos_pi, Real.cos_zero]
  ring

private lemma integral_sin_cube_cos_sq_zero_pi :
    ∫ θ in (0 : ℝ)..Real.pi, (Real.sin θ) ^ 3 * (Real.cos θ) ^ 2 = 4 / 15 := by
  have h_rew : (fun θ : ℝ => (Real.sin θ) ^ 3 * (Real.cos θ) ^ 2) =
      fun θ => (Real.cos θ) ^ 2 * Real.sin θ - (Real.cos θ) ^ 4 * Real.sin θ := by
    ext θ
    have hsc := Real.cos_sq_add_sin_sq θ
    calc (Real.sin θ) ^ 3 * (Real.cos θ) ^ 2
        = ((Real.sin θ) ^ 2) * (Real.cos θ) ^ 2 * Real.sin θ := by ring
      _ = (1 - (Real.cos θ) ^ 2) * (Real.cos θ) ^ 2 * Real.sin θ := by
          rw [show (Real.sin θ) ^ 2 = 1 - (Real.cos θ) ^ 2 by linarith]
      _ = (Real.cos θ) ^ 2 * Real.sin θ - (Real.cos θ) ^ 4 * Real.sin θ := by ring
  have hc1 : IntervalIntegrable (fun θ : ℝ => (Real.cos θ) ^ 2 * Real.sin θ) MeasureTheory.volume 0 Real.pi :=
    ((Real.continuous_cos.pow 2).mul Real.continuous_sin).continuousOn.intervalIntegrable
  have hc2 : IntervalIntegrable (fun θ : ℝ => (Real.cos θ) ^ 4 * Real.sin θ) MeasureTheory.volume 0 Real.pi :=
    ((Real.continuous_cos.pow 4).mul Real.continuous_sin).continuousOn.intervalIntegrable
  rw [h_rew, intervalIntegral.integral_sub hc1 hc2, integral_cos_sq_sin_zero_pi,
      integral_cos_pow_four_sin_zero_pi]
  norm_num

private lemma integral_sin_pow_five_zero_pi :
    ∫ θ in (0 : ℝ)..Real.pi, (Real.sin θ) ^ 5 = 16 / 15 := by
  have h_rew : (fun θ : ℝ => (Real.sin θ) ^ 5) =
      fun θ => Real.sin θ - 2 * ((Real.cos θ) ^ 2 * Real.sin θ) + (Real.cos θ) ^ 4 * Real.sin θ := by
    ext θ
    have hsc := Real.cos_sq_add_sin_sq θ
    calc (Real.sin θ) ^ 5 = ((Real.sin θ) ^ 2) ^ 2 * Real.sin θ := by ring
      _ = (1 - (Real.cos θ) ^ 2) ^ 2 * Real.sin θ := by
          rw [show (Real.sin θ) ^ 2 = 1 - (Real.cos θ) ^ 2 by linarith]
      _ = Real.sin θ - 2 * ((Real.cos θ) ^ 2 * Real.sin θ) + (Real.cos θ) ^ 4 * Real.sin θ := by ring
  have hc0 : IntervalIntegrable Real.sin MeasureTheory.volume 0 Real.pi :=
    Real.continuous_sin.continuousOn.intervalIntegrable
  have hc1 : IntervalIntegrable (fun θ : ℝ => 2 * ((Real.cos θ) ^ 2 * Real.sin θ)) MeasureTheory.volume 0 Real.pi :=
    (continuous_const.mul ((Real.continuous_cos.pow 2).mul Real.continuous_sin)).continuousOn.intervalIntegrable
  have hc2 : IntervalIntegrable (fun θ : ℝ => (Real.cos θ) ^ 4 * Real.sin θ) MeasureTheory.volume 0 Real.pi :=
    ((Real.continuous_cos.pow 4).mul Real.continuous_sin).continuousOn.intervalIntegrable
  rw [h_rew, intervalIntegral.integral_add (hc0.sub hc1) hc2, intervalIntegral.integral_sub hc0 hc1,
      intervalIntegral.integral_const_mul, integral_sin_zero_pi, integral_cos_sq_sin_zero_pi,
      integral_cos_pow_four_sin_zero_pi]
  norm_num

/-- Продольная проекция диагонального девиатора s = diag(s₁, s₂, s₃) на единичную ось нити t(θ, φ) ∈ S² -/
def deviatorLongitudinalProj (s₁ s₂ s₃ θ φ : ℝ) : ℝ :=
  Real.sqrt (3 / 2 : ℝ) *
    (s₁ * (Real.sin θ) ^ 2 * (Real.cos φ) ^ 2 +
     s₂ * (Real.sin θ) ^ 2 * (Real.sin φ) ^ 2 +
     s₃ * (Real.cos θ) ^ 2)

/-- [КЛАСС I] Четвёртые моменты единичного вектора на сфере S²:
    ⟨t_z⁴⟩ = 1/5 и ⟨t_x² t_z²⟩ = 1/15 из явного интегрирования по (φ, θ) ∈ [0, 2π] × [0, π] -/
theorem s2_fourth_moments_exact :
    (1 / (4 * Real.pi)) * ∫ _φ in (0 : ℝ)..(2 * Real.pi),
      ∫ θ in (0 : ℝ)..Real.pi, (Real.cos θ) ^ 4 * Real.sin θ = 1 / 5 ∧
    (1 / (4 * Real.pi)) * ∫ θ in (0 : ℝ)..Real.pi,
      (∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.sin θ) ^ 2 * (Real.cos φ) ^ 2 * (Real.cos θ) ^ 2) *
        Real.sin θ = 1 / 15 := by
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  constructor
  · rw [integral_cos_pow_four_sin_zero_pi, integral_const_two_pi]
    field_simp [hpi]
    norm_num
  · have h_in : (fun θ : ℝ =>
        (∫ φ in (0 : ℝ)..(2 * Real.pi), (Real.sin θ) ^ 2 * (Real.cos φ) ^ 2 * (Real.cos θ) ^ 2) *
          Real.sin θ) =
        fun θ => Real.pi * ((Real.sin θ) ^ 3 * (Real.cos θ) ^ 2) := by
      ext θ
      have h_rew : (fun φ : ℝ => (Real.sin θ) ^ 2 * (Real.cos φ) ^ 2 * (Real.cos θ) ^ 2) =
          fun φ => ((Real.sin θ) ^ 2 * (Real.cos θ) ^ 2) * (Real.cos φ) ^ 2 := by
        ext φ; ring
      rw [h_rew, intervalIntegral.integral_const_mul, integral_cos_sq_two_pi]
      ring
    rw [h_in, intervalIntegral.integral_const_mul, integral_sin_cube_cos_sq_zero_pi]
    field_simp [hpi]

/-- [КЛАСС I + КЛАСС II] Полный вывод сферической редукции девиатора 5 → 3 для нейтрино:
    для любого бесследового девиатора s = diag(s₁, s₂, s₃) (s₁ + s₂ + s₃ = 0) с ненулевой
    нормой ‖s‖² = s₁² + s₂² + s₃² > 0 интегральное среднее квадрата продольной проекции s_∥² по сфере S²
    равно точно (1/5) ‖s‖², поперечная доля энергии нити равна (1 - 1/5) = 4/5,
    а отношение Коидэ нейтрино Q_ν = (2/3) · (4/5) = 8/15. -/
theorem neutrino_deviator_s2_reduction_exact (s₁ s₂ s₃ : ℝ)
    (h_tr : s₁ + s₂ + s₃ = 0) (h_nz : s₁ ^ 2 + s₂ ^ 2 + s₃ ^ 2 ≠ 0) :
    let avg_s_par_sq := (1 / (4 * Real.pi)) * ∫ θ in (0 : ℝ)..Real.pi,
      (∫ φ in (0 : ℝ)..(2 * Real.pi), (deviatorLongitudinalProj s₁ s₂ s₃ θ φ) ^ 2) * Real.sin θ
    let norm_sq := s₁ ^ 2 + s₂ ^ 2 + s₃ ^ 2
    avg_s_par_sq / norm_sq = 1 / 5 ∧
    (norm_sq - avg_s_par_sq) / norm_sq = 4 / 5 ∧
    (2 / 3 : ℝ) * ((norm_sq - avg_s_par_sq) / norm_sq) = 8 / 15 := by
  intro avg_s_par_sq norm_sq
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  have h_sq32 : (Real.sqrt (3 / 2 : ℝ)) ^ 2 = 3 / 2 := Real.sq_sqrt (by norm_num)
  have h_phi : ∀ θ : ℝ,
      ∫ φ in (0 : ℝ)..(2 * Real.pi), (deviatorLongitudinalProj s₁ s₂ s₃ θ φ) ^ 2 =
        (3 / 2 : ℝ) * (
          (s₁ ^ 2 * (Real.sin θ) ^ 4) * (3 * Real.pi / 4) +
          (s₂ ^ 2 * (Real.sin θ) ^ 4) * (3 * Real.pi / 4) +
          (2 * s₁ * s₂ * (Real.sin θ) ^ 4) * (Real.pi / 4) +
          (2 * s₁ * s₃ * (Real.sin θ) ^ 2 * (Real.cos θ) ^ 2) * Real.pi +
          (2 * s₂ * s₃ * (Real.sin θ) ^ 2 * (Real.cos θ) ^ 2) * Real.pi +
          (s₃ ^ 2 * (Real.cos θ) ^ 4) * (2 * Real.pi)) := by
    intro θ
    have h_exp : (fun φ : ℝ => (deviatorLongitudinalProj s₁ s₂ s₃ θ φ) ^ 2) =
        fun φ => (3 / 2 : ℝ) * (
          (s₁ ^ 2 * (Real.sin θ) ^ 4) * (Real.cos φ) ^ 4 +
          (s₂ ^ 2 * (Real.sin θ) ^ 4) * (Real.sin φ) ^ 4 +
          (2 * s₁ * s₂ * (Real.sin θ) ^ 4) * ((Real.cos φ) ^ 2 * (Real.sin φ) ^ 2) +
          (2 * s₁ * s₃ * (Real.sin θ) ^ 2 * (Real.cos θ) ^ 2) * (Real.cos φ) ^ 2 +
          (2 * s₂ * s₃ * (Real.sin θ) ^ 2 * (Real.cos θ) ^ 2) * (Real.sin φ) ^ 2 +
          (s₃ ^ 2 * (Real.cos θ) ^ 4)) := by
      ext φ; dsimp [deviatorLongitudinalProj]; rw [mul_pow, h_sq32]; ring
    have i1 : IntervalIntegrable (fun φ : ℝ => (s₁ ^ 2 * (Real.sin θ) ^ 4) * (Real.cos φ) ^ 4)
        MeasureTheory.volume 0 (2 * Real.pi) :=
      (continuous_const.mul (Real.continuous_cos.pow 4)).continuousOn.intervalIntegrable
    have i2 : IntervalIntegrable (fun φ : ℝ => (s₂ ^ 2 * (Real.sin θ) ^ 4) * (Real.sin φ) ^ 4)
        MeasureTheory.volume 0 (2 * Real.pi) :=
      (continuous_const.mul (Real.continuous_sin.pow 4)).continuousOn.intervalIntegrable
    have i3 : IntervalIntegrable
        (fun φ : ℝ => (2 * s₁ * s₂ * (Real.sin θ) ^ 4) * ((Real.cos φ) ^ 2 * (Real.sin φ) ^ 2))
        MeasureTheory.volume 0 (2 * Real.pi) :=
      (continuous_const.mul ((Real.continuous_cos.pow 2).mul (Real.continuous_sin.pow 2))).continuousOn.intervalIntegrable
    have i4 : IntervalIntegrable
        (fun φ : ℝ => (2 * s₁ * s₃ * (Real.sin θ) ^ 2 * (Real.cos θ) ^ 2) * (Real.cos φ) ^ 2)
        MeasureTheory.volume 0 (2 * Real.pi) :=
      (continuous_const.mul (Real.continuous_cos.pow 2)).continuousOn.intervalIntegrable
    have i5 : IntervalIntegrable
        (fun φ : ℝ => (2 * s₂ * s₃ * (Real.sin θ) ^ 2 * (Real.cos θ) ^ 2) * (Real.sin φ) ^ 2)
        MeasureTheory.volume 0 (2 * Real.pi) :=
      (continuous_const.mul (Real.continuous_sin.pow 2)).continuousOn.intervalIntegrable
    have i6 : IntervalIntegrable (fun _ : ℝ => s₃ ^ 2 * (Real.cos θ) ^ 4)
        MeasureTheory.volume 0 (2 * Real.pi) := continuousOn_const.intervalIntegrable
    rw [h_exp, intervalIntegral.integral_const_mul,
        intervalIntegral.integral_add ((((i1.add i2).add i3).add i4).add i5) i6,
        intervalIntegral.integral_add (((i1.add i2).add i3).add i4) i5,
        intervalIntegral.integral_add ((i1.add i2).add i3) i4,
        intervalIntegral.integral_add (i1.add i2) i3,
        intervalIntegral.integral_add i1 i2,
        intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
        intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
        intervalIntegral.integral_const_mul, integral_const_two_pi,
        integral_cos_pow_four_two_pi, integral_sin_pow_four_two_pi,
        integral_cos_sq_mul_sin_sq_two_pi, integral_cos_sq_two_pi, integral_sin_sq_two_pi]
  have h_theta_integrand :
      (fun θ : ℝ =>
        (∫ φ in (0 : ℝ)..(2 * Real.pi), (deviatorLongitudinalProj s₁ s₂ s₃ θ φ) ^ 2) * Real.sin θ) =
      fun θ => (3 / 2 : ℝ) * (
        (Real.pi / 4 * (3 * s₁ ^ 2 + 3 * s₂ ^ 2 + 2 * s₁ * s₂)) * (Real.sin θ) ^ 5 +
        (2 * Real.pi * (s₁ * s₃ + s₂ * s₃)) * ((Real.sin θ) ^ 3 * (Real.cos θ) ^ 2) +
        (2 * Real.pi * s₃ ^ 2) * ((Real.cos θ) ^ 4 * Real.sin θ)) := by
    ext θ; rw [h_phi θ]; ring
  have t1 : IntervalIntegrable
      (fun θ : ℝ => (Real.pi / 4 * (3 * s₁ ^ 2 + 3 * s₂ ^ 2 + 2 * s₁ * s₂)) * (Real.sin θ) ^ 5)
      MeasureTheory.volume 0 Real.pi :=
    (continuous_const.mul (Real.continuous_sin.pow 5)).continuousOn.intervalIntegrable
  have t2 : IntervalIntegrable
      (fun θ : ℝ => (2 * Real.pi * (s₁ * s₃ + s₂ * s₃)) * ((Real.sin θ) ^ 3 * (Real.cos θ) ^ 2))
      MeasureTheory.volume 0 Real.pi :=
    (continuous_const.mul ((Real.continuous_sin.pow 3).mul (Real.continuous_cos.pow 2))).continuousOn.intervalIntegrable
  have t3 : IntervalIntegrable
      (fun θ : ℝ => (2 * Real.pi * s₃ ^ 2) * ((Real.cos θ) ^ 4 * Real.sin θ))
      MeasureTheory.volume 0 Real.pi :=
    (continuous_const.mul ((Real.continuous_cos.pow 4).mul Real.continuous_sin)).continuousOn.intervalIntegrable
  have h_avg_eq : avg_s_par_sq = (1 / 5 : ℝ) * norm_sq := by
    dsimp [avg_s_par_sq]
    rw [h_theta_integrand, intervalIntegral.integral_const_mul,
        intervalIntegral.integral_add (t1.add t2) t3, intervalIntegral.integral_add t1 t2,
        intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
        intervalIntegral.integral_const_mul,
        integral_sin_pow_five_zero_pi, integral_sin_cube_cos_sq_zero_pi,
        integral_cos_pow_four_sin_zero_pi]
    have h_cross : 2 * (s₁ * s₂ + s₂ * s₃ + s₃ * s₁) = - (s₁ ^ 2 + s₂ ^ 2 + s₃ ^ 2) := by
      have h0 : (s₁ + s₂ + s₃) ^ 2 = 0 := by rw [h_tr]; ring
      linarith
    dsimp [norm_sq]
    have h_alg :
        (1 / (4 * Real.pi)) * ((3 / 2 : ℝ) * (
          (Real.pi / 4 * (3 * s₁ ^ 2 + 3 * s₂ ^ 2 + 2 * s₁ * s₂)) * (16 / 15) +
          (2 * Real.pi * (s₁ * s₃ + s₂ * s₃)) * (4 / 15) +
          (2 * Real.pi * s₃ ^ 2) * (2 / 5))) =
        (Real.pi / Real.pi) * ((3 / 2 : ℝ) * ((1 / 5 : ℝ) * (s₁ ^ 2 + s₂ ^ 2 + s₃ ^ 2) +
          (2 / 15 : ℝ) * (s₁ * s₂ + s₂ * s₃ + s₃ * s₁))) := by ring
    rw [h_alg, div_self hpi, one_mul]
    linarith [h_cross]
  have h_nz' : norm_sq ≠ 0 := h_nz
  rw [h_avg_eq]
  refine ⟨?_, ?_, ?_⟩
  · rw [mul_div_assoc, div_self h_nz', mul_one]
  · rw [show norm_sq - 1 / 5 * norm_sq = 4 / 5 * norm_sq by ring,
        mul_div_assoc, div_self h_nz', mul_one]
  · rw [show norm_sq - 1 / 5 * norm_sq = 4 / 5 * norm_sq by ring,
        mul_div_assoc, div_self h_nz', mul_one]
    norm_num

-- ============================================================================
-- Вывод реакторного угла θ₁₃ из 12-мерной калибровочной проекции (Пункт 13)
-- ============================================================================

/-- Размерность бесследового калибровочного пространства открытой нити на торе (p² + q²) - 1 -/
def neutrinoGaugeDim (p q : ℕ) : ℕ := (p ^ 2 + q ^ 2) - 1

theorem neutrino_gauge_dim_trefoil : neutrinoGaugeDim 3 2 = 12 := by decide

/-- [КЛАСС I + КЛАСС II] Однозначный вывод reactorAngleSin2 = (1 - √(11/12))/2:
    если глубина осцилляций sin²(2θ₁₃) = 4 s (1 - s) задаётся следом проектора
    ранга 1 на 12-мерном пространстве (p²+q²)-1 = 12 при условии доминирования ν_e (s < 1/2),
    то s однозначно равно (1 - √(11/12))/2 -/
theorem reactor_angle_uniquely_determined (s : ℝ) (hs : s < 1 / 2) :
    4 * s * (1 - s) = 1 / (neutrinoGaugeDim 3 2 : ℝ) ↔ s = reactorAngleSin2 := by
  rw [neutrino_gauge_dim_trefoil]
  have h12 : ((12 : ℕ) : ℝ) = 12 := by norm_num
  rw [h12]
  dsimp [reactorAngleSin2]
  have h_pos : 0 < 1 - 2 * s := by linarith
  have h_sq_id : 4 * s * (1 - s) = 1 / 12 ↔ (1 - 2 * s) ^ 2 = 11 / 12 := by
    have h_alg : (1 - 2 * s) ^ 2 = 1 - 4 * s * (1 - s) := by ring
    constructor
    · intro h; linarith
    · intro h; linarith
  rw [h_sq_id]
  constructor
  · intro hsq
    have h_rt := congrArg Real.sqrt hsq
    rw [Real.sqrt_sq (le_of_lt h_pos)] at h_rt
    linarith
  · intro hs_eq
    have h_12s : 1 - 2 * s = Real.sqrt (11 / 12) := by linarith
    rw [h_12s, Real.sq_sqrt (by norm_num)]

-- ============================================================================
-- 5. Запрет Майораны: усиление через закон сохранения циркуляции
-- ============================================================================

/-- Точный скачок циркуляции в 0ν2β: Δw = 1 − (−1) = 2 (смена витка на противоположный). -/
theorem double_beta_circulation_jump_eq_two :
    doubleBetaCirculationJump neutrinoFilament antineutrinoFilament = 2 := by
  decide

/-- Закон сохранения циркуляции в форме равносильности: переход разрешён тогда и
    только тогда, когда кванты циркуляции входа и выхода совпадают. -/
theorem circulation_conserved_iff_eq (w1 w2 : VortexCirculation) :
    CirculationConserved w1 w2 ↔ w1.quantum = w2.quantum := Iff.rfl

/-- Усиление запрета: для любой пары нитей с разными квантами циркуляции переход
    запрещён; пара ν/ν̄ с Δw = 2 --- частный случай. -/
theorem majorana_transition_forbidden_general (w1 w2 : VortexCirculation)
    (h : w1.quantum ≠ w2.quantum) : ¬ CirculationConserved w1 w2 := h

/-- Дираковский канал разрешён: переход ν → ν сохраняет циркуляцию, и эффективная
    масса в нём равна 1 (запрет относится именно к смене частицы на античастицу). -/
theorem dirac_mass_allowed :
    CirculationConserved neutrinoFilament neutrinoFilament ∧
    effectiveMajoranaMass (doubleBetaCirculationJump neutrinoFilament neutrinoFilament = 0) = 1 := by
  refine ⟨rfl, ?_⟩
  dsimp [effectiveMajoranaMass, doubleBetaCirculationJump, neutrinoFilament]
  norm_num

/-- Запрет не зависит от конкретной пары: при любом ненулевом скачке циркуляции
    эффективная майорановская масса равна нулю. -/
theorem majorana_mass_zero_of_nonzero_jump (w1 w2 : VortexCirculation)
    (h : doubleBetaCirculationJump w1 w2 ≠ 0) :
    effectiveMajoranaMass (doubleBetaCirculationJump w1 w2 = 0) = 0 := by
  dsimp [effectiveMajoranaMass]
  rw [ite_eq_right h]

-- ============================================================================
-- 6. Мост: масштаб M_ν через инварианты ядра (площадь S², dim девиатора, N_1D)
-- ============================================================================

/-- Точечное тождество шкалы: абсолютный масштаб равен произведению M_p на
    безразмерный коэффициент спектра `neutrinoMassScaleOverMp`. -/
theorem neutrinoMassScale_eq_Mp_mul_overMp (Mp α : ℝ) :
    neutrinoMassScale Mp α = Mp * neutrinoMassScaleOverMp α := by
  dsimp [neutrinoMassScale, neutrinoMassScaleOverMp]
  ring

/-- Площадь единичной сферы S²: `∫₀^{2π} ∫₀^{π} sin θ dθ dφ = 4π`.
    Собрана из уже доказанных интегралов `integral_sin_zero_pi` и `integral_const_two_pi`. -/
theorem s2_area_eq_four_pi :
    ∫ _φ in (0 : ℝ)..(2 * Real.pi), ∫ θ in (0 : ℝ)..Real.pi, Real.sin θ
      = 4 * Real.pi := by
  rw [integral_sin_zero_pi, integral_const_two_pi]
  ring

/-- Структурная форма масштаба M_ν через уже определённые в ядре целые числа:
    τ₀ = 2 (спиновое кручение), показатель 5 = dim девиатора (теорема
    `deviator_dim_is_five`), база M_p/dim_space = M_p/3 и фазовый регулятор
    1/(1 + 1/(2π·N_1D)) при N_1D = 3 (одномерная редукция нити, `N_1D_q`). -/
theorem neutrinoMassScale_structure (Mp α : ℝ) :
    neutrinoMassScale Mp α =
      (2 : ℝ) * α ^ dim_deviator 3 * (Mp / (dim_space : ℝ)) /
        (1 + 1 / (2 * Real.pi * (N_1D_q : ℝ))) := by
  rw [DeviatorAlgebra.deviator_dim_is_five]
  dsimp [neutrinoMassScale, dim_space, N_1D_q]
  norm_num
  ring

/-- Фаза трёх полоидальных пучностей: `2π·N_1D = 6π` при N_1D = 3. -/
theorem neutrino_three_lobe_phase :
    2 * Real.pi * (N_1D_q : ℝ) = 6 * Real.pi := by
  dsimp [N_1D_q]; ring

/-- Регулятор геометрической ёмкости нити в форме через N_1D:
    `1 + 1/(6π) = 1 + 1/(2π·N_1D)`. -/
theorem neutrino_capacity_regulator_eq :
    1 + 1 / (6 * Real.pi) = 1 + 1 / (2 * Real.pi * (N_1D_q : ℝ)) := by
  rw [neutrino_three_lobe_phase]

/-- Числовая вилка регулятора: `1 + 1/20 < 1 + 1/(6π) < 1 + 1/18`.
    Левая оценка использует π < 324/100 (`pi_lt_324`), правая --- π > 3
    (`Real.pi_gt_three`). -/
theorem neutrino_capacity_regulator_sandwich :
    1 + 1 / 20 < 1 + 1 / (6 * Real.pi) ∧ 1 + 1 / (6 * Real.pi) < 1 + 1 / 18 := by
  have hpi_pos := Real.pi_pos
  have hpi_gt := Real.pi_gt_three
  have hpi_lt := pi_lt_324
  constructor
  · have h : (1 : ℝ) / 20 < 1 / (6 * Real.pi) := by
      rw [div_lt_div_iff₀ (by norm_num) (by positivity)]
      nlinarith
    linarith
  · have h : (1 : ℝ) / (6 * Real.pi) < 1 / 18 := by
      rw [div_lt_div_iff₀ (by positivity) (by norm_num)]
      nlinarith
    linarith

/-- Эквивалентная S²-форма масштаба:
    `M_ν = α⁵ · M_p · Area(S²) / (1 + 2π·N_1D)`, где `Area(S²) = 4π` ---
    точная площадь сферы (`s2_area_eq_four_pi`). -/
theorem neutrinoMassScale_s2_area_form (Mp α : ℝ) :
    neutrinoMassScale Mp α = α ^ dim_deviator 3 * Mp * (4 * Real.pi) /
      (1 + 2 * Real.pi * (N_1D_q : ℝ)) := by
  rw [DeviatorAlgebra.deviator_dim_is_five]
  dsimp [neutrinoMassScale, N_1D_q]
  have hpi := Real.pi_ne_zero
  field_simp
  ring

/-- Суммарное правило Коидэ в абсолютной шкале: `∑ m_k = (24/5) M_ν`. -/
theorem neutrino_mass_sum_eq_scale (Mp α : ℝ) (hα_pos : 0 < α) (hα_lt : α < 1 / 100) :
    (∑ k : Fin 3, Mp * neutrinoMassOverMp α k) = (24 / 5) * neutrinoMassScale Mp α := by
  have hM_pos : 0 < neutrinoMassScaleOverMp α := by
    dsimp [neutrinoMassScaleOverMp]
    exact div_pos (by have := pow_pos hα_pos 5; positivity) (by have := Real.pi_pos; positivity)
  have h := (neutrino_sum_and_koide_exact α hα_pos hα_lt).1
  have hsum : (∑ k : Fin 3, neutrinoMassOverMp α k) = (24 / 5) * neutrinoMassScaleOverMp α :=
    (div_eq_iff (ne_of_gt hM_pos)).mp h
  calc (∑ k : Fin 3, Mp * neutrinoMassOverMp α k)
      = Mp * (∑ k : Fin 3, neutrinoMassOverMp α k) := by rw [Finset.mul_sum]
    _ = Mp * ((24 / 5) * neutrinoMassScaleOverMp α) := by rw [hsum]
    _ = (24 / 5) * (Mp * neutrinoMassScaleOverMp α) := by ring
    _ = (24 / 5) * neutrinoMassScale Mp α := by rw [neutrinoMassScale_eq_Mp_mul_overMp]

-- ============================================================================
-- 7. Мост: фаза θ_ν как геометрический минимум плюс коэффициенты C₁, C₂
-- ============================================================================

/-- Разложение сдвига угла Лоде: `δ_ν = 2/3 + C₁(α/π) + C₂(α/π)²`, где
    `C₁ = 3/2 = C1_bulk_stokes` и `C₂ = 9/10 = C2_A1_candidate`. -/
theorem neutrinoLodeDelta_eq_coefficients (α : ℝ) :
    neutrinoLodeDelta α =
      (2 / 3 : ℝ) + (C1_bulk_stokes : ℝ) * (α / Real.pi) +
        (C2_A1_candidate : ℝ) * (α / Real.pi) ^ 2 := by
  dsimp [neutrinoLodeDelta, C1_bulk_stokes, C2_A1_candidate, reduction_projector, N_1D_q, N_3D_q]
  norm_num

/-- Угол нити: `θ_ν = (π − 2/3) − C₁(α/π) − C₂(α/π)²`. -/
theorem neutrinoLodeAngle_eq_base_sub_coefficients (α : ℝ) :
    neutrinoLodeAngle α =
      (Real.pi - 2 / 3) - (C1_bulk_stokes : ℝ) * (α / Real.pi) -
        (C2_A1_candidate : ℝ) * (α / Real.pi) ^ 2 := by
  rw [neutrinoLodeAngle, neutrinoLodeDelta_eq_coefficients]
  ring

/-- При α = 0 угол совпадает с геометрическим значением π − 2/3. -/
theorem neutrinoLodeAngle_zero : neutrinoLodeAngle 0 = Real.pi - 2 / 3 := by
  dsimp [neutrinoLodeAngle, neutrinoLodeDelta]
  norm_num

/-- Геометрическая часть π − 2/3 есть критическая точка вариационной энергии
    изгиба открытой нити при p = 3, q = 2 (`neutrino_antiphase_angle_minimum`). -/
theorem neutrino_base_angle_critical :
    deriv (filamentAntiphaseEnergy 3 2) (Real.pi - 2 / 3) = 0 :=
  (neutrino_antiphase_angle_minimum.1 (Real.pi - 2 / 3)).mpr rfl

/-- π − 2/3 --- единственный глобальный минимум энергии изгиба нити при p = 3, q = 2. -/
theorem neutrino_base_angle_global_min (θ : ℝ) (hθ : θ ≠ Real.pi - 2 / 3) :
    filamentAntiphaseEnergy 3 2 (Real.pi - 2 / 3) < filamentAntiphaseEnergy 3 2 θ :=
  neutrino_antiphase_angle_minimum.2 θ hθ

/-- Для α > 0 петлевые поправки отрицательны, поэтому θ_ν(α) < π − 2/3. -/
theorem neutrino_lode_angle_lt_base (α : ℝ) (hα : 0 < α) :
    neutrinoLodeAngle α < Real.pi - 2 / 3 := by
  rw [neutrinoLodeAngle_eq_base_sub_coefficients]
  have hx : 0 < α / Real.pi := div_pos hα Real.pi_pos
  have hC1 : 0 < (C1_bulk_stokes : ℝ) := by dsimp [C1_bulk_stokes]; norm_num
  have hC2 : 0 ≤ (C2_A1_candidate : ℝ) := by
    dsimp [C2_A1_candidate, C1_bulk_stokes, reduction_projector, N_1D_q, N_3D_q]; norm_num
  have h1 : 0 < (C1_bulk_stokes : ℝ) * (α / Real.pi) := mul_pos hC1 hx
  have h2 : 0 ≤ (C2_A1_candidate : ℝ) * (α / Real.pi) ^ 2 := mul_nonneg hC2 (sq_nonneg _)
  linarith

/-- `C₁ = dim_space/2 = 3/2` --- след линейного оператора увлечения по трём осям. -/
theorem C1_eq_dim_space_div_two : C1_bulk_stokes = (dim_space : ℚ) / 2 := by
  norm_num [C1_bulk_stokes, dim_space]

/-- `C₂ = C₁ · (N_1D/N_3D)` по определению `C2_A1_candidate` (кандидат A₁ манифеста). -/
theorem C2_A1_eq_C1_mul_projector :
    C2_A1_candidate = C1_bulk_stokes * reduction_projector := rfl

/-- Численная проверка кандидатов C₂: используется A₁ = 9/10; альтернативы
    A₃ = C₁² = 9/4 и A₂ = 197/144 ему не равны. -/
theorem neutrino_C2_candidates_checked :
    C2_A1_candidate = 9 / 10 ∧ C1_bulk_stokes ^ 2 = 9 / 4 ∧
    C2_A1_candidate ≠ (197 / 144 : ℚ) ∧ C2_A1_candidate ≠ C1_bulk_stokes ^ 2 := by
  dsimp [C2_A1_candidate, C1_bulk_stokes, reduction_projector, N_1D_q, N_3D_q]
  norm_num

-- ============================================================================
-- 8. Инвариант кривизны: ∮κ ds для явных вложений (окружность и узел T(3,2))
-- ============================================================================

/-- Квадрат скорости (p,q)-обмотки на плоском торе в R⁴:
    x(θ) = (cos pθ, sin pθ, cos qθ, sin qθ). Метрический множитель R₀ = 1/√2
    опущен: полная кривизна ∮κ ds инвариантна относительно растяжений
    (κ → κ/c, ds → c·ds). -/
noncomputable def torusKnotSpeedSq (p q θ : ℝ) : ℝ :=
  deriv (fun t : ℝ => Real.cos (p * t)) θ ^ 2 +
  deriv (fun t : ℝ => Real.sin (p * t)) θ ^ 2 +
  deriv (fun t : ℝ => Real.cos (q * t)) θ ^ 2 +
  deriv (fun t : ℝ => Real.sin (q * t)) θ ^ 2

/-- Квадрат модуля ускорения той же обмотки. -/
noncomputable def torusKnotAccelSq (p q θ : ℝ) : ℝ :=
  deriv (deriv (fun t : ℝ => Real.cos (p * t))) θ ^ 2 +
  deriv (deriv (fun t : ℝ => Real.sin (p * t))) θ ^ 2 +
  deriv (deriv (fun t : ℝ => Real.cos (q * t))) θ ^ 2 +
  deriv (deriv (fun t : ℝ => Real.sin (q * t))) θ ^ 2

/-- Скалярное произведение скорости и ускорения. -/
noncomputable def torusKnotTangentDot (p q θ : ℝ) : ℝ :=
  deriv (fun t : ℝ => Real.cos (p * t)) θ * deriv (deriv (fun t : ℝ => Real.cos (p * t))) θ +
  deriv (fun t : ℝ => Real.sin (p * t)) θ * deriv (deriv (fun t : ℝ => Real.sin (p * t))) θ +
  deriv (fun t : ℝ => Real.cos (q * t)) θ * deriv (deriv (fun t : ℝ => Real.cos (q * t))) θ +
  deriv (fun t : ℝ => Real.sin (q * t)) θ * deriv (deriv (fun t : ℝ => Real.sin (q * t))) θ

private lemma hasDerivAt_cos_mul (p θ : ℝ) :
    HasDerivAt (fun t : ℝ => Real.cos (p * t)) (-(Real.sin (p * θ)) * p) θ := by
  have h1 : HasDerivAt (fun t : ℝ => p * t) p θ := by
    simpa using (hasDerivAt_id θ).const_mul p
  simpa using h1.cos

private lemma hasDerivAt_sin_mul (p θ : ℝ) :
    HasDerivAt (fun t : ℝ => Real.sin (p * t)) (Real.cos (p * θ) * p) θ := by
  have h1 : HasDerivAt (fun t : ℝ => p * t) p θ := by
    simpa using (hasDerivAt_id θ).const_mul p
  simpa using h1.sin

private lemma hasDerivAt_cos_mul_deriv (p θ : ℝ) :
    HasDerivAt (deriv (fun t : ℝ => Real.cos (p * t))) (-(Real.cos (p * θ)) * p ^ 2) θ := by
  have hfun : deriv (fun t : ℝ => Real.cos (p * t)) = fun t => -(Real.sin (p * t)) * p := by
    ext t; exact (hasDerivAt_cos_mul p t).deriv
  rw [hfun]
  have h1 : HasDerivAt (fun t : ℝ => p * t) p θ := by
    simpa using (hasDerivAt_id θ).const_mul p
  have h2 : HasDerivAt (fun t : ℝ => Real.sin (p * t)) (Real.cos (p * θ) * p) θ := h1.sin
  have h3 : HasDerivAt (fun t : ℝ => -(Real.sin (p * t)) * p) (-(Real.cos (p * θ) * p) * p) θ :=
    h2.neg.mul_const p
  have heq : (-(Real.cos (p * θ) * p) * p) = -(Real.cos (p * θ)) * p ^ 2 := by ring
  rw [heq] at h3
  exact h3

private lemma hasDerivAt_sin_mul_deriv (p θ : ℝ) :
    HasDerivAt (deriv (fun t : ℝ => Real.sin (p * t))) (-(Real.sin (p * θ)) * p ^ 2) θ := by
  have hfun : deriv (fun t : ℝ => Real.sin (p * t)) = fun t => Real.cos (p * t) * p := by
    ext t; exact (hasDerivAt_sin_mul p t).deriv
  rw [hfun]
  have h1 : HasDerivAt (fun t : ℝ => p * t) p θ := by
    simpa using (hasDerivAt_id θ).const_mul p
  have h2 : HasDerivAt (fun t : ℝ => Real.cos (p * t)) (-(Real.sin (p * θ)) * p) θ := h1.cos
  have h3 : HasDerivAt (fun t : ℝ => Real.cos (p * t) * p) (-(Real.sin (p * θ)) * p * p) θ :=
    h2.mul_const p
  have heq : (-(Real.sin (p * θ)) * p * p) = -(Real.sin (p * θ)) * p ^ 2 := by ring
  rw [heq] at h3
  exact h3

/-- Скорость (p,q)-обмотки постоянна: |x'|² = p² + q². -/
theorem torus_knot_speed_sq (p q θ : ℝ) : torusKnotSpeedSq p q θ = p ^ 2 + q ^ 2 := by
  have h1 := (hasDerivAt_cos_mul p θ).deriv
  have h2 := (hasDerivAt_sin_mul p θ).deriv
  have h3 := (hasDerivAt_cos_mul q θ).deriv
  have h4 := (hasDerivAt_sin_mul q θ).deriv
  dsimp [torusKnotSpeedSq]
  rw [h1, h2, h3, h4]
  have hs1 : Real.sin (p * θ) ^ 2 + Real.cos (p * θ) ^ 2 = 1 := Real.sin_sq_add_cos_sq _
  have hs2 : Real.sin (q * θ) ^ 2 + Real.cos (q * θ) ^ 2 = 1 := Real.sin_sq_add_cos_sq _
  nlinarith

/-- Модуль ускорения постоянен: |x''|² = p⁴ + q⁴. -/
theorem torus_knot_accel_sq (p q θ : ℝ) : torusKnotAccelSq p q θ = p ^ 4 + q ^ 4 := by
  have h1 := (hasDerivAt_cos_mul_deriv p θ).deriv
  have h2 := (hasDerivAt_sin_mul_deriv p θ).deriv
  have h3 := (hasDerivAt_cos_mul_deriv q θ).deriv
  have h4 := (hasDerivAt_sin_mul_deriv q θ).deriv
  dsimp [torusKnotAccelSq]
  rw [h1, h2, h3, h4]
  have hs1 : Real.sin (p * θ) ^ 2 + Real.cos (p * θ) ^ 2 = 1 := Real.sin_sq_add_cos_sq _
  have hs2 : Real.sin (q * θ) ^ 2 + Real.cos (q * θ) ^ 2 = 1 := Real.sin_sq_add_cos_sq _
  have hpair1 : (-Real.cos (p * θ) * p ^ 2) ^ 2 + (-Real.sin (p * θ) * p ^ 2) ^ 2 = p ^ 4 := by
    calc (-Real.cos (p * θ) * p ^ 2) ^ 2 + (-Real.sin (p * θ) * p ^ 2) ^ 2
        = p ^ 4 * (Real.sin (p * θ) ^ 2 + Real.cos (p * θ) ^ 2) := by ring
      _ = p ^ 4 := by rw [hs1]; ring
  have hpair2 : (-Real.cos (q * θ) * q ^ 2) ^ 2 + (-Real.sin (q * θ) * q ^ 2) ^ 2 = q ^ 4 := by
    calc (-Real.cos (q * θ) * q ^ 2) ^ 2 + (-Real.sin (q * θ) * q ^ 2) ^ 2
        = q ^ 4 * (Real.sin (q * θ) ^ 2 + Real.cos (q * θ) ^ 2) := by ring
      _ = q ^ 4 := by rw [hs2]; ring
  linarith

/-- Скорость ортогональна ускорению: x'·x'' = 0. Отсюда κ = |x''|/|x'|². -/
theorem torus_knot_tangent_dot (p q θ : ℝ) : torusKnotTangentDot p q θ = 0 := by
  have h1 := (hasDerivAt_cos_mul p θ).deriv
  have h2 := (hasDerivAt_sin_mul p θ).deriv
  have h3 := (hasDerivAt_cos_mul_deriv p θ).deriv
  have h4 := (hasDerivAt_sin_mul_deriv p θ).deriv
  have h5 := (hasDerivAt_cos_mul q θ).deriv
  have h6 := (hasDerivAt_sin_mul q θ).deriv
  have h7 := (hasDerivAt_cos_mul_deriv q θ).deriv
  have h8 := (hasDerivAt_sin_mul_deriv q θ).deriv
  dsimp [torusKnotTangentDot]
  rw [h1, h2, h3, h4, h5, h6, h7, h8]
  ring

/-- Полная интегральная кривизна ∮κ ds = ∫₀^{2π} |x''|/|x'| dθ для (p,q)-обмотки:
    κ = |x''|/|x'|² (ортогональность `torus_knot_tangent_dot`), ds = |x'| dθ,
    скорость и ускорение постоянны, поэтому подынтегральное выражение постоянно. -/
theorem torus_knot_total_curvature (p q : ℝ) (h : 0 < p ^ 2 + q ^ 2) :
    ∫ θ in (0 : ℝ)..(2 * Real.pi),
      Real.sqrt (torusKnotAccelSq p q θ) / Real.sqrt (torusKnotSpeedSq p q θ) =
    2 * Real.pi * Real.sqrt ((p ^ 4 + q ^ 4) / (p ^ 2 + q ^ 2)) := by
  have hsq : 0 ≤ p ^ 2 + q ^ 2 := le_of_lt h
  have h_int : ∀ θ : ℝ,
      Real.sqrt (torusKnotAccelSq p q θ) / Real.sqrt (torusKnotSpeedSq p q θ) =
      Real.sqrt ((p ^ 4 + q ^ 4) / (p ^ 2 + q ^ 2)) := by
    intro θ
    rw [torus_knot_accel_sq, torus_knot_speed_sq]
    exact (Real.sqrt_div' (p ^ 4 + q ^ 4) hsq).symm
  simp_rw [h_int]
  rw [intervalIntegral.integral_const, smul_eq_mul, sub_zero]

/-- Полная кривизна трилистника T(3,2) на плоском торе в R⁴: ∮κ ds = 2π√(97/13). -/
theorem clifford_trefoil_total_curvature :
    ∫ θ in (0 : ℝ)..(2 * Real.pi),
      Real.sqrt (torusKnotAccelSq 3 2 θ) / Real.sqrt (torusKnotSpeedSq 3 2 θ) =
    2 * Real.pi * Real.sqrt (97 / 13) := by
  have h := torus_knot_total_curvature 3 2 (by norm_num)
  have hnum : ((3 : ℝ) ^ 4 + 2 ^ 4) / (3 ^ 2 + 2 ^ 2) = 97 / 13 := by norm_num
  rwa [hnum] at h

/-- Сравнение с фазой 6π: полная кривизна T(3,2) меньше 6π. -/
theorem clifford_trefoil_total_curvature_lt_six_pi :
    (∫ θ in (0 : ℝ)..(2 * Real.pi),
      Real.sqrt (torusKnotAccelSq 3 2 θ) / Real.sqrt (torusKnotSpeedSq 3 2 θ)) <
    6 * Real.pi := by
  rw [clifford_trefoil_total_curvature]
  have h : Real.sqrt (97 / 13) < 3 := by
    rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 3)]
    exact Real.sqrt_lt_sqrt (by norm_num) (by norm_num)
  have hpi := Real.pi_pos
  nlinarith

/-- Плоская полоидальная обмотка (q = 0): ∮κ ds = 2πp, то есть окружность,
    пройденная p раз. Именно это число манифест называет интегральной кривизной
    трёх пучностей при p = 3. -/
theorem poloidal_total_curvature (p : ℝ) (hp : 0 < p) :
    ∫ θ in (0 : ℝ)..(2 * Real.pi),
      Real.sqrt (torusKnotAccelSq p 0 θ) / Real.sqrt (torusKnotSpeedSq p 0 θ) =
    2 * Real.pi * p := by
  have h := torus_knot_total_curvature p 0 (by positivity)
  have hp2 : p ^ 2 ≠ 0 := pow_ne_zero 2 (ne_of_gt hp)
  have hnum : (p ^ 4 + (0 : ℝ) ^ 4) / (p ^ 2 + (0 : ℝ) ^ 2) = p ^ 2 := by
    rw [zero_pow (by norm_num : 4 ≠ 0), zero_pow (by norm_num : 2 ≠ 0), add_zero, add_zero]
    field_simp
  rw [hnum, Real.sqrt_sq (le_of_lt hp)] at h
  exact h

/-- Обратная величина полной кривизны при p = 3 равна 1/(6π) --- именно она входит
    в регулятор ёмкости `neutrino_capacity_regulator_eq`. -/
theorem inverse_poloidal_curvature_eq :
    1 / (2 * Real.pi * (N_1D_q : ℝ)) = 1 / (6 * Real.pi) := by
  rw [neutrino_three_lobe_phase]

/-- Знак "+" в регуляторе уменьшает масштаб: 1/(1 + 1/(6π)) < 1, тогда как при
    знаке "−" множитель был бы больше единицы. Это фиксирует направление сдвига
    (M_ν и Δm² уменьшаются), но не выводит сам знак из вариационного принципа. -/
theorem neutrino_regulator_sign_effect :
    1 / (1 + 1 / (6 * Real.pi)) < 1 ∧ 1 < 1 / (1 - 1 / (6 * Real.pi)) := by
  have hx : 0 < 1 / (6 * Real.pi) := by positivity
  have hx1 : 1 / (6 * Real.pi) < 1 := by
    rw [div_lt_one (by positivity)]
    nlinarith [Real.pi_gt_three]
  constructor
  · rw [div_lt_one (by linarith)]; linarith
  · rw [lt_div_iff₀ (by linarith)]; linarith

-- ============================================================================
-- 9. Стыковка с L02: коэффициенты C₁ и C₂ из операторов ядра
-- ============================================================================

/-- τ₀ = 2 совпадает с эйлеровой характеристикой границы χ(S²) = 2
    (`TrefoilVariational.boundaryEulerChar`), то есть со степенью двулистного
    спинорного накрытия N_rev = 2. -/
theorem neutrino_spin_twist_eq_euler_char :
    (2 : ℝ) = (Tev.L00.TrefoilVariational.boundaryEulerChar : ℝ) := by
  dsimp [Tev.L00.TrefoilVariational.boundaryEulerChar]

/-- C₁ = 3/2 есть производная √(1 + (B_Robin/K₀)ε) при ε = 0 из решения задачи
    Робина на 3D-шаре (`CliffordTorus.robin_3d_ball_stokes_3_div_2`), где B_Robin/K₀ = 3:
    коэффициент Стокса — Прандтля равен половине отношения B_Robin/K₀. -/
theorem C1_eq_robin_stokes_coefficient (G₀ R : ℝ) (hG : 0 < G₀) (hR : 0 < R) :
    HasDerivAt (fun ε : ℝ => Real.sqrt (1 + 3 * ε)) (C1_bulk_stokes : ℝ) 0 := by
  obtain ⟨h_ratio, h_deriv⟩ :=
    Tev.L02.CliffordTorus.robin_3d_ball_stokes_3_div_2 G₀ R hG hR
  rw [h_ratio] at h_deriv
  have hC : (C1_bulk_stokes : ℝ) = 3 / 2 := by norm_num [C1_bulk_stokes]
  rw [hC]
  exact h_deriv

/-- C₂ = 9/10 есть d₂/2 из нейтронного секулярного механизма
    (`CliffordTorus.neutron_shell_secular_9_div_10_from_matrix`): радиальная проекция
    на одну ось девиатора (`spectralProj 1 5`) с амплитудой p = 3 через дипольную щель
    S² с λ₁(S²)·(13 − 8) = 10 даёт 9/10. -/
theorem C2_eq_neutron_secular_coefficient
    (lam lam' : ℝ → ℝ) (c1 d2 : ℝ)
    (h0 : lam 0 = (Tev.L02.CliffordTorus.sphereLaplacianEigenvalue 1 : ℝ) * ((3 : ℝ) ^ 2 + 2 ^ 2))
    (h_d1 : ∀ ε, HasDerivAt lam (lam' ε) ε) (h_d2 : HasDerivAt lam' d2 0)
    (h_sec : ∀ ε,
      let v_sh := Tev.L02.CliffordTorus.spectralProj 1 5 (Tev.L02.CliffordTorus.braidCouplingVec 5 3)
      (lam ε - (Tev.L02.CliffordTorus.sphereLaplacianEigenvalue 1 : ℝ) * ((3 : ℝ) ^ 2 + 2 ^ 2) - c1 * ε) *
        (lam ε - (Tev.L02.CliffordTorus.sphereLaplacianEigenvalue 1 : ℝ) * ((2 : ℝ) ^ 2 + 2 ^ 2)) -
        ε ^ 2 * Tev.L02.CliffordTorus.dotProduct v_sh v_sh = 0) :
    d2 / 2 = (C2_A1_candidate : ℝ) := by
  have h := (Tev.L02.CliffordTorus.neutron_shell_secular_9_div_10_from_matrix
    lam lam' c1 d2 h0 h_d1 h_d2 h_sec).2
  have hC : (C2_A1_candidate : ℝ) = 9 / 10 := by
    norm_num [C2_A1_candidate, C1_bulk_stokes, reduction_projector, N_1D_q, N_3D_q]
  rw [hC]
  exact h

-- ============================================================================
-- 10. Чувствительность: сдвиги масштаба и Δm² при альтернативных регуляторах
-- ============================================================================

/-- Инвариант Коидэ не зависит от общего множителя масс: для c > 0 и m_k ≥ 0
    отношение (∑ m)/(∑ √m)² совпадает с таковым для c·m. Поэтому абсолютная
    шкала M_ν сокращается, и Q_ν не может фиксировать масштаб. -/
theorem koide_ratio_scale_invariant (c : ℝ) (m : Fin 3 → ℝ) (hc : 0 < c) :
    (∑ k : Fin 3, c * m k) / (∑ k : Fin 3, Real.sqrt (c * m k)) ^ 2 =
    (∑ k : Fin 3, m k) / (∑ k : Fin 3, Real.sqrt (m k)) ^ 2 := by
  have hsqrt : ∀ k : Fin 3, Real.sqrt (c * m k) = Real.sqrt c * Real.sqrt (m k) := by
    intro k; exact Real.sqrt_mul (le_of_lt hc) _
  have h1 : (∑ k : Fin 3, c * m k) = c * ∑ k : Fin 3, m k := by rw [Finset.mul_sum]
  have h2 : (∑ k : Fin 3, Real.sqrt (c * m k)) =
      Real.sqrt c * ∑ k : Fin 3, Real.sqrt (m k) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun k _ => hsqrt k)
  rw [h1, h2, mul_pow, Real.sq_sqrt (le_of_lt hc)]
  exact mul_div_mul_left _ _ (ne_of_gt hc)

/-- Абсолютный спектр масс M_p · m_k имеет тот же Q_ν = 8/15, что и безразмерный:
    масштаб M_ν входит общим множителем и в инвариант не попадает. -/
theorem neutrino_absolute_koide_exact (Mp α : ℝ) (hMp : 0 < Mp)
    (hα_pos : 0 < α) (hα_lt : α < 1 / 100) :
    (∑ k : Fin 3, Mp * neutrinoMassOverMp α k) /
      (∑ k : Fin 3, Real.sqrt (Mp * neutrinoMassOverMp α k)) ^ 2 = 8 / 15 := by
  rw [koide_ratio_scale_invariant Mp (neutrinoMassOverMp α) hMp]
  exact (neutrino_sum_and_koide_exact α hα_pos hα_lt).2

/-- Доля понижения масштаба: 1 − 1/(1 + 1/(6π)) = 1/(6π + 1) лежит между 1/20 и 1/19,
    то есть примерно 5.04 процента. -/
theorem neutrino_scale_reduction_bounds :
    1 / 20 < 1 - 1 / (1 + 1 / (6 * Real.pi)) ∧
    1 - 1 / (1 + 1 / (6 * Real.pi)) < 1 / 19 := by
  have hpi := Real.pi_pos
  have hpi_gt := Real.pi_gt_d2
  have hpi_lt := Real.pi_lt_d2
  have h_eq : 1 - 1 / (1 + 1 / (6 * Real.pi)) = 1 / (6 * Real.pi + 1) := by
    field_simp
    ring
  rw [h_eq]
  constructor
  · rw [div_lt_div_iff₀ (by norm_num) (by positivity)]
    nlinarith
  · rw [div_lt_div_iff₀ (by positivity) (by norm_num)]
    nlinarith

/-- Доля понижения Δm² (масштаб входит квадратично):
    1 − 1/(1 + 1/(6π))² = (12π + 1)/(6π + 1)² лежит между 9/100 и 1/10,
    то есть примерно 9.82 процента. -/
theorem neutrino_dm2_reduction_bounds :
    9 / 100 < 1 - (1 / (1 + 1 / (6 * Real.pi))) ^ 2 ∧
    1 - (1 / (1 + 1 / (6 * Real.pi))) ^ 2 < 1 / 10 := by
  have hpi := Real.pi_pos
  have hpi_gt := Real.pi_gt_d2
  have hpi_lt := Real.pi_lt_d2
  have h_eq : 1 - (1 / (1 + 1 / (6 * Real.pi))) ^ 2 =
      (12 * Real.pi + 1) / (6 * Real.pi + 1) ^ 2 := by
    field_simp
    ring
  rw [h_eq]
  constructor
  · rw [lt_div_iff₀ (by positivity)]
    nlinarith
  · rw [div_lt_iff₀ (by positivity)]
    nlinarith

/-- Упорядочение альтернативных регуляторов при α < 1/100:
    1 + 3α/π < 1 + 1/(6π) < 1/(1 − 1/(6π)) < 1 + 1/(4π). -/
theorem neutrino_alternative_regulators_ordered (α : ℝ) (hα : 0 < α) (hα_lt : α < 1 / 100) :
    (1 : ℝ) < 1 + 3 * α / Real.pi ∧
    1 + 3 * α / Real.pi < 1 + 1 / (6 * Real.pi) ∧
    1 + 1 / (6 * Real.pi) < (1 - 1 / (6 * Real.pi))⁻¹ ∧
    (1 - 1 / (6 * Real.pi))⁻¹ < 1 + 1 / (4 * Real.pi) := by
  have hpi := Real.pi_pos
  have hpi_gt := Real.pi_gt_three
  have hx : 0 < 1 / (6 * Real.pi) := by positivity
  have hx1 : 1 / (6 * Real.pi) < 1 := by
    rw [div_lt_one (by positivity)]
    nlinarith
  have hx3 : 1 / (6 * Real.pi) < 1 / 3 := by
    rw [div_lt_div_iff₀ (by positivity) (by norm_num)]
    nlinarith
  have hy : 1 / (4 * Real.pi) = (3 / 2) * (1 / (6 * Real.pi)) := by
    field_simp
    ring
  refine ⟨?_, ?_, ?_, ?_⟩
  · have : 0 < 3 * α / Real.pi := by positivity
    linarith
  · have h : 3 * α < 1 / 6 := by nlinarith
    have h2 : 3 * α / Real.pi < 1 / (6 * Real.pi) := by
      rw [div_lt_div_iff₀ hpi (by positivity)]
      nlinarith
    linarith
  · rw [inv_eq_one_div, lt_div_iff₀ (by linarith)]
    nlinarith
  · rw [inv_eq_one_div, div_lt_iff₀ (by linarith)]
    nlinarith [hx, hx3, hy]

/-- Направления сдвигов Δm² ∝ M²: относительно 1 + 1/(6π) альтернатива
    (1 + 3α/π) даёт рост, а (1 + 1/(4π)) --- падение квадрата масштаба. -/
theorem neutrino_dm2_shift_directions (α : ℝ) (hα : 0 < α) (hα_lt : α < 1 / 100) :
    ((1 + 1 / (6 * Real.pi)) / (1 + 1 / (4 * Real.pi))) ^ 2 < 1 ∧
    1 < ((1 + 1 / (6 * Real.pi)) / (1 + 3 * α / Real.pi)) ^ 2 := by
  obtain ⟨h1, h2, h3, h4⟩ := neutrino_alternative_regulators_ordered α hα hα_lt
  have hpi := Real.pi_pos
  constructor
  · have hpos : 0 < (1 + 1 / (6 * Real.pi)) / (1 + 1 / (4 * Real.pi)) := by positivity
    have hlt : (1 + 1 / (6 * Real.pi)) / (1 + 1 / (4 * Real.pi)) < 1 := by
      rw [div_lt_one (by positivity)]
      linarith
    nlinarith
  · have hpos : 0 < (1 + 1 / (6 * Real.pi)) / (1 + 3 * α / Real.pi) := by positivity
    have hlt : 1 < (1 + 1 / (6 * Real.pi)) / (1 + 3 * α / Real.pi) := by
      rw [one_lt_div (by positivity)]
      linarith
    nlinarith

end

end Tev.L03.NeutrinoSector
