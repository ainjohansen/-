import Mathlib
import tev.L00_Basis.RealAnalysisBounds
import tev.TevMaster

/-!
# СЛОЙ L07: ЭПИСТЕМИЧЕСКИЙ ГРАФ МАНИФЕСТА ТЭВ
Строгий реестр всех 46 узлов модели:
- Ранги (0–10) и строгая ацикличность (ранг строго убывает по зависимостям);
- Статусы (теорема / гипотеза среды / анзац / непрерывный вход);
- Доказательство отсутствия внешних стандартных постулатов КМ/СТО/СМ
  (`zero_standard_postulate_interfaces`);
- Независимость вывода d = 3 от трилистника
  (`spatial_dim_independent_of_trefoil`);
- Изоляция калибровочной СИ-линейки (ранги 0–8 безразмерны).
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.header false

namespace TevManifestGraph

open Tev.L00.RealAnalysisBounds

inductive EpistemicStatus where
  | ContinuousInput
  | DerivedTheorem
  | ContinuumBridgeHypothesis
  | StandardPostulateInterface
  | AnsatzOrEffectiveClosure
  | RequiresNumericalEvaluation
  deriving DecidableEq, Repr

inductive ManifestNode where
  -- Ранг 0: фундаментальные непрерывные/континуальные входы
  | alpha_input
  | vortex_knot_duality_hypothesis
  -- Ранг 1: топологическая размерность и вариационный корень
  | spatial_dim_3
  | frenkel_yield_root
  | trefoil_ground_state
  -- Ранг 2: спинорное накрытие, пластичность, вязкость
  | spin_cover_double
  | deviator_mises_cone
  | duvaut_lions_vi
  | fractional_action_ibp
  | calderon_elliptic_core
  -- Ранг 3: соленоидальная аналитика C², геометрия тора и квант Намбу
  | nambu_c2_mises_reduction
  | maxwell_c2_isomorphism
  | photon_transverse_quantum
  | torus_laplace_basis_13
  | clifford_minimal_willmore
  | calderon_branch
  | nambu_quantum_dimless
  -- Ранг 4: профили напряжений, репер Френе и квантовая механика огибающей
  | bps_haigh_westergaard
  | frenet_serret_s3
  | schrodinger_envelope_qm
  | born_rule_mises_yield
  | mond_effective_crossover
  -- Ранг 5: квантовая несепарабельность, универсальная алгебра и калибры
  | quantum_chsh_tsirelson
  | koide_universal_invariants
  | koide_phase_level_b
  | proton_three_phase_confinement
  | ew_weinberg_custodial
  -- Ранг 6: спектры лептонов, адронов, электрослабый сектор и гравитационный каскад
  | charged_leptons_dimless
  | lepton_topology_basis
  | neutrino_hierarchy_dimless
  | neutrino_absolute_scale
  | neutrino_lode_phase
  | baryon_nucleon_dimless
  | pion_and_mesons_dimless
  | ew_dressed_masses_dimless
  | gravity_cascade_alphaG
  -- Ранг 7: ядерная капля, SEMF и низкоэнергетические интерфейсы
  | deuteron_and_semf_dimless
  | ckm_cabibbo_dimless
  | strong_running_dimless
  | baryogenesis_eta_dimless
  -- Ранг 8: рефрактивная космология и численный аудит ядер
  | cosmology_refractive_hubble
  | numerical_audit_tier
  | numerical_bounds_cert
  -- Ранг 9: шкала СИ
  | si_calibration_anchors
  | dimensional_si_anchors
  -- Ранг 10: физические проекции CODATA
  | codata_si_projections
  deriving DecidableEq, Repr

def nodeRank : ManifestNode → ℕ
  | .alpha_input                     => 0
  | .vortex_knot_duality_hypothesis  => 0
  | .spatial_dim_3                   => 1
  | .frenkel_yield_root              => 1
  | .trefoil_ground_state            => 1
  | .spin_cover_double               => 2
  | .deviator_mises_cone             => 2
  | .duvaut_lions_vi                 => 2
  | .fractional_action_ibp           => 2
  | .calderon_elliptic_core          => 2
  | .nambu_c2_mises_reduction        => 3
  | .maxwell_c2_isomorphism          => 3
  | .torus_laplace_basis_13          => 3
  | .clifford_minimal_willmore       => 3
  | .calderon_branch                => 3
  | .nambu_quantum_dimless           => 3
  | .photon_transverse_quantum       => 3
  | .bps_haigh_westergaard           => 4
  | .frenet_serret_s3                => 4
  | .schrodinger_envelope_qm         => 4
  | .born_rule_mises_yield           => 4
  | .mond_effective_crossover        => 4
  | .quantum_chsh_tsirelson          => 5
  | .koide_universal_invariants      => 5
  | .koide_phase_level_b            => 6
  | .proton_three_phase_confinement  => 5
  | .ew_weinberg_custodial           => 5
  | .charged_leptons_dimless         => 6
  | .lepton_topology_basis          => 6
  | .neutrino_hierarchy_dimless      => 6
  | .neutrino_absolute_scale         => 7
  | .neutrino_lode_phase             => 7
  | .baryon_nucleon_dimless          => 6
  | .pion_and_mesons_dimless         => 6
  | .ew_dressed_masses_dimless       => 6
  | .gravity_cascade_alphaG          => 6
  | .deuteron_and_semf_dimless       => 7
  | .ckm_cabibbo_dimless             => 7
  | .strong_running_dimless          => 7
  | .baryogenesis_eta_dimless        => 7
  | .cosmology_refractive_hubble     => 8
  | .numerical_audit_tier            => 8
  | .numerical_bounds_cert          => 8
  | .si_calibration_anchors          => 9
  | .dimensional_si_anchors         => 9
  | .codata_si_projections           => 10

def nodeStatus : ManifestNode → EpistemicStatus
  | .alpha_input                     => .ContinuousInput
  | .vortex_knot_duality_hypothesis  => .ContinuumBridgeHypothesis
  | .spatial_dim_3                   => .DerivedTheorem
  | .frenkel_yield_root              => .DerivedTheorem
  | .trefoil_ground_state            => .DerivedTheorem
  | .spin_cover_double               => .DerivedTheorem
  | .deviator_mises_cone             => .DerivedTheorem
  | .duvaut_lions_vi                 => .DerivedTheorem
  | .fractional_action_ibp           => .DerivedTheorem
  | .calderon_elliptic_core          => .DerivedTheorem
  | .nambu_c2_mises_reduction        => .DerivedTheorem
  | .maxwell_c2_isomorphism          => .DerivedTheorem
  | .torus_laplace_basis_13          => .DerivedTheorem
  | .clifford_minimal_willmore       => .DerivedTheorem
  | .calderon_branch                => .DerivedTheorem
  | .nambu_quantum_dimless           => .AnsatzOrEffectiveClosure
  | .bps_haigh_westergaard           => .DerivedTheorem
  | .frenet_serret_s3                => .DerivedTheorem
  | .schrodinger_envelope_qm         => .DerivedTheorem
  | .born_rule_mises_yield           => .DerivedTheorem
  | .mond_effective_crossover        => .DerivedTheorem
  | .quantum_chsh_tsirelson          => .DerivedTheorem
  | .photon_transverse_quantum       => .DerivedTheorem
  | .koide_universal_invariants      => .DerivedTheorem
  | .koide_phase_level_b            => .AnsatzOrEffectiveClosure
  | .proton_three_phase_confinement  => .DerivedTheorem
  | .ew_weinberg_custodial           => .DerivedTheorem
  | .charged_leptons_dimless         => .AnsatzOrEffectiveClosure
  | .lepton_topology_basis          => .DerivedTheorem
  | .neutrino_hierarchy_dimless      => .DerivedTheorem
  | .neutrino_absolute_scale         => .AnsatzOrEffectiveClosure
  | .neutrino_lode_phase             => .AnsatzOrEffectiveClosure
  | .baryon_nucleon_dimless          => .AnsatzOrEffectiveClosure
  | .pion_and_mesons_dimless         => .AnsatzOrEffectiveClosure
  | .ew_dressed_masses_dimless       => .AnsatzOrEffectiveClosure
  | .gravity_cascade_alphaG          => .AnsatzOrEffectiveClosure
  | .deuteron_and_semf_dimless       => .AnsatzOrEffectiveClosure
  | .ckm_cabibbo_dimless             => .AnsatzOrEffectiveClosure
  | .strong_running_dimless          => .AnsatzOrEffectiveClosure
  | .baryogenesis_eta_dimless        => .AnsatzOrEffectiveClosure
  | .cosmology_refractive_hubble     => .ContinuumBridgeHypothesis
  | .numerical_audit_tier            => .RequiresNumericalEvaluation
  | .numerical_bounds_cert          => .RequiresNumericalEvaluation
  | .si_calibration_anchors          => .ContinuousInput
  | .dimensional_si_anchors         => .ContinuousInput
  | .codata_si_projections           => .RequiresNumericalEvaluation

def nodeDeps : ManifestNode → List ManifestNode
  | .alpha_input                     => []
  | .vortex_knot_duality_hypothesis  => []
  | .spatial_dim_3                   => [.vortex_knot_duality_hypothesis]
  | .frenkel_yield_root              => [.alpha_input]
  | .trefoil_ground_state            => []
  | .spin_cover_double               => [.spatial_dim_3]
  | .deviator_mises_cone             => [.spatial_dim_3, .frenkel_yield_root]
  | .duvaut_lions_vi                 => [.spatial_dim_3, .frenkel_yield_root]
  | .fractional_action_ibp           => [.alpha_input]
  | .calderon_elliptic_core          => [.spatial_dim_3]
  | .nambu_c2_mises_reduction        => [.spatial_dim_3, .deviator_mises_cone]
  | .maxwell_c2_isomorphism          => [.spatial_dim_3]
  | .torus_laplace_basis_13          => [.spatial_dim_3, .trefoil_ground_state]
  | .clifford_minimal_willmore       => [.spatial_dim_3]
  | .calderon_branch                => [.spatial_dim_3]
  | .nambu_quantum_dimless           => [.alpha_input, .trefoil_ground_state, .frenkel_yield_root]
  | .bps_haigh_westergaard           => [.deviator_mises_cone, .clifford_minimal_willmore]
  | .frenet_serret_s3                => [.spatial_dim_3, .clifford_minimal_willmore]
  | .schrodinger_envelope_qm         => [.spatial_dim_3, .nambu_c2_mises_reduction,
                                         .photon_transverse_quantum]
  | .born_rule_mises_yield           => [.deviator_mises_cone, .clifford_minimal_willmore]
  | .mond_effective_crossover        => [.spatial_dim_3, .fractional_action_ibp]
  | .quantum_chsh_tsirelson          => [.spin_cover_double, .born_rule_mises_yield]
  | .photon_transverse_quantum       => [.spatial_dim_3, .spin_cover_double]
  | .koide_universal_invariants      => [.bps_haigh_westergaard, .torus_laplace_basis_13]
  | .koide_phase_level_b            => [.koide_universal_invariants]
  | .proton_three_phase_confinement  => [.trefoil_ground_state, .torus_laplace_basis_13, .bps_haigh_westergaard]
  | .ew_weinberg_custodial           => [.torus_laplace_basis_13, .clifford_minimal_willmore]
  | .charged_leptons_dimless         => [.alpha_input, .bps_haigh_westergaard, .proton_three_phase_confinement]
  | .lepton_topology_basis          => [.spin_cover_double]
  | .neutrino_hierarchy_dimless      => [.alpha_input, .deviator_mises_cone, .frenet_serret_s3, .koide_universal_invariants]
  | .neutrino_absolute_scale         => [.neutrino_hierarchy_dimless, .alpha_input]
  | .neutrino_lode_phase             => [.neutrino_hierarchy_dimless, .koide_universal_invariants]
  | .baryon_nucleon_dimless          => [.alpha_input, .bps_haigh_westergaard, .proton_three_phase_confinement]
  | .pion_and_mesons_dimless         => [.alpha_input, .nambu_quantum_dimless, .proton_three_phase_confinement]
  | .ew_dressed_masses_dimless       => [.alpha_input, .spin_cover_double, .ew_weinberg_custodial]
  | .gravity_cascade_alphaG          => [.alpha_input, .torus_laplace_basis_13, .deviator_mises_cone]
  | .deuteron_and_semf_dimless       => [.bps_haigh_westergaard, .nambu_quantum_dimless, .baryon_nucleon_dimless]
  | .ckm_cabibbo_dimless             => [.alpha_input, .proton_three_phase_confinement]
  | .strong_running_dimless          => [.alpha_input, .torus_laplace_basis_13]
  | .baryogenesis_eta_dimless        => [.alpha_input, .trefoil_ground_state]
  | .cosmology_refractive_hubble     => [.alpha_input, .gravity_cascade_alphaG, .mond_effective_crossover]
  | .numerical_audit_tier            => [.deuteron_and_semf_dimless, .ew_dressed_masses_dimless]
  | .numerical_bounds_cert          => [.alpha_input]
  | .si_calibration_anchors          => []
  | .dimensional_si_anchors         => []
  | .codata_si_projections           =>
      [.si_calibration_anchors,
       .charged_leptons_dimless,
       .neutrino_hierarchy_dimless,
       .baryon_nucleon_dimless,
       .nambu_quantum_dimless,
       .deuteron_and_semf_dimless,
       .ew_dressed_masses_dimless,
       .gravity_cascade_alphaG,
       .numerical_audit_tier]

private theorem all_deps_rank_ok :
    ∀ n : ManifestNode,
      (nodeDeps n).all (fun d => decide (nodeRank d < nodeRank n)) = true := by
  intro n; cases n <;> rfl

/-- ТЕОРЕМА 1: Строгая ацикличность DAG манифеста ТЭВ -/
theorem manifest_dependency_strictly_decreases_rank :
    ∀ n d : ManifestNode, d ∈ nodeDeps n → nodeRank d < nodeRank n := by
  intro n d hd
  exact of_decide_eq_true (all_true_mem (nodeDeps n) (all_deps_rank_ok n) d hd)

/-- ТЕОРЕМА 2: Изоляция шкалы СИ (ранги 0–9 не содержат SI-якорей) -/
theorem dimensionless_graph_free_of_SI_anchors (n : ManifestNode) (hn : nodeRank n ≤ 9) :
    .si_calibration_anchors ∉ nodeDeps n := by
  cases n <;> (first | decide | (exfalso; revert hn; decide))

/-- ТЕОРЕМА 3: Только CODATA-проекция обращается к шкале СИ -/
theorem only_codata_projection_uses_SI_anchors (n : ManifestNode) :
    .si_calibration_anchors ∈ nodeDeps n ↔ n = .codata_si_projections := by
  constructor
  · intro h; cases n <;> (first | rfl | revert h; decide)
  · rintro rfl; decide

/-- ТЕОРЕМА 4: До калибровки единственным непрерывным параметром модели является α -/
theorem only_alpha_is_continuous_input_upstream_of_SI (n : ManifestNode) (hn : nodeRank n ≤ 8) :
    nodeStatus n = .ContinuousInput ↔ n = .alpha_input := by
  constructor
  · intro h
    cases n <;> try rfl
    all_goals
      first
      | revert h; decide
      | revert hn; decide
  · rintro rfl; rfl

/-- ТЕОРЕМА 5: Полное отсутствие внешних стандартных постулатов в графе ТЭВ -/
theorem zero_standard_postulate_interfaces (n : ManifestNode) :
    nodeStatus n ≠ .StandardPostulateInterface := by
  intro h; cases n <;> revert h <;> decide

/-- ТЕОРЕМА 6: Вывод размерности d = 3 не зависит от трилистника (нет логического круга) -/
theorem spatial_dim_independent_of_trefoil :
    .trefoil_ground_state ∉ nodeDeps .spatial_dim_3 := by
  decide

/-- ТЕОРЕМА 7: Отсутствие петель самозависимости -/
theorem no_self_dependency (n : ManifestNode) : n ∉ nodeDeps n := by
  intro h
  have := manifest_dependency_strictly_decreases_rank n n h
  omega

/-- ТЕОРЕМА 8: Отсутствие двухциклов в графе -/
theorem no_two_cycle (n m : ManifestNode) : n ∈ nodeDeps m → m ∉ nodeDeps n := by
  intro h1 h2
  have r1 := manifest_dependency_strictly_decreases_rank m n h1
  have r2 := manifest_dependency_strictly_decreases_rank n m h2
  omega

/-- ТЕОРЕМА 9: Сквозная консистенция Master DAG -/
theorem master_dag_end_to_end_consistency : TevMaster.MasterDagConsistency :=
  TevMaster.master_dag_end_to_end_consistency

end TevManifestGraph
