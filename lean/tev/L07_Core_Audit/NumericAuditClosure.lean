import Mathlib
import tev.L07_Core_Audit.DimensionlessCore
import tev.L07_Core_Audit.DagAcyclic
import tev.L07_Core_Audit.NumericalBounds
import tev.L02_Topology_Quantum.CliffordTorus

/-!
# Задание 7: числовой аудит и ацикличность DAG

## Числовые интервалы для функций `DimensionlessCore`

Физическая постоянная тонкой структуры фиксируется значением `α = 1/137`
(`alphaNominal`), которое удовлетворяет требованиям `DimensionlessAnchor`.
Для этого якоря напрямую для функций `electronMassOverMp`, `muonMassOverMp`,
`tauMassOverMp`, `canonicalVeltmanRho` доказываются неравенства-интервалы
(иерархия масс и `ρ_V > 1`), опираясь на `RealAnalysisBounds`.

## Ацикличность графа зависимостей

Вместо проверки каждой пары вершин доказывается общая теорема: если на
вершинах есть функция ранга, строго убывающая вдоль каждого ребра
`DependsOn`, то у графа нет ориентированных циклов любой длины
(`Relation.TransGen` иррефлексивно). Она применяется к `DagAcyclic.TevNode`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L07.Audit.NumericAudit

open Tev.L07

/-! ## Числовые интервалы при `α = 1/137` -/

/-- Номинальное значение постоянной тонкой структуры. -/
noncomputable def alphaNominal : ℝ := 1 / 137

theorem alphaNominal_pos : 0 < alphaNominal := by norm_num [alphaNominal]

theorem alphaNominal_lt : alphaNominal < 1 / 100 := by norm_num [alphaNominal]

/-- Якорь безразмерного ядра при `α = 1/137`. -/
noncomputable def anchor137 : DimensionlessCore.DimensionlessAnchor :=
  ⟨alphaNominal, alphaNominal_pos, alphaNominal_lt⟩

/-- Иерархия масс заряженных лептонов для `α = 1/137`:
`0 < m_e < m_μ < m_τ` (интервалы для `electronMassOverMp`, `muonMassOverMp`,
`tauMassOverMp`). -/
theorem charged_lepton_intervals_137 :
    0 < DimensionlessCore.electronMassOverMp alphaNominal ∧
    DimensionlessCore.electronMassOverMp alphaNominal <
      DimensionlessCore.muonMassOverMp alphaNominal ∧
    DimensionlessCore.muonMassOverMp alphaNominal <
      DimensionlessCore.tauMassOverMp alphaNominal :=
  DimensionlessCore.charged_lepton_dressed_hierarchy anchor137

/-- Интервал для параметра Вельтмана: `1 < ρ_V(1/137)`. -/
theorem veltman_rho_interval_137 :
    1 < Tev.L05.ElectroweakCanonical.canonicalVeltmanRho alphaNominal :=
  (Tev.L05.ElectroweakCanonical.ew_dimless_hierarchy_and_rho_shift
    alphaNominal alphaNominal_pos alphaNominal_lt).2.1

/-- Иерархия электрослабых масс для `α = 1/137`:
`0 < m_W < m_Z < m_H < v`. -/
theorem ew_mass_intervals_137 :
    0 < Tev.L05.ElectroweakCanonical.massWCanonicalOverMp alphaNominal ∧
    Tev.L05.ElectroweakCanonical.massWCanonicalOverMp alphaNominal <
      Tev.L05.ElectroweakCanonical.massZCanonicalOverMp alphaNominal ∧
    Tev.L05.ElectroweakCanonical.massZCanonicalOverMp alphaNominal <
      Tev.L05.ElectroweakCanonical.massHiggsDynamicOverMp alphaNominal ∧
    Tev.L05.ElectroweakCanonical.massHiggsDynamicOverMp alphaNominal <
      Tev.L05.ElectroweakCanonical.vevOverMp alphaNominal :=
  (Tev.L05.ElectroweakCanonical.ew_dimless_hierarchy_and_rho_shift
    alphaNominal alphaNominal_pos alphaNominal_lt).2.2

/-! ## Ацикличность из ранга -/

/-- Общая лемма: если ранг строго убывает вдоль каждого ребра отношения,
то вдоль любой нетривиальной цепочки он строго убывает. -/
theorem rank_lt_of_transGen {α : Type*} (r : α → ℕ) (rel : α → α → Prop)
    (h : ∀ a b, rel a b → r b < r a) :
    ∀ a b, Relation.TransGen rel a b → r b < r a := by
  intro a b hc
  induction hc with
  | single hab => exact h _ _ hab
  | tail _ hbc ih => exact lt_trans (h _ _ hbc) ih

/-- Следствие: у отношения нет ориентированных циклов. -/
theorem no_cycles_of_rank {α : Type*} (r : α → ℕ) (rel : α → α → Prop)
    (h : ∀ a b, rel a b → r b < r a) (a : α) : ¬ Relation.TransGen rel a a :=
  fun hc => Nat.lt_irrefl _ (rank_lt_of_transGen r rel h a a hc)

/-- Граф зависимостей `DagAcyclic.DependsOn` ацикличен (автоматически из
строгого убывания ранга `node_rank`), то есть циклов любой длины нет. -/
theorem dag_no_cycles (a : DagAcyclic.TevNode) :
    ¬ Relation.TransGen DagAcyclic.DependsOn a a :=
  no_cycles_of_rank DagAcyclic.node_rank DagAcyclic.DependsOn
    DagAcyclic.dependency_strictly_decreases_rank a

end Tev.L07.Audit.NumericAudit
