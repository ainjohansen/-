import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

/-!
# СЛОЙ L07: АЦИКЛИЧНОСТЬ ДЕДУКТИВНОГО ГРАФА (ОБНОВЛЁННАЯ АРХИТЕКТУРА)
- `SpatialDim` выводится из `ContinuumDuality` (без участия узла трилистника).
- `BareNambuQuantum` выводится напрямую от `MpAnchor`, `TrefoilInvariant`
    и `LaueVirial` (без `m_e`).
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L07.DagAcyclic

inductive TevNode
  -- Слой 0: Основания среды и до-размерная топология
  | AlphaAnchor
  | MpAnchor
  | ContinuumDuality
  | KnotTopology
  -- Слой 1: Вывод d = 3, инварианты трилистника и вириал
  | SpatialDim
  | SpeedOfLight
  | TrefoilInvariant
  | LaueVirial
  | DropletFractions
  -- Слой 2: Квант действия, каскад 13⊕5=18 и прямой квант Намбу E₀
  | CascadeExponent
  | PlanckAction
  | BareNambuQuantum
  | ChargedLeptons
  -- Слой 3: Гравитационная связь α_G и экранированный пионный масштаб E₀^π
  | AlphaG
  | DressedPionScale
  -- Слой 4: G_N, дейтрон и коэффициенты капли ТЭВ
  | NewtonG
  | DeuteronBinding
  | DropletCoefficients
  -- Слой 5: Линейное натяжение нити и κ_S = 2
  | StringTension
  | SurfaceSymmetryKappa
  -- Слой 6: Модули вакуума и энергия связи ядра B_TEV(A, Z)
  | ShearModulus
  | DropletBindingEnergy
  -- Слой 7: Космологический ИК-рубеж
  | HubbleThreshold
  deriving DecidableEq

def node_rank : TevNode → ℕ
  | .AlphaAnchor          => 0
  | .MpAnchor             => 0
  | .ContinuumDuality     => 0
  | .KnotTopology         => 0
  | .SpatialDim           => 1
  | .TrefoilInvariant     => 1
  | .LaueVirial           => 1
  | .SpeedOfLight         => 2
  | .DropletFractions     => 2
  | .CascadeExponent      => 2
  | .PlanckAction         => 3
  | .BareNambuQuantum     => 2
  | .ChargedLeptons       => 2
  | .AlphaG               => 3
  | .DressedPionScale     => 3
  | .NewtonG              => 4
  | .DeuteronBinding      => 4
  | .DropletCoefficients  => 4
  | .StringTension        => 5
  | .SurfaceSymmetryKappa => 5
  | .ShearModulus         => 6
  | .DropletBindingEnergy => 6
  | .HubbleThreshold      => 7

def DependsOn : TevNode → TevNode → Prop
  | .SpatialDim, .ContinuumDuality => True
  | .SpeedOfLight, .SpatialDim => True
  | .TrefoilInvariant, .KnotTopology => True
  | .LaueVirial, .AlphaAnchor => True
  | .CascadeExponent, .KnotTopology => True
  | .CascadeExponent, .SpatialDim => True
  | .DropletFractions, .KnotTopology => True
  | .DropletFractions, .SpatialDim => True
  | .PlanckAction, .MpAnchor => True
  | .PlanckAction, .SpeedOfLight => True
  | .BareNambuQuantum, .MpAnchor => True
  | .BareNambuQuantum, .TrefoilInvariant => True
  | .BareNambuQuantum, .LaueVirial => True
  | .ChargedLeptons, .AlphaAnchor => True
  | .ChargedLeptons, .MpAnchor => True
  | .ChargedLeptons, .KnotTopology => True
  | .AlphaG, .AlphaAnchor => True
  | .AlphaG, .CascadeExponent => True
  | .DressedPionScale, .AlphaAnchor => True
  | .DressedPionScale, .BareNambuQuantum => True
  | .NewtonG, .AlphaG => True
  | .NewtonG, .PlanckAction => True
  | .NewtonG, .MpAnchor => True
  | .DeuteronBinding, .MpAnchor => True
  | .DeuteronBinding, .DressedPionScale => True
  | .DeuteronBinding, .DropletFractions => True
  | .DropletCoefficients, .AlphaAnchor => True
  | .DropletCoefficients, .DressedPionScale => True
  | .DropletCoefficients, .DropletFractions => True
  | .StringTension, .NewtonG => True
  | .StringTension, .SpeedOfLight => True
  | .SurfaceSymmetryKappa, .DropletCoefficients => True
  | .ShearModulus, .StringTension => True
  | .DropletBindingEnergy, .DropletCoefficients => True
  | .DropletBindingEnergy, .SurfaceSymmetryKappa => True
  | .HubbleThreshold, .SpeedOfLight => True
  | _, _ => False

theorem dependency_strictly_decreases_rank (a b : TevNode) (h : DependsOn a b) :
    node_rank b < node_rank a := by
  cases a <;> cases b <;> first | contradiction | decide

theorem no_self_dependency (a : TevNode) : ¬ DependsOn a a := by
  intro h
  exact Nat.lt_irrefl (node_rank a) (dependency_strictly_decreases_rank a a h)

theorem all_layer0_anchors_have_zero_dependencies (b : TevNode) :
    ¬ DependsOn TevNode.AlphaAnchor b ∧
    ¬ DependsOn TevNode.MpAnchor b ∧
    ¬ DependsOn TevNode.ContinuumDuality b ∧
    ¬ DependsOn TevNode.KnotTopology b := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> (intro h; cases b <;> contradiction)

end Tev.L07.DagAcyclic
