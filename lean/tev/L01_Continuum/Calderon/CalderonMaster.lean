import Mathlib
import tev.L01_Continuum.Calderon.Alessandrini
import tev.L01_Continuum.Calderon.BoundaryAsymptotics
import tev.L01_Continuum.Calderon.BoundaryCGOAlgebra
import tev.L01_Continuum.Calderon.BoundaryBulkRecovery
import tev.L01_Continuum.Calderon.BoundaryJets
import tev.L01_Continuum.Calderon.BoundaryNormalJets
import tev.L01_Continuum.Calderon.BoundaryPacketRecovery
import tev.L01_Continuum.Calderon.BoundaryPullback
import tev.L01_Continuum.Calderon.BoundaryShearRecovery
import tev.L01_Continuum.Calderon.BridgeKG
import tev.L01_Continuum.Calderon.CGO_Estimates
import tev.L01_Continuum.Calderon.ComplexAlessandrini
import tev.L01_Continuum.Calderon.DirichletSolvability
import tev.L01_Continuum.Calderon.DivergenceKorn
import tev.L01_Continuum.Calderon.ExponentialPoincare
import tev.L01_Continuum.Calderon.GlobalUniqueness
import tev.L01_Continuum.Calderon.GlobalDbarTransport
import tev.L01_Continuum.Calderon.LameOperatorIdentities
import tev.L01_Continuum.Calderon.LameSystemReduction
import tev.L01_Continuum.Calderon.LameVectorGauge
import tev.L01_Continuum.Calderon.LameCoupledSystem
import tev.L01_Continuum.Calderon.LamePotentialMatrixForm
import tev.L01_Continuum.Calderon.LamePotentialSystem
import tev.L01_Continuum.Calderon.LinearizedCalderonCGO
import tev.L01_Continuum.Calderon.OscillatoryIntegrals
import tev.L01_Continuum.Calderon.PoincareFriedrichs
import tev.L01_Continuum.Calderon.PseudodiffIntertwining
import tev.L01_Continuum.Calderon.RotatedTorusCGO
import tev.L01_Continuum.Calderon.SmallContrastCalderon
import tev.L01_Continuum.Calderon.SmoothExtension
import tev.L01_Continuum.Calderon.SolenoidalReduction
import tev.L01_Continuum.Calderon.TorusCGOInvertibility
import tev.L01_Continuum.Calderon.TorusCGOSolver
import tev.L01_Continuum.Calderon.TorusDbarTransport
import tev.L01_Continuum.Calderon.TorusTransportCGO
import tev.L01_Continuum.Calderon.TorusMatrix4CGOSolver
import tev.L01_Continuum.Calderon.TorusWeightedL1CGO
import tev.L01_Continuum.Calderon.TorusWeightedL1DriftCGO
import tev.L01_Continuum.Calderon.TorusFourierBridge
import tev.L01_Continuum.Calderon.TorusScalarCGO
import tev.L01_Continuum.Calderon.VariationalEllipticity
import tev.L01_Continuum.Calderon.WKBTransportChain

/-!
# Агрегатор ветки Calderon

Собирает безусловные модули ветки `Calderon`, включая `GlobalUniqueness`
с доказанным `MainClaim` (порт формализации openai/math в `tev/L09_Port/`).
-/
