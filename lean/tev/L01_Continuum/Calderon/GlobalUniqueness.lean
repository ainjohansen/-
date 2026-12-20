import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.BridgeKG
import tev.L09_Port.TevBridge.TevMainClaim

/-!
# Фаза C.4c: `MainClaim` через портированную формализацию openai/math

`MainClaim` теперь **доказан**: `mainclaim : MainClaim` выводится из
`OAI.Elasticity.global_uniqueness` (порт 42 модулей openai/math в
`tev/L09_Port/`, Apache-2.0, с атрибуцией) через мост
`TevBridge.mainclaim` (согласование `Domain`, `Admissible` в `(K,G)` и
`(λ,μ)`, и `DN`).

Здесь же сохранена настоящая алгебраическая теорема `mainclaim_from_lame`:
совпадение полей Ламэ `(λ, μ)` на `Ω` даёт совпадение `(K, G)`.

Ранее находившаяся здесь «заглушка»
`mainclaim_stub_requires_cgo (hM : MainClaim) : MainClaim := hM` была удалена
как тавтология и не возвращается.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false
set_option linter.style.show false

namespace Tev.L01.Continuum.Calderon

noncomputable section
open MeasureTheory Set
open Tev.L01.ElasticityBoundary
open scoped BigOperators

/-- Вывод `MainClaim` из единственности в `(λ, μ)`: если `λ₁ = λ₂` и
`μ₁ = μ₂` на `Ω`, то `K₁ = K₂` и `G₁ = G₂` на `Ω` (обратный мост C.1). -/
theorem mainclaim_from_lame (Ω : Set X)
    (K₁ G₁ K₂ G₂ : X → ℝ) (lam₁ mu₁ lam₂ mu₂ : X → ℝ)
    (hK1 : ∀ x, K₁ x = lam₁ x - 2 * mu₁ x / 3) (hG1 : ∀ x, G₁ x = mu₁ x)
    (hK2 : ∀ x, K₂ x = lam₂ x - 2 * mu₂ x / 3) (hG2 : ∀ x, G₂ x = mu₂ x)
    (hlam : ∀ x ∈ Ω, lam₁ x = lam₂ x) (hmu : ∀ x ∈ Ω, mu₁ x = mu₂ x) :
    (∀ x ∈ Ω, K₁ x = K₂ x) ∧ (∀ x ∈ Ω, G₁ x = G₂ x) := by
  constructor
  · intro x hx
    rw [hK1 x, hK2 x, hlam x hx, hmu x hx]
  · intro x hx
    rw [hG1 x, hG2 x, hmu x hx]

/-! ## Статус `MainClaim`

`MainClaim` определён в `ElasticityBoundary.lean` как `Prop` и **доказан**:
`mainclaim` ниже выводит его из `OAI.Elasticity.global_uniqueness`
(порт openai/math, `tev/L09_Port/`) через `TevBridge.mainclaim`.
Условные теоремы в `Alessandrini.lean` и `BoundaryJets.lean`, принимающие
`hM : MainClaim` гипотезой, остаются совместимыми. -/

/-- **Основная теорема**: единственность упругих модулей по оператору
Дирихле--Неймана для ограниченной гладкой области (произвольный контраст).
Доказана в портированной формализации openai/math и связана с нашей
формулировкой мостом `TevBridge.mainclaim`. -/
theorem mainclaim : MainClaim := TevBridge.mainclaim

end

end Tev.L01.Continuum.Calderon
