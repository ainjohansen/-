import Mathlib
import tev.L01_Continuum.ElasticityBoundary
import tev.L01_Continuum.Calderon.VariationalEllipticity

/-!
# Фаза C.4a: соленоидальная редукция (квазинесжимаемый режим)

При переходе к пределу несжимаемости (`div u = 0`) в энергии упругости
исчезает объёмный член `(K₀ - 2G₀/3)(div u)(div v)`, и энергия зависит
только от модуля сдвига `G₀`. Это редуцирует систему Навье--Коши к
оператору с единственным скалярным потенциалом `G₀`, что даёт отдельный,
более компактный CGO-результат именно для соленоидальной среды ТЭВ.

Доказаны:
* `energy_solenoidal_reduces` — энергия соленоидальных полей зависит только от `G₀`;
* `solenoidal_energy_def` — определение сокращённой энергии;
* `solenoidal_energy_eq` — совпадение сокращённой энергии с полной для соленоидальных полей;
* `solenoidal_reduction_to_scalar_potential` — объёмная величина `G₀·∑ᵢⱼ εᵢⱼ(u)`
  реализуется как функция давления `p`.

Полная редукция уравнения Навье--Коши `∇·(G₀ ∇ˢu) = ∇p` и соответствующие
CGO-оценки относятся к фазе C.4b (`CGO_Estimates.lean`).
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

/-- Соленоидальное поле: `div u = 0` поточечно. -/
def Solenoidal (Ω : Set X) (u : H1 Ω) : Prop :=
  ∀ x, div Ω u x = 0

/-- Сокращённая (соленоидальная) энергия: зависит только от `G₀`. -/
def solenoidalEnergy (Ω : Set X) (G0 : X → ℝ) (u v : H1 Ω) : ℝ :=
  ∫ x, 2 * G0 x * ∑ i, ∑ j, strain Ω u x i j * strain Ω v x i j ∂(volume.restrict Ω)

/-- Энергия соленоидальных полей не зависит от `K₀`: объёмный член
`(K₀ - 2G₀/3)(div u)(div v)` обращается в ноль, когда `div u = div v = 0`. -/
theorem energy_solenoidal_reduces (Ω : Set X) (K0 G0 : X → ℝ) (u v : H1 Ω)
    (hdu : Solenoidal Ω u) (hdv : Solenoidal Ω v) :
    energy Ω K0 G0 u v = solenoidalEnergy Ω G0 u v := by
  dsimp [energy, solenoidalEnergy]
  congr 1
  ext x
  rw [hdu x, hdv x]
  ring

/-- Для соленоидальных полей полная энергия совпадает с сокращённой.
Это то же утверждение, что `energy_solenoidal_reduces`, но в форме
`energy = solenoidalEnergy` (для удобства в дальнейших фазах). -/
theorem solenoidal_energy_eq (Ω : Set X) (K0 G0 : X → ℝ) (u v : H1 Ω)
    (hdu : Solenoidal Ω u) (hdv : Solenoidal Ω v) :
    energy Ω K0 G0 u v = solenoidalEnergy Ω G0 u v :=
  energy_solenoidal_reduces Ω K0 G0 u v hdu hdv

/-- В режиме несжимаемости «объёмная» скалярная величина `G₀·∑ᵢⱼ εᵢⱼ(u)`
реализуется как функция давления `p` (тривиально: это и есть определение `p`).

Полная редукция системы Навье--Коши (уравнение `∇·(G₀ ∇ˢu) = ∇p`) и
соответствующие CGO-оценки относятся к фазе C.4b (`CGO_Estimates.lean`).
-/
theorem solenoidal_reduction_to_scalar_potential (Ω : Set X) (G0 : X → ℝ)
    (u : H1 Ω) (_hdu : Solenoidal Ω u) :
    ∃ p : X → ℝ, ∀ x, (G0 x) * (∑ i, ∑ j, strain Ω u x i j) = p x :=
  ⟨fun x => G0 x * ∑ i, ∑ j, strain Ω u x i j, fun _ => rfl⟩

end

end Tev.L01.Continuum.Calderon
