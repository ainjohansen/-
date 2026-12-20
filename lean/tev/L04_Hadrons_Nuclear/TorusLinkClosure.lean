import Mathlib
import tev.L00_Basis.TrefoilVariational
import tev.L04_Hadrons_Nuclear.ProtonConfinement

/-!
# Задание 3: однокомпонентность узла при `gcd(p, q) = 1`

Кривая `t ↦ (p t, q t) mod 2π` на торе есть замыкание косы
`(σ₁ ⋯ σ_{p-1})^q` на `p` нитях. Число её компонент равно числу орбит сдвига
`i ↦ i + q` на `ℤ/p` (циклическая перестановка нитей), то есть индексу
подгруппы `⟨q⟩ ≤ ℤ/p`:

  `components(p, q) = [ℤ/p : ⟨q⟩] = p / (p / gcd(p,q)) = gcd(p,q)`.

Здесь это доказано через `ZMod`, `AddSubgroup`/`Subgroup` и `Nat.gcd`.
-/

set_option linter.style.whitespace false
set_option linter.style.emptyLine false
set_option linter.style.longLine false

namespace Tev.L04.Hadrons.TorusLink

open Tev.L00 Tev.L04

/-- Число компонент зацепления `(p, q)` на торе: индекс циклической подгруппы,
порождённой сдвигом на `q` в `ℤ/p` (число орбит перестановки нитей). -/
noncomputable def torusLinkComponents (p q : ℕ) : ℕ :=
  (Subgroup.zpowers (Multiplicative.ofAdd (q : ZMod p))).index

/-- Главная теорема: число компонент равно `gcd(p, q)` (для `p ≠ 0`). -/
theorem torusLinkComponents_eq_gcd (p q : ℕ) (hp : p ≠ 0) :
    torusLinkComponents p q = Nat.gcd p q := by
  have : NeZero p := ⟨hp⟩
  unfold torusLinkComponents
  rw [Subgroup.index_eq_card_div]
  have hG : Nat.card (Multiplicative (ZMod p)) = p := by
    rw [Nat.card_eq_fintype_card, Fintype.card_multiplicative, ZMod.card]
  have hH : Nat.card (Subgroup.zpowers (Multiplicative.ofAdd (q : ZMod p)))
      = p / Nat.gcd p q := by
    rw [Nat.card_zpowers, orderOf_ofAdd_eq_addOrderOf, ZMod.addOrderOf_coe q hp]
  rw [hG, hH]
  have hdvd : Nat.gcd p q ∣ p := Nat.gcd_dvd_left p q
  have hpos : 0 < Nat.gcd p q := Nat.gcd_pos_of_pos_left q (Nat.pos_of_ne_zero hp)
  have hkpos : 0 < p / Nat.gcd p q :=
    Nat.div_pos (Nat.le_of_dvd (Nat.pos_of_ne_zero hp) hdvd) hpos
  nth_rewrite 1 [← Nat.div_mul_cancel hdvd]
  exact Nat.mul_div_right (Nat.gcd p q) hkpos

/-- Узел однокомпонентен (`components = 1`) тогда и только тогда, когда
`p` и `q` взаимно просты. -/
theorem one_component_iff_coprime (p q : ℕ) (hp : p ≠ 0) :
    torusLinkComponents p q = 1 ↔ Nat.Coprime p q := by
  rw [torusLinkComponents_eq_gcd p q hp, Nat.coprime_iff_gcd_eq_one]

/-- Компоненты трилистника `T(3,2)`: ровно одна. -/
theorem trefoil_components : torusLinkComponents 3 2 = 1 := by
  rw [torusLinkComponents_eq_gcd 3 2 (by norm_num)]; norm_num

/-- Число компонент зацепления совпадает с прежним определением через `gcd`. -/
theorem torusLinkComponents_eq_legacy (p q : ℕ) (hp : p ≠ 0) :
    torusLinkComponents p q = ProtonConfinement.torusLinkComponents p q := by
  rw [torusLinkComponents_eq_gcd p q hp]
  rfl

end Tev.L04.Hadrons.TorusLink
