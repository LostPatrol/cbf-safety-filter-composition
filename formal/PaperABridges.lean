/-
# Algebraic and analytic certificates for Paper A

The finite normal-cone results start from a conic representation and, for a
boundary point, a nonzero supporting functional. The radial results start from
the scalar interval or the differential estimates in the manuscript.
-/
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Tactic

open scoped BigOperators

namespace PaperA

section FiniteCone

variable {ι E : Type*} [AddCommGroup E] [Module ℝ E]

/-- A dependent finite set of indexed normals has a zero-sum relation with a positive entry. -/
private theorem positiveRelation {a : ι → E} {s : Finset ι}
    (hdep : ¬ LinearIndepOn ℝ a (s : Set ι)) :
    ∃ g : ι → ℝ, (∑ i ∈ s, g i • a i) = 0 ∧ ∃ i ∈ s, 0 < g i := by
  classical
  by_contra hn
  apply hdep
  refine (linearIndepOn_iff').2 ?_
  intro t g hts hsum i hi
  by_contra hne
  let z : ι → ℝ := fun j => if j ∈ t then g j else 0
  have ht : t ⊆ s := hts
  have hz : (∑ j ∈ s, z j • a j) = 0 := by
    calc
      (∑ j ∈ s, z j • a j) = ∑ j ∈ t, z j • a j := by
        symm
        exact Finset.sum_subset ht (by
          intro j _ hj
          simp [z, hj])
      _ = ∑ j ∈ t, g j • a j := Finset.sum_congr rfl (by
        intro j hj
        simp [z, hj])
      _ = 0 := hsum
  have hzi : z i = g i := by simp [z, hi]
  rcases lt_or_gt_of_ne hne with hneg | hpos
  · apply hn
    refine ⟨fun j => -z j, ?_, i, ht hi, ?_⟩
    · simp only [neg_smul, Finset.sum_neg_distrib, hz, neg_zero]
    · change 0 < -z i
      rw [hzi]
      exact neg_pos.mpr hneg
  · exact hn ⟨z, hz, i, ht hi, hzi.symm ▸ hpos⟩

/-- Any finite nonnegative conic representation admits a linearly independent support. -/
theorem sparseConicSupport (a : ι → E) (s : Finset ι) (x : E) (w : ι → ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hx : (∑ i ∈ s, w i • a i) = x) :
    ∃ t ⊆ s, ∃ c : ι → ℝ, (∀ i ∈ t, 0 ≤ c i) ∧
      (∑ i ∈ t, c i • a i) = x ∧ LinearIndepOn ℝ a (t : Set ι) := by
  classical
  induction s using Finset.strongInductionOn generalizing w
  · rename_i s ih
    by_cases hs : LinearIndepOn ℝ a (s : Set ι)
    · exact ⟨s, fun _ hi => hi, w, hw, hx, hs⟩
    · obtain ⟨g, hg, j, hj, hgj⟩ := positiveRelation hs
      let positive := s.filter (fun i => 0 < g i)
      have hnonempty : positive.Nonempty := ⟨j, Finset.mem_filter.mpr ⟨hj, hgj⟩⟩
      obtain ⟨i, hi, hmin⟩ := positive.exists_min_image (fun l => w l / g l) hnonempty
      have his : i ∈ s := (Finset.mem_filter.mp hi).1
      have hgi : 0 < g i := (Finset.mem_filter.mp hi).2
      let ratio := w i / g i
      have hr : 0 ≤ ratio := div_nonneg (hw i his) hgi.le
      let c : ι → ℝ := fun l => w l - ratio * g l
      have hc : ∀ l ∈ s, 0 ≤ c l := by
        intro l hl
        apply sub_nonneg.mpr
        by_cases hgl : 0 < g l
        · exact (le_div_iff₀ hgl).1 (hmin l (Finset.mem_filter.mpr ⟨hl, hgl⟩))
        · exact (mul_nonpos_of_nonneg_of_nonpos hr (le_of_not_gt hgl)).trans (hw l hl)
      have hci : c i = 0 := by
        dsimp [c, ratio]
        rw [div_mul_cancel₀ _ (ne_of_gt hgi), sub_self]
      have hcs : (∑ l ∈ s, c l • a l) = x := by
        simp only [c, sub_smul, mul_smul, Finset.sum_sub_distrib, ← Finset.smul_sum,
          hx, hg, smul_zero, sub_zero]
      have hce : (∑ l ∈ s.erase i, c l • a l) = x :=
        (Finset.sum_erase _ (by simp [hci])).trans hcs
      obtain ⟨t, hts, v, hv, hsum, hli⟩ :=
        ih (s.erase i) (Finset.erase_ssubset his) c
          (fun l hl => hc l (Finset.mem_of_mem_erase hl)) hce
      exact ⟨t, hts.trans (Finset.erase_subset i s), v, hv, hsum, hli⟩

/-- A nonnegative representation annihilated by a supporting functional only uses its face. -/
private theorem filterToFace (a : ι → E) (s : Finset ι) (x : E) (w : ι → ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hx : (∑ i ∈ s, w i • a i) = x) (f : E →ₗ[ℝ] ℝ)
    (hf : ∀ i ∈ s, 0 ≤ f (a i)) (hfx : f x = 0) :
    (∑ i ∈ s.filter (fun i => f (a i) = 0), w i • a i) = x := by
  classical
  have hfSum : (∑ i ∈ s, w i * f (a i)) = 0 := by
    simpa only [map_sum, map_smul, smul_eq_mul, hfx] using congrArg f hx
  have hzero : ∀ i ∈ s, w i * f (a i) = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg (fun i hi => mul_nonneg (hw i hi) (hf i hi))).1 hfSum
  refine (Finset.sum_subset (Finset.filter_subset _ _) ?_).trans hx
  intro i hi hi'
  have hne : f (a i) ≠ 0 := fun h => hi' (Finset.mem_filter.mpr ⟨hi, h⟩)
  have hwi : w i = 0 := (mul_eq_zero.mp (hzero i hi)).resolve_right hne
  rw [hwi, zero_smul]

/-- An independent support in a chosen normal subspace has size at most its rank. -/
theorem independentSupportRank [FiniteDimensional ℝ E] (a : ι → E) (t : Finset ι)
    (hli : LinearIndepOn ℝ a (t : Set ι)) (W : Submodule ℝ E)
    (hW : ∀ i ∈ t, a i ∈ W) : t.card ≤ Module.finrank ℝ W := by
  classical
  let lifted : ↥t → W := fun i => ⟨a i, hW i i.property⟩
  have hLifted : LinearIndependent ℝ lifted := by
    apply LinearIndependent.of_comp W.subtype
    change LinearIndependent ℝ (fun i : ↥t => a i)
    exact hli
  simpa using hLifted.fintype_card_le_finrank

/-- Boundary-supported stationarity has an independent witness of size at most dimension minus one. -/
theorem criticalSupportBelowDimension [FiniteDimensional ℝ E] (a : ι → E)
    (s : Finset ι) (x : E) (w : ι → ℝ) (hw : ∀ i ∈ s, 0 ≤ w i)
    (hx : (∑ i ∈ s, w i • a i) = x) (f : E →ₗ[ℝ] ℝ) (hn : f ≠ 0)
    (hf : ∀ i ∈ s, 0 ≤ f (a i)) (hfx : f x = 0) :
    ∃ t ⊆ s, ∃ c : ι → ℝ, (∀ i ∈ t, 0 ≤ c i) ∧
      (∑ i ∈ t, c i • a i) = x ∧
      LinearIndepOn ℝ a (t : Set ι) ∧ (∀ i ∈ t, f (a i) = 0) ∧
      t.card ≤ Module.finrank ℝ E - 1 := by
  classical
  let face := s.filter (fun i => f (a i) = 0)
  obtain ⟨t, ht, c, hc, hsum, hli⟩ :=
    sparseConicSupport a face x w (fun i hi => hw i ((Finset.mem_filter.mp hi).1))
      (filterToFace a s x w hw hx f hf hfx)
  have hface : ∀ i ∈ t, f (a i) = 0 := fun i hi => (Finset.mem_filter.mp (ht hi)).2
  have htKer : t.card ≤ Module.finrank ℝ f.ker := by
    exact independentSupportRank a t hli f.ker
      (fun i hi => LinearMap.mem_ker.mpr (hface i hi))
  have hker : f.ker < ⊤ := lt_top_iff_ne_top.mpr (fun h => hn (LinearMap.ker_eq_top.mp h))
  have hdim : Module.finrank ℝ f.ker < Module.finrank ℝ E := by
    simpa using Submodule.finrank_lt_finrank_of_lt hker
  refine ⟨t, ht.trans (Finset.filter_subset _ _), c, hc, hsum, hli, hface, ?_⟩
  omega

/-- Screening out low-order stationary supports rules out a boundary stationary representation. -/
theorem lowOrderScreening [FiniteDimensional ℝ E] (a : ι → E) (s : Finset ι)
    (x : E) (exclude : ∀ t ⊆ s, t.card ≤ Module.finrank ℝ E - 1 →
      ∀ c : ι → ℝ, (∀ i ∈ t, 0 ≤ c i) → (∑ i ∈ t, c i • a i) ≠ x)
    (f : E →ₗ[ℝ] ℝ) (hn : f ≠ 0) (hf : ∀ i ∈ s, 0 ≤ f (a i)) (hfx : f x = 0) :
    ¬ ∃ w : ι → ℝ, (∀ i ∈ s, 0 ≤ w i) ∧ (∑ i ∈ s, w i • a i) = x := by
  rintro ⟨w, hw, hx⟩
  obtain ⟨t, ht, c, hc, hsum, _, _, hcard⟩ :=
    criticalSupportBelowDimension a s x w hw hx f hn hf hfx
  exact exclude t ht hcard c hc hsum

/-- Restrict screening to the smaller of the face rank bound and the ambient dimension minus one. -/
theorem lowOrderScreeningAtRank [FiniteDimensional ℝ E] (a : ι → E) (s : Finset ι)
    (x : E) (f : E →ₗ[ℝ] ℝ) (hn : f ≠ 0) (hf : ∀ i ∈ s, 0 ≤ f (a i)) (hfx : f x = 0)
    (W : Submodule ℝ E) (r : ℕ) (hRank : Module.finrank ℝ W ≤ r)
    (hW : ∀ i ∈ s, f (a i) = 0 → a i ∈ W)
    (exclude : ∀ t ⊆ s, t.card ≤ min r (Module.finrank ℝ E - 1) →
      ∀ c : ι → ℝ, (∀ i ∈ t, 0 ≤ c i) → (∑ i ∈ t, c i • a i) ≠ x) :
    ¬ ∃ w : ι → ℝ, (∀ i ∈ s, 0 ≤ w i) ∧ (∑ i ∈ s, w i • a i) = x := by
  rintro ⟨w, hw, hx⟩
  obtain ⟨t, ht, c, hc, hsum, hli, hface, hcard⟩ :=
    criticalSupportBelowDimension a s x w hw hx f hn hf hfx
  have htRank := independentSupportRank a t hli W (fun i hi => hW i (ht hi) (hface i hi))
  exact exclude t ht (le_min (htRank.trans hRank) hcard) c hc hsum

end FiniteCone

/-- Multiplication by a positive constant leaves the scalar feasible row unchanged. -/
theorem positiveScalingPreservesRow (scale slope speed residual : ℝ) (hs : 0 < scale) :
    0 ≤ (scale * slope) * speed + scale * residual ↔ 0 ≤ slope * speed + residual := by
  rw [show (scale * slope) * speed + scale * residual = scale * (slope * speed + residual) by ring]
  exact mul_nonneg_iff_of_pos_left hs

/-- The lower endpoint alone determines an upper rate bound for an interval projection. -/
theorem intervalProjectionRate (lo hi nominal limit : ℝ) (hlo : lo ≤ hi) (hn : nominal ≤ limit) :
    min hi (max nominal lo) ≤ limit ↔ lo ≤ limit := by
  constructor
  · exact fun h => (le_min hlo (le_max_right _ _)).trans h
  · exact fun h => (min_le_right _ _).trans (max_le hn h)

/-- The proper-subfamily numerator has the analytic gap used before correcting the radius. -/
theorem properNumeratorBound (m count s cutoff forcing : ℝ) (hm : 2 ≤ m)
    (hcount : 1 ≤ count) (hproper : count ≤ m - 1) (hcut : cutoff ≤ 1)
    (hs : 1 / 4 - 1 / (4 * m) ≤ s) :
    cutoff * forcing - (3 / 4 - 1 / m) - s + cutoff * ((count - 1) / m) ≤
      cutoff * forcing - 3 / (4 * m) := by
  have hm0 : 0 < m := by linarith
  have hcoef : 0 ≤ (count - 1) / m := div_nonneg (by linarith) hm0.le
  have hscale := mul_le_mul_of_nonneg_right hcut hcoef
  rw [one_mul] at hscale
  have hcard : (count - 1) / m ≤ 1 - 2 / m := by
    calc
      (count - 1) / m ≤ (m - 2) / m := (div_le_div_iff_of_pos_right hm0).2 (by linarith)
      _ = 1 - 2 / m := by rw [sub_div, div_self hm0.ne']
  have eqn : 2 / m = 8 * (1 / (4 * m)) := by ring
  have eqn' : 1 / m = 4 * (1 / (4 * m)) := by ring
  have eqn'' : 3 / (4 * m) = 3 * (1 / (4 * m)) := by ring
  rw [eqn] at hcard
  rw [eqn', eqn'']
  linarith

/-- The derivative of the corrected radius is uniformly negative for every proper subfamily. -/
theorem properCorrectedDrift (m speed oscillatory correction : ℝ) (hm : 0 < m)
    (hraw : speed ≤ oscillatory - 3 / (4 * m) + 1 / (8 * m))
    (hweight : 1 / 2 ≤ 1 - correction)
    (hnoise : -(correction * oscillatory) ≤ 1 / (16 * m)) :
    (1 - correction) * speed - oscillatory ≤ -1 / (4 * m) := by
  have hpos : 0 ≤ 1 - correction := by linarith
  have hspeed : speed ≤ oscillatory - 5 / (8 * m) := by
    convert hraw using 1
    ring
  have hproduct := mul_le_mul_of_nonneg_left hspeed hpos
  have hexpand : (1 - correction) * (oscillatory - 5 / (8 * m)) =
      oscillatory + (-(correction * oscillatory)) - (1 - correction) * (5 / (8 * m)) := by ring
  rw [hexpand] at hproduct
  have hgap := mul_le_mul_of_nonneg_right hweight (show 0 ≤ 5 / (8 * m) by positivity)
  have eqn : (1 / 2 : ℝ) * (5 / (8 * m)) = 5 / (16 * m) := by ring
  rw [eqn] at hgap
  have eqn' : (-1 : ℝ) / (4 * m) = -4 * (1 / (16 * m)) := by ring
  have eqn'' : (5 : ℝ) / (16 * m) = 5 * (1 / (16 * m)) := by ring
  rw [eqn''] at hgap
  rw [eqn']
  linarith only [hproduct, hgap, hnoise]

/-- The minimum of the direct and complement envelopes reaches its worst ratio at their crossing. -/
theorem supportRatioAtBreakpoint (a cap base slope j : ℝ)
    (ha : 0 < a) (hcap : 0 < cap) (hbase : 0 < base) (hs : 0 ≤ slope) (hj : 0 ≤ j) :
    min (a * j) cap / (base + slope * j) ≤ cap / (base + slope * (cap / a)) := by
  have hleft : 0 < base + slope * j := add_pos_of_pos_of_nonneg hbase (mul_nonneg hs hj)
  have hright : 0 < base + slope * (cap / a) :=
    add_pos_of_pos_of_nonneg hbase (mul_nonneg hs (div_nonneg hcap.le ha.le))
  apply (div_le_div_iff₀ hleft hright).2
  by_cases h : a * j ≤ cap
  · rw [min_eq_left h]
    have hcancel : a * (cap / a) = cap := by field_simp
    calc
      a * j * (base + slope * (cap / a)) = a * j * base + (a * (cap / a)) * slope * j := by ring
      _ ≤ cap * base + cap * slope * j := by
        rw [hcancel]
        exact add_le_add (mul_le_mul_of_nonneg_right h hbase.le) le_rfl
      _ = cap * (base + slope * j) := by ring
  · have hcross : cap / a ≤ j := (div_le_iff₀ ha).2 (by simpa [mul_comm] using le_of_not_ge h)
    rw [min_eq_right (le_of_not_ge h)]
    exact mul_le_mul_of_nonneg_left (by gcongr) hcap.le

/-- The normalized drift budget for omitted rows yields the stated uniform rate. -/
theorem omittedRowsDrift (m missing base error drift : ℝ) (hm : 0 < m)
    (hid : m * drift = -missing + base + error)
    (hbudget : base + error ≤ 19 / 20 * missing) : drift ≤ -missing / (20 * m) := by
  apply (le_div_iff₀ (show 0 < 20 * m by positivity)).2
  nlinarith only [hid, hbudget]

/-- The difference of two radial solutions with the same angular forcing decays exactly. -/
theorem radialDifference (e : ℝ → ℝ) (he : ∀ t, HasDerivAt e (-e t) t) (t : ℝ) :
    e t = Real.exp (-t) * e 0 := by
  have hp (x : ℝ) : HasDerivAt (fun z => Real.exp z * e z) 0 x := by
    convert (Real.hasDerivAt_exp x).mul (he x) using 1
    ring
  have hc : Real.exp t * e t = Real.exp 0 * e 0 :=
    is_const_of_deriv_eq_zero (fun x => (hp x).differentiableAt) (fun x => (hp x).deriv) t 0
  rw [Real.exp_zero, one_mul] at hc
  rw [Real.exp_neg, ← hc, ← mul_assoc, inv_mul_cancel₀ (Real.exp_ne_zero t), one_mul]

/-- At angular speed one, the return after one revolution has transverse factor exp(-2 pi). -/
theorem periodicTransverseReturn (e : ℝ → ℝ) (he : ∀ t, HasDerivAt e (-e t) t) :
    e (2 * Real.pi) = Real.exp (-(2 * Real.pi)) * e 0 :=
  radialDifference e he (2 * Real.pi)

#print axioms sparseConicSupport
#print axioms independentSupportRank
#print axioms criticalSupportBelowDimension
#print axioms lowOrderScreening
#print axioms lowOrderScreeningAtRank
#print axioms positiveScalingPreservesRow
#print axioms intervalProjectionRate
#print axioms properNumeratorBound
#print axioms properCorrectedDrift
#print axioms supportRatioAtBreakpoint
#print axioms omittedRowsDrift
#print axioms periodicTransverseReturn

end PaperA
