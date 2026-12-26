/-!
# Formal Verification of the Continuous Transition Message-Passing Calculus

Machine-checked proofs in Lean 4 (zero `sorry`, zero external dependencies) for
*Structured Variational Message Passing for Online Identification and Uncertainty-Aware Control*
by Albert Podusenko and Thijs van de Laar.

## Verified Propositions & Identities
1. **Contraction Symmetry, Positive Semidefiniteness, & Matrix Expectations (Lemma 1):**
   - `U_isSymm`, `Q_isSymm`: exact symmetry of input precision `U(W, V_θ)` and output covariance `Q(S, V_θ)`.
   - `U_isPSD_factorized`, `Q_isPSD_factorized`: non-negativity `vᵀ U v ≥ 0` and `vᵀ Q(S) v ≥ 0`
     for arbitrary dimensions `dy, dx, dθ`.
   - `quad_input_pointwise`, `quad_output_pointwise`, `predictive_cov_interaction`:
     exact quadratic matrix decompositions `(A + ΔK(δ))ᵀ W (A + ΔK(δ))` and `(A + ΔK(δ)) S (A + ΔK(δ))ᵀ`
     and state–parameter predictive covariance interaction `Q(V_x, V_θ)`.
2. **Inversion-Free Schur Closure & Companion-Noise-Free VAR(p) (Proposition 1 & Corollary 1):**
   - `backward_precision_isSymm`, `schur_precision_equivalence`:
     symmetry and exactness of `T_y = W - W (R_y + W)⁻¹ W` without `R_y⁻¹` or `A⁻¹`.
   - `var_companion_top_block`, `var_companion_lag_row`, `var_companion_lag_col`, `var_companion_isSymm`:
     exact rank-`d` block structure of companion covariance `blkdiag(Σ, 0)` with zero noise on deterministic lag wires.
   - `SecondMoment_isSymm`, `wishart_inv_scale_acc`: symmetry and exact additivity of canonical Wishart updates.
3. **Exact Endpoint-Factorization Gap (Proposition 2):**
   - `mean_field_stationary_iff_joint`: converged endpoint mean-field equations hold if and only if
     `(m_y, m_x)` solves the joint structured Gaussian linear system.
   - `mean_field_unique_eq_structured`: block Gaussian Schur elimination proves `m^MF = m^S`.
   - `factorization_gap_R`, `factorization_gap_eta`: exact general affine parameter-message gaps.
   - `factorization_gap_kronecker_R`, `factorization_gap_kronecker_eta`: exact Kronecker specialization
     `R_θ^S - R_θ^MF = (V_x^S - V_x^MF) ⊗ W` and `η_θ^S - η_θ^MF = vec(W V_yx^S)`.
4. **Linear-Response Missing-Information Calibration (Proposition 3):**
   - `linear_response_unique`: fixed-point sensitivity `(I - J) S = V_c ⟹ S = (I - J)⁻¹ V_c`.
   - `linear_response_recovers_exact_schur`: for any block-Gaussian precision `[[R_ss, -R_sθ], [-R_θs, R_θθ]]`,
     with VMP sweep Jacobian `J = V_c R_θs R_ss⁻¹ R_sθ` and `V_c = R_θθ⁻¹`, `(I - J) V_marg = V_c`,
     proving `V_LR` equals the exact Schur-complement marginal posterior covariance `(R_θθ - R_θs R_ss⁻¹ R_sθ)⁻¹`.
   - `linear_response_perturbation`: exact Jacobian perturbation identity
     `(I - J') (V' - V_LR) = ΔJ V_LR`.
5. **Value-Convolved Backward Control Messages & Epistemic Caution (Proposition 4):**
   - `value_convolved_zero_noise`: well-posedness in the deterministic limit `Σ_t = 0` (`Σ_t + V_{t+1} = V_{t+1}`).
   - `epistemic_caution_gap`, `epistemic_caution_isPSD`, `epistemic_caution_dominates`,
     `epistemic_caution_vanishes_at_certainty`:
     `J_uu^unc - J_uu^CE = U_uu(Ω_t, V_θ) ⪰ 0`, proving positive-semidefinite epistemic action damping
     that reduces continuously to certainty-equivalent control at `V_θ = 0`.
-/

namespace CTransition

set_option linter.unusedSectionVars false

/-- Lightweight commutative ring hierarchy (zero external package dependencies). -/
class CommRing (R : Type u) extends Add R, Sub R, Mul R, Neg R, Zero R, One R where
  add_assoc : ∀ a b c : R, (a + b) + c = a + (b + c)
  add_comm  : ∀ a b : R, a + b = b + a
  zero_add  : ∀ a : R, 0 + a = a
  add_zero  : ∀ a : R, a + 0 = a
  neg_add   : ∀ a : R, (-a) + a = 0
  sub_eq_add_neg : ∀ a b : R, a - b = a + (-b)
  mul_assoc : ∀ a b c : R, (a * b) * c = a * (b * c)
  mul_comm  : ∀ a b : R, a * b = b * a
  one_mul   : ∀ a : R, 1 * a = a
  mul_one   : ∀ a : R, a * 1 = a
  left_distrib  : ∀ a b c : R, a * (b + c) = a * b + a * c
  right_distrib : ∀ a b c : R, (a + b) * c = a * c + b * c

class OrderedCommRing (R : Type u) extends CommRing R, LE R where
  le_refl    : ∀ a : R, a ≤ a
  le_trans   : ∀ a b c : R, a ≤ b → b ≤ c → a ≤ c
  add_le_add : ∀ a b c d : R, a ≤ b → c ≤ d → a + c ≤ b + d
  sq_nonneg  : ∀ a : R, (0 : R) ≤ a * a

section RingLemmas
variable {R : Type u} [CommRing R]

theorem add_neg (a : R) : a + (-a) = 0 := by
  rw [CommRing.add_comm, CommRing.neg_add]

theorem sub_self (a : R) : a - a = 0 := by
  rw [CommRing.sub_eq_add_neg, add_neg]

theorem neg_zero : -(0 : R) = 0 := by
  have h := CommRing.neg_add (0 : R)
  rw [CommRing.add_zero] at h
  exact h

theorem sub_zero (a : R) : a - 0 = a := by
  rw [CommRing.sub_eq_add_neg, neg_zero, CommRing.add_zero]

theorem neg_neg (a : R) : -(-a) = a := by
  have h : (-(-a)) + (-a) = a + (-a) := by
    rw [CommRing.neg_add, add_neg]
  have h2 : ((-(-a)) + (-a)) + a = (a + (-a)) + a := congrArg (fun x => x + a) h
  rw [CommRing.add_assoc, CommRing.neg_add, CommRing.add_zero, add_neg, CommRing.zero_add] at h2
  exact h2

theorem zero_mul (a : R) : (0 : R) * a = 0 := by
  have h : (0 : R) * a + (0 : R) * a = (0 : R) * a + 0 := by
    rw [← CommRing.right_distrib, CommRing.zero_add, CommRing.add_zero]
  have h2 : (-((0 : R) * a)) + ((0 : R) * a + (0 : R) * a) = (-((0 : R) * a)) + ((0 : R) * a + 0) :=
    congrArg (fun x => (-((0 : R) * a)) + x) h
  rw [← CommRing.add_assoc, CommRing.neg_add, CommRing.zero_add, CommRing.add_zero, CommRing.neg_add] at h2
  exact h2

theorem mul_zero (a : R) : a * (0 : R) = 0 := by
  rw [CommRing.mul_comm, zero_mul]

theorem mul_neg (a b : R) : a * (-b) = -(a * b) := by
  have h : a * b + a * (-b) = 0 := by
    rw [← CommRing.left_distrib, add_neg, mul_zero]
  have h2 : (-(a * b)) + (a * b + a * (-b)) = (-(a * b)) + 0 :=
    congrArg (fun x => (-(a * b)) + x) h
  rw [← CommRing.add_assoc, CommRing.neg_add, CommRing.zero_add, CommRing.add_zero] at h2
  exact h2

theorem neg_mul (a b : R) : (-a) * b = -(a * b) := by
  rw [CommRing.mul_comm, mul_neg, CommRing.mul_comm]

theorem mul_sub (a b c : R) : a * (b - c) = a * b - a * c := by
  rw [CommRing.sub_eq_add_neg, CommRing.left_distrib, mul_neg, ← CommRing.sub_eq_add_neg]

theorem sub_mul (a b c : R) : (a - b) * c = a * c - b * c := by
  rw [CommRing.sub_eq_add_neg, CommRing.right_distrib, neg_mul, ← CommRing.sub_eq_add_neg]

theorem neg_add_distrib (a b : R) : -(a + b) = (-a) + (-b) := by
  have h : (a + b) + ((-a) + (-b)) = 0 := by
    rw [CommRing.add_assoc, ← CommRing.add_assoc b (-a) (-b), CommRing.add_comm b (-a),
        CommRing.add_assoc (-a) b (-b), add_neg, CommRing.add_zero, add_neg]
  have h2 : (-(a + b)) + ((a + b) + ((-a) + (-b))) = (-(a + b)) + 0 :=
    congrArg (fun x => (-(a + b)) + x) h
  rw [← CommRing.add_assoc, CommRing.neg_add, CommRing.zero_add, CommRing.add_zero] at h2
  exact h2.symm

theorem neg_sub (a b : R) : -(a - b) = (-a) + b := by
  rw [CommRing.sub_eq_add_neg, neg_add_distrib, neg_neg]

theorem add_sub_cancel_right (a b : R) : (a + b) - b = a := by
  rw [CommRing.sub_eq_add_neg, CommRing.add_assoc, add_neg, CommRing.add_zero]

theorem add_sub_cancel_left (a b : R) : (a + b) - a = b := by
  rw [CommRing.add_comm a b, add_sub_cancel_right]

theorem sub_add_cancel (a b : R) : (a - b) + b = a := by
  rw [CommRing.sub_eq_add_neg, CommRing.add_assoc, CommRing.neg_add, CommRing.add_zero]

theorem sub_sub_eq_sub_add (a b c : R) : a - (b + c) = (a - b) - c := by
  rw [CommRing.sub_eq_add_neg, neg_add_distrib, ← CommRing.add_assoc,
      ← CommRing.sub_eq_add_neg, ← CommRing.sub_eq_add_neg]

theorem sub_sub_self_cancel (a b : R) : a - (a - b) = b := by
  rw [CommRing.sub_eq_add_neg a (a - b), neg_sub, ← CommRing.add_assoc, add_neg, CommRing.zero_add]

theorem eq_of_sub_eq_zero (a b : R) (h : a - b = 0) : a = b := by
  have h2 := congrArg (fun x => x + b) h
  rw [sub_add_cancel, CommRing.zero_add] at h2
  exact h2

end RingLemmas

/-! ## Finite Sums, Vectors, and Matrices -/

def finSum {R : Type u} [CommRing R] : (n : Nat) → (Fin n → R) → R
  | 0, _ => 0
  | n + 1, f => finSum n (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) + f ⟨n, Nat.lt_succ_self n⟩

section FinSumLemmas
variable {R : Type u} [CommRing R]

theorem finSum_zero_fn (n : Nat) : finSum n (fun _ : Fin n => (0 : R)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp [finSum, ih, CommRing.add_zero]

theorem finSum_add (n : Nat) (f g : Fin n → R) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => simp [finSum, CommRing.add_zero]
  | succ k ih =>
    simp only [finSum]
    rw [ih]
    rw [CommRing.add_assoc (finSum k _) (finSum k _) (f _ + g _)]
    rw [← CommRing.add_assoc (finSum k _) (f _) (g _)]
    rw [CommRing.add_comm (finSum k _) (f _)]
    rw [CommRing.add_assoc (f _) (finSum k _) (g _)]
    rw [← CommRing.add_assoc]

theorem finSum_neg (n : Nat) (f : Fin n → R) :
    finSum n (fun i => -f i) = -finSum n f := by
  induction n with
  | zero => simp [finSum, neg_zero]
  | succ k ih => simp [finSum, ih, neg_add_distrib]

theorem finSum_sub (n : Nat) (f g : Fin n → R) :
    finSum n (fun i => f i - g i) = finSum n f - finSum n g := by
  have h : (fun i => f i - g i) = (fun i => f i + (-g i)) := by
    funext i; exact CommRing.sub_eq_add_neg (f i) (g i)
  rw [h, finSum_add, finSum_neg, ← CommRing.sub_eq_add_neg]

theorem finSum_mul_left (n : Nat) (c : R) (f : Fin n → R) :
    c * finSum n f = finSum n (fun i => c * f i) := by
  induction n with
  | zero => simp [finSum, mul_zero]
  | succ k ih => simp [finSum, CommRing.left_distrib, ih]

theorem finSum_mul_right (n : Nat) (f : Fin n → R) (c : R) :
    finSum n f * c = finSum n (fun i => f i * c) := by
  induction n with
  | zero => simp [finSum, zero_mul]
  | succ k ih => simp [finSum, CommRing.right_distrib, ih]

theorem finSum_comm (m n : Nat) (f : Fin m → Fin n → R) :
    finSum m (fun i => finSum n (fun j => f i j)) =
    finSum n (fun j => finSum m (fun i => f i j)) := by
  induction m with
  | zero => simp [finSum, finSum_zero_fn]
  | succ k ih =>
    simp only [finSum]
    rw [ih, ← finSum_add]

theorem finSum_nonneg {R : Type u} [OrderedCommRing R] (n : Nat) (f : Fin n → R)
    (hf : ∀ i, (0 : R) ≤ f i) : (0 : R) ≤ finSum n f := by
  induction n with
  | zero => exact OrderedCommRing.le_refl 0
  | succ k ih =>
    simp only [finSum]
    have h0 : (0 : R) + 0 ≤ finSum k (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) + f ⟨k, Nat.lt_succ_self k⟩ :=
      OrderedCommRing.add_le_add 0 _ 0 _
        (ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => hf _))
        (hf ⟨k, Nat.lt_succ_self k⟩)
    rw [CommRing.add_zero] at h0
    exact h0

end FinSumLemmas

abbrev Vec (n : Nat) (R : Type u) := Fin n → R
abbrev Mat (m n : Nat) (R : Type u) := Fin m → Fin n → R

section MatrixOps
variable {R : Type u} [CommRing R]

def vAdd {n : Nat} (x y : Vec n R) : Vec n R := fun i => x i + y i
def vSub {n : Nat} (x y : Vec n R) : Vec n R := fun i => x i - y i
def vNeg {n : Nat} (x : Vec n R) : Vec n R := fun i => -x i
def vZero (n : Nat) : Vec n R := fun _ => 0

def mAdd {m n : Nat} (A B : Mat m n R) : Mat m n R := fun i j => A i j + B i j
def mSub {m n : Nat} (A B : Mat m n R) : Mat m n R := fun i j => A i j - B i j
def mNeg {m n : Nat} (A : Mat m n R) : Mat m n R := fun i j => -A i j
def mScale {m n : Nat} (c : R) (A : Mat m n R) : Mat m n R := fun i j => c * A i j
def mZero (m n : Nat) : Mat m n R := fun _ _ => 0
def mEye (n : Nat) : Mat n n R := fun i j => if i = j then 1 else 0
def trp {m n : Nat} (A : Mat m n R) : Mat n m R := fun i j => A j i

def dot {n : Nat} (x y : Vec n R) : R := finSum n (fun i => x i * y i)
def mulVec {m n : Nat} (A : Mat m n R) (x : Vec n R) : Vec m R :=
  fun i => finSum n (fun j => A i j * x j)
def mMul {m k n : Nat} (A : Mat m k R) (B : Mat k n R) : Mat m n R :=
  fun i j => finSum k (fun r => A i r * B r j)
def outer {m n : Nat} (x : Vec m R) (y : Vec n R) : Mat m n R :=
  fun i j => x i * y j
def trace {n : Nat} (A : Mat n n R) : R := finSum n (fun i => A i i)
def quadForm {n : Nat} (v : Vec n R) (A : Mat n n R) : R := dot v (mulVec A v)

def IsSymm {n : Nat} (A : Mat n n R) : Prop := trp A = A
def IsPSD {R : Type u} [OrderedCommRing R] {n : Nat} (A : Mat n n R) : Prop :=
  ∀ v : Vec n R, (0 : R) ≤ quadForm v A

theorem trp_trp {m n : Nat} (A : Mat m n R) : trp (trp A) = A := rfl
theorem trp_add {m n : Nat} (A B : Mat m n R) : trp (mAdd A B) = mAdd (trp A) (trp B) := rfl
theorem trp_sub {m n : Nat} (A B : Mat m n R) : trp (mSub A B) = mSub (trp A) (trp B) := rfl

theorem vAdd_comm {n : Nat} (x y : Vec n R) : vAdd x y = vAdd y x := by
  funext i; exact CommRing.add_comm _ _

theorem vAdd_sub_cancel_left {n : Nat} (x y : Vec n R) : vSub (vAdd x y) x = y := by
  funext i; exact add_sub_cancel_left _ _

theorem vAdd_sub_cancel_right {n : Nat} (x y : Vec n R) : vSub (vAdd x y) y = x := by
  funext i; exact add_sub_cancel_right _ _

theorem vSub_add_cancel {n : Nat} (x y : Vec n R) : vAdd (vSub x y) y = x := by
  funext i; exact sub_add_cancel _ _

theorem vEq_of_vSub_eq_zero {n : Nat} (x y : Vec n R) (h : vSub x y = vZero n) : x = y := by
  funext i
  exact eq_of_sub_eq_zero (x i) (y i) (congrFun h i)

theorem mAdd_assoc {m n : Nat} (A B C : Mat m n R) :
    mAdd (mAdd A B) C = mAdd A (mAdd B C) := by
  funext i j; exact CommRing.add_assoc _ _ _

theorem mAdd_comm {m n : Nat} (A B : Mat m n R) : mAdd A B = mAdd B A := by
  funext i j; exact CommRing.add_comm _ _

theorem mZero_add {m n : Nat} (A : Mat m n R) : mAdd (mZero m n) A = A := by
  funext i j; exact CommRing.zero_add _

theorem mAdd_zero {m n : Nat} (A : Mat m n R) : mAdd A (mZero m n) = A := by
  funext i j; exact CommRing.add_zero _

theorem mSub_self {m n : Nat} (A : Mat m n R) : mSub A A = mZero m n := by
  funext i j; exact sub_self _

theorem mAdd_sub_cancel_left {m n : Nat} (A B : Mat m n R) : mSub (mAdd A B) A = B := by
  funext i j; exact add_sub_cancel_left _ _

theorem mAdd_sub_cancel_right {m n : Nat} (A B : Mat m n R) : mSub (mAdd A B) B = A := by
  funext i j; exact add_sub_cancel_right _ _

theorem mSub_sub_self_cancel {m n : Nat} (A B : Mat m n R) : mSub A (mSub A B) = B := by
  funext i j; exact sub_sub_self_cancel _ _

theorem trp_outer {m n : Nat} (x : Vec m R) (y : Vec n R) :
    trp (outer x y) = outer y x := by
  funext j i; exact CommRing.mul_comm (x i) (y j)

theorem trp_mul {m k n : Nat} (A : Mat m k R) (B : Mat k n R) :
    trp (mMul A B) = mMul (trp B) (trp A) := by
  funext j i
  simp only [trp, mMul]
  have h : (fun r => A i r * B r j) = (fun r => B r j * A i r) := by
    funext r; exact CommRing.mul_comm (A i r) (B r j)
  rw [h]

theorem mMul_assoc {m k l n : Nat} (A : Mat m k R) (B : Mat k l R) (C : Mat l n R) :
    mMul (mMul A B) C = mMul A (mMul B C) := by
  funext i j
  simp only [mMul]
  have h1 : (fun s => finSum k (fun r => A i r * B r s) * C s j) =
            (fun s => finSum k (fun r => (A i r * B r s) * C s j)) := by
    funext s; exact finSum_mul_right k _ (C s j)
  have h2 : (fun r => A i r * finSum l (fun s => B r s * C s j)) =
            (fun r => finSum l (fun s => A i r * (B r s * C s j))) := by
    funext r; exact finSum_mul_left l (A i r) _
  rw [h1, h2, finSum_comm]
  congr; funext r; congr; funext s; exact CommRing.mul_assoc _ _ _

theorem mMul_add_right {m k n : Nat} (A : Mat m k R) (B C : Mat k n R) :
    mMul A (mAdd B C) = mAdd (mMul A B) (mMul A C) := by
  funext i j
  simp only [mMul, mAdd]
  have h : (fun r => A i r * (B r j + C r j)) = (fun r => A i r * B r j + A i r * C r j) := by
    funext r; exact CommRing.left_distrib _ _ _
  rw [h, finSum_add]

theorem mMul_add_left {m k n : Nat} (A B : Mat m k R) (C : Mat k n R) :
    mMul (mAdd A B) C = mAdd (mMul A C) (mMul B C) := by
  funext i j
  simp only [mMul, mAdd]
  have h : (fun r => (A i r + B i r) * C r j) = (fun r => A i r * C r j + B i r * C r j) := by
    funext r; exact CommRing.right_distrib _ _ _
  rw [h, finSum_add]

theorem mMul_sub_right {m k n : Nat} (A : Mat m k R) (B C : Mat k n R) :
    mMul A (mSub B C) = mSub (mMul A B) (mMul A C) := by
  funext i j
  simp only [mMul, mSub]
  have h : (fun r => A i r * (B r j - C r j)) = (fun r => A i r * B r j - A i r * C r j) := by
    funext r; exact mul_sub _ _ _
  rw [h, finSum_sub]

theorem mMul_sub_left {m k n : Nat} (A B : Mat m k R) (C : Mat k n R) :
    mMul (mSub A B) C = mSub (mMul A C) (mMul B C) := by
  funext i j
  simp only [mMul, mSub]
  have h : (fun r => (A i r - B i r) * C r j) = (fun r => A i r * C r j - B i r * C r j) := by
    funext r; exact sub_mul _ _ _
  rw [h, finSum_sub]

theorem mMul_zero_right {m k n : Nat} (A : Mat m k R) :
    mMul A (mZero k n) = mZero m n := by
  funext i j
  simp only [mMul, mZero]
  have h : (fun r => A i r * (0 : R)) = (fun _ => 0) := by funext r; exact mul_zero _
  rw [h, finSum_zero_fn]

theorem mMul_zero_left {m k n : Nat} (B : Mat k n R) :
    mMul (mZero m k) B = mZero m n := by
  funext i j
  simp only [mMul, mZero]
  have h : (fun r => (0 : R) * B r j) = (fun _ => 0) := by funext r; exact zero_mul _
  rw [h, finSum_zero_fn]

theorem mulVec_zero {m n : Nat} (A : Mat m n R) :
    mulVec A (vZero n) = vZero m := by
  funext i
  simp only [mulVec, vZero]
  have h : (fun j => A i j * (0 : R)) = (fun _ => 0) := by funext j; exact mul_zero _
  rw [h, finSum_zero_fn]

theorem mulVec_add {m n : Nat} (A : Mat m n R) (x y : Vec n R) :
    mulVec A (vAdd x y) = vAdd (mulVec A x) (mulVec A y) := by
  funext i
  simp only [mulVec, vAdd]
  have h : (fun j => A i j * (x j + y j)) = (fun j => A i j * x j + A i j * y j) := by
    funext j; exact CommRing.left_distrib _ _ _
  rw [h, finSum_add]

theorem mulVec_sub {m n : Nat} (A : Mat m n R) (x y : Vec n R) :
    mulVec A (vSub x y) = vSub (mulVec A x) (mulVec A y) := by
  funext i
  simp only [mulVec, vSub]
  have h : (fun j => A i j * (x j - y j)) = (fun j => A i j * x j - A i j * y j) := by
    funext j; exact mul_sub _ _ _
  rw [h, finSum_sub]

theorem mulVec_neg {m n : Nat} (A : Mat m n R) (x : Vec n R) :
    mulVec A (vNeg x) = vNeg (mulVec A x) := by
  funext i
  simp only [mulVec, vNeg]
  have h : (fun j => A i j * (-x j)) = (fun j => -(A i j * x j)) := by
    funext j; exact mul_neg _ _
  rw [h, finSum_neg]

theorem mulVec_sub_mat {m n : Nat} (A B : Mat m n R) (x : Vec n R) :
    mulVec (mSub A B) x = vSub (mulVec A x) (mulVec B x) := by
  funext i
  simp only [mulVec, mSub, vSub]
  have h : (fun j => (A i j - B i j) * x j) = (fun j => A i j * x j - B i j * x j) := by
    funext j; exact sub_mul _ _ _
  rw [h, finSum_sub]

theorem mulVec_mMul {m k n : Nat} (A : Mat m k R) (B : Mat k n R) (x : Vec n R) :
    mulVec (mMul A B) x = mulVec A (mulVec B x) := by
  funext i
  simp only [mulVec, mMul]
  have h1 : (fun j => finSum k (fun r => A i r * B r j) * x j) =
            (fun j => finSum k (fun r => (A i r * B r j) * x j)) := by
    funext j; exact finSum_mul_right k _ (x j)
  have h2 : (fun r => A i r * finSum n (fun j => B r j * x j)) =
            (fun r => finSum n (fun j => A i r * (B r j * x j))) := by
    funext r; exact finSum_mul_left n (A i r) _
  rw [h1, h2, finSum_comm]
  congr; funext r; congr; funext j; exact CommRing.mul_assoc _ _ _

theorem dot_add_right {n : Nat} (x y z : Vec n R) :
    dot x (vAdd y z) = dot x y + dot x z := by
  simp only [dot, vAdd]
  have h : (fun i => x i * (y i + z i)) = (fun i => x i * y i + x i * z i) := by
    funext i; exact CommRing.left_distrib _ _ _
  rw [h, finSum_add]

theorem dot_mulVec_trp {m n : Nat} (x : Vec m R) (M : Mat m n R) (y : Vec n R) :
    dot x (mulVec M y) = dot (mulVec (trp M) x) y := by
  simp only [dot, mulVec, trp]
  have h1 : (fun i => x i * finSum n (fun j => M i j * y j)) =
            (fun i => finSum n (fun j => x i * (M i j * y j))) := by
    funext i; exact finSum_mul_left n (x i) _
  have h2 : (fun j => finSum m (fun i => M i j * x i) * y j) =
            (fun j => finSum m (fun i => (M i j * x i) * y j)) := by
    funext j; exact finSum_mul_right m _ (y j)
  rw [h1, h2, finSum_comm]
  congr; funext j; congr; funext i
  rw [← CommRing.mul_assoc (x i) (M i j) (y j), CommRing.mul_comm (x i) (M i j)]

theorem quadForm_add {n : Nat} (v : Vec n R) (A B : Mat n n R) :
    quadForm v (mAdd A B) = quadForm v A + quadForm v B := by
  simp only [quadForm]
  have hm : mulVec (mAdd A B) v = vAdd (mulVec A v) (mulVec B v) := by
    funext i; simp only [mulVec, mAdd, vAdd]
    have h : (fun j => (A i j + B i j) * v j) = (fun j => A i j * v j + B i j * v j) := by
      funext j; exact CommRing.right_distrib _ _ _
    rw [h, finSum_add]
  rw [hm, dot_add_right]

theorem quadForm_gram {n k : Nat} (v : Vec n R) (L : Mat n k R) :
    quadForm v (mMul L (trp L)) = dot (mulVec (trp L) v) (mulVec (trp L) v) := by
  simp only [quadForm]
  rw [mulVec_mMul, dot_mulVec_trp]

theorem quadForm_gram_isPSD {R : Type u} [OrderedCommRing R] {n k : Nat} (L : Mat n k R) :
    IsPSD (mMul L (trp L)) := by
  intro v
  rw [quadForm_gram]
  exact finSum_nonneg k _ (fun a => OrderedCommRing.sq_nonneg _)

theorem quadForm_scale {n : Nat} (v : Vec n R) (c : R) (A : Mat n n R) :
    quadForm v (mScale c A) = c * quadForm v A := by
  simp only [quadForm, dot, mulVec, mScale]
  rw [finSum_mul_left]
  congr; funext i
  have h_in : (fun j => (c * A i j) * v j) = (fun j => c * (A i j * v j)) := by
    funext j; exact CommRing.mul_assoc c (A i j) (v j)
  rw [h_in, ← finSum_mul_left, ← CommRing.mul_assoc (v i) c _,
      CommRing.mul_comm (v i) c, CommRing.mul_assoc]

theorem quadForm_finSum {n m : Nat} (v : Vec n R) (A : Fin m → Mat n n R) :
    quadForm v (fun k l => finSum m (fun i => A i k l)) = finSum m (fun i => quadForm v (A i)) := by
  simp only [quadForm, dot, mulVec]
  have h1 : (fun k => v k * finSum n (fun l => finSum m (fun i => A i k l) * v l)) =
            (fun k => finSum m (fun i => v k * finSum n (fun l => A i k l * v l))) := by
    funext k
    have h_in : (fun l => finSum m (fun i => A i k l) * v l) =
                (fun l => finSum m (fun i => A i k l * v l)) := by
      funext l; exact finSum_mul_right m _ (v l)
    rw [h_in, finSum_comm, finSum_mul_left]
  rw [h1, finSum_comm]

theorem finSum_ite_eq {n : Nat} (i : Fin n) (g : Fin n → R) :
    finSum n (fun r => (if r = i then (1 : R) else 0) * g r) = g i := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ k ih =>
    simp only [finSum]
    by_cases hik : i.val < k
    · have hi_ne : (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) ≠ i :=
        fun h => Nat.ne_of_gt hik (congrArg Fin.val h)
      simp only [hi_ne, ↓reduceIte, zero_mul, CommRing.add_zero]
      let i' : Fin k := ⟨i.val, hik⟩
      have h_fn : (fun r : Fin k => (if (⟨r.val, Nat.lt_succ_of_lt r.isLt⟩ : Fin (k + 1)) = i then (1 : R) else 0) *
                    g ⟨r.val, Nat.lt_succ_of_lt r.isLt⟩) =
                  (fun r : Fin k => (if r = i' then (1 : R) else 0) * g ⟨r.val, Nat.lt_succ_of_lt r.isLt⟩) := by
        funext r
        by_cases hr : r = i'
        · subst hr
          have heq1 : (⟨i'.val, Nat.lt_succ_of_lt i'.isLt⟩ : Fin (k + 1)) = i := Fin.ext rfl
          simp only [heq1, ↓reduceIte]
        · have hne1 : (⟨r.val, Nat.lt_succ_of_lt r.isLt⟩ : Fin (k + 1)) ≠ i := by
            intro h
            have hv := congrArg Fin.val h
            exact hr (Fin.ext hv)
          simp only [hne1, hr, ↓reduceIte]
      rw [h_fn, ih i' (fun r => g ⟨r.val, Nat.lt_succ_of_lt r.isLt⟩)]
    · have hik_val : i.val = k := Nat.le_antisymm (Nat.lt_succ_iff.mp i.isLt) (Nat.not_lt.mp hik)
      have hik_eq : i = ⟨k, Nat.lt_succ_self k⟩ := Fin.ext hik_val
      subst hik_eq
      have h_top : (if (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) = ⟨k, Nat.lt_succ_self k⟩ then (1 : R) else 0) = 1 := by
        simp only [↓reduceIte]
      rw [h_top, CommRing.one_mul]
      have h_zero : (fun r : Fin k => (if (⟨r.val, Nat.lt_succ_of_lt r.isLt⟩ : Fin (k + 1)) = ⟨k, Nat.lt_succ_self k⟩ then (1 : R) else 0) *
                      g ⟨r.val, Nat.lt_succ_of_lt r.isLt⟩) = (fun _ => 0) := by
        funext r
        have hne : (⟨r.val, Nat.lt_succ_of_lt r.isLt⟩ : Fin (k + 1)) ≠ ⟨k, Nat.lt_succ_self k⟩ :=
          fun h => Nat.ne_of_lt r.isLt (congrArg Fin.val h)
        simp only [hne, ↓reduceIte, zero_mul]
      rw [h_zero, finSum_zero_fn, CommRing.zero_add]

theorem mEye_mul {m n : Nat} (A : Mat m n R) : mMul (mEye m) A = A := by
  funext i j
  simp only [mMul, mEye]
  have h : (fun r => (if i = r then (1 : R) else 0) * A r j) =
           (fun r => (if r = i then (1 : R) else 0) * A r j) := by
    funext r; by_cases hr : i = r <;> simp [hr, eq_comm]
  rw [h, finSum_ite_eq]

theorem mul_mEye {m n : Nat} (A : Mat m n R) : mMul A (mEye n) = A := by
  funext i j
  simp only [mMul, mEye]
  have h : (fun r => A i r * (if r = j then (1 : R) else 0)) =
           (fun r => (if r = j then (1 : R) else 0) * A i r) := by
    funext r; exact CommRing.mul_comm _ _
  rw [h, finSum_ite_eq]

theorem mulVec_mEye {n : Nat} (x : Vec n R) : mulVec (mEye n) x = x := by
  funext i
  simp only [mulVec, mEye]
  have h : (fun r => (if i = r then (1 : R) else 0) * x r) =
           (fun r => (if r = i then (1 : R) else 0) * x r) := by
    funext r; by_cases hr : i = r <;> simp [hr, eq_comm]
  rw [h, finSum_ite_eq]

theorem trace_trp {n : Nat} (A : Mat n n R) : trace (trp A) = trace A := rfl

theorem trace_add {n : Nat} (A B : Mat n n R) : trace (mAdd A B) = trace A + trace B := by
  simp only [trace, mAdd, finSum_add]

theorem trace_sub {n : Nat} (A B : Mat n n R) : trace (mSub A B) = trace A - trace B := by
  simp only [trace, mSub, finSum_sub]

theorem trace_mul_comm {m n : Nat} (A : Mat m n R) (B : Mat n m R) :
    trace (mMul A B) = trace (mMul B A) := by
  simp only [trace, mMul]
  rw [finSum_comm]
  congr; funext j; congr; funext i
  exact CommRing.mul_comm _ _

theorem trace_mul_outer {n : Nat} (B : Mat n n R) (δ : Vec n R) :
    trace (mMul B (outer δ δ)) = dot δ (mulVec B δ) := by
  simp only [trace, mMul, outer, dot, mulVec]
  congr; funext p
  rw [finSum_mul_left]
  congr; funext q
  rw [← CommRing.mul_assoc (B p q) (δ q) (δ p),
      CommRing.mul_comm (B p q * δ q) (δ p)]

end MatrixOps

/-! ## 1. Parameter-Uncertainty Contractions & Matrix Expectations (Lemma 1) -/

section Contractions
variable {R : Type u} [CommRing R]

/-- Input-side uncertainty precision contraction `U(W, V_θ) = ∑_{i,j} W_{ij} F_i V_θ F_jᵀ`. -/
def inputContraction {dy dx dθ : Nat} (W : Mat dy dy R) (Vθ : Mat dθ dθ R)
    (F : Fin dy → Mat dx dθ R) : Mat dx dx R :=
  fun k l =>
    finSum dy (fun i =>
      finSum dy (fun j =>
        W i j * mMul (mMul (F i) Vθ) (trp (F j)) k l))

/-- Output-side uncertainty covariance contraction `Q(S, V_θ)_{ij} = tr(F_iᵀ S F_j V_θ)`. -/
def outputContraction {dy dx dθ : Nat} (S : Mat dx dx R) (Vθ : Mat dθ dθ R)
    (F : Fin dy → Mat dx dθ R) : Mat dy dy R :=
  fun i j => trace (mMul (mMul (mMul (trp (F i)) S) (F j)) Vθ)

/-- Affine matrix perturbation `ΔK(δ)_{i,k} = (F_i δ)_k`. -/
def deltaK {dy dx dθ : Nat} (F : Fin dy → Mat dx dθ R) (δ : Vec dθ R) : Mat dy dx R :=
  fun i k => mulVec (F i) δ k

/-- Lemma 1a: `U(W, V_θ)` is symmetric whenever `W` and `V_θ` are symmetric. -/
theorem U_isSymm {dy dx dθ : Nat} (W : Mat dy dy R) (Vθ : Mat dθ dθ R)
    (F : Fin dy → Mat dx dθ R) (hW : IsSymm W) (hV : IsSymm Vθ) :
    IsSymm (inputContraction W Vθ F) := by
  funext l k
  simp only [trp, inputContraction]
  rw [finSum_comm]
  congr; funext i; congr; funext j
  have hw_ij : W j i = W i j := congrFun (congrFun hW i) j
  have h_blk : trp (mMul (mMul (F j) Vθ) (trp (F i))) = mMul (mMul (F i) Vθ) (trp (F j)) := by
    rw [trp_mul, trp_trp, trp_mul, hV, mMul_assoc]
  have h_kl : mMul (mMul (F j) Vθ) (trp (F i)) k l = mMul (mMul (F i) Vθ) (trp (F j)) l k :=
    congrFun (congrFun h_blk l) k
  rw [hw_ij, h_kl]

/-- Lemma 1b: `Q(S, V_θ)` is symmetric whenever `S` and `V_θ` are symmetric. -/
theorem Q_isSymm {dy dx dθ : Nat} (S : Mat dx dx R) (Vθ : Mat dθ dθ R)
    (F : Fin dy → Mat dx dθ R) (hS : IsSymm S) (hV : IsSymm Vθ) :
    IsSymm (outputContraction S Vθ F) := by
  funext j i
  simp only [trp, outputContraction]
  unfold IsSymm at hS hV
  rw [← trace_trp (mMul (mMul (mMul (trp (F j)) S) (F i)) Vθ)]
  rw [trp_mul, trp_mul, trp_mul, trp_trp, hS, hV]
  rw [trace_mul_comm Vθ, ← mMul_assoc]

/-- Lemma 1c: Positive semidefiniteness of `U(L_W L_Wᵀ, L_θ L_θᵀ)`. -/
theorem U_isPSD_factorized {R : Type u} [OrderedCommRing R] {dy dx dθ kw kth : Nat}
    (Lw : Mat dy kw R) (Lth : Mat dθ kth R) (F : Fin dy → Mat dx dθ R) :
    IsPSD (inputContraction (mMul Lw (trp Lw)) (mMul Lth (trp Lth)) F) := by
  intro v
  let G : Fin dy → Mat dx kth R := fun i => mMul (F i) Lth
  let u : Fin dy → Vec kth R := fun i => mulVec (trp (G i)) v
  have h_rewrite : inputContraction (mMul Lw (trp Lw)) (mMul Lth (trp Lth)) F =
      fun k l => finSum dy (fun i => finSum dy (fun j =>
        mScale (mMul Lw (trp Lw) i j) (mMul (G i) (trp (G j))) k l)) := by
    funext k l
    simp only [inputContraction, mScale, G]
    congr; funext i; congr; funext j
    have hm : mMul (mMul (F i) (mMul Lth (trp Lth))) (trp (F j)) =
              mMul (mMul (F i) Lth) (trp (mMul (F j) Lth)) := by
      rw [← mMul_assoc (F i) Lth (trp Lth), mMul_assoc (mMul (F i) Lth) (trp Lth) (trp (F j)), ← trp_mul]
    rw [hm]
  rw [h_rewrite, quadForm_finSum]
  have h_inner : (fun i => quadForm v (fun k l => finSum dy (fun j =>
      mScale (mMul Lw (trp Lw) i j) (mMul (G i) (trp (G j))) k l))) =
      (fun i => finSum dy (fun j => mMul Lw (trp Lw) i j * dot (u i) (u j))) := by
    funext i
    rw [quadForm_finSum]
    congr; funext j
    rw [quadForm_scale]
    congr 1
    simp only [quadForm, u]
    rw [mulVec_mMul, dot_mulVec_trp]
  rw [h_inner]
  have h_pull_b : finSum dy (fun i => finSum dy (fun j => mMul Lw (trp Lw) i j * dot (u i) (u j))) =
      finSum kth (fun b => quadForm (fun i => u i b) (mMul Lw (trp Lw))) := by
    apply Eq.trans (b := finSum dy (fun i => finSum kth (fun b => u i b * finSum dy (fun j => mMul Lw (trp Lw) i j * u j b))))
    · congr; funext i
      have hj : (fun j => mMul Lw (trp Lw) i j * dot (u i) (u j)) =
                (fun j => finSum kth (fun b => u i b * (mMul Lw (trp Lw) i j * u j b))) := by
        funext j
        simp only [dot]
        rw [finSum_mul_left]
        congr; funext b
        rw [← CommRing.mul_assoc (mMul Lw (trp Lw) i j) (u i b) (u j b),
            CommRing.mul_comm (mMul Lw (trp Lw) i j) (u i b),
            CommRing.mul_assoc (u i b)]
      rw [hj, finSum_comm]
      congr; funext b
      rw [← finSum_mul_left]
    · rw [finSum_comm]
      rfl
  rw [h_pull_b]
  exact finSum_nonneg kth _ (fun b => quadForm_gram_isPSD Lw (fun i => u i b))

/-- Lemma 1d: Positive semidefiniteness of `Q(L_S L_Sᵀ, L_θ L_θᵀ)`. -/
theorem Q_isPSD_factorized {R : Type u} [OrderedCommRing R] {dy dx dθ ks kth : Nat}
    (Ls : Mat dx ks R) (Lth : Mat dθ kth R) (F : Fin dy → Mat dx dθ R) :
    IsPSD (outputContraction (mMul Ls (trp Ls)) (mMul Lth (trp Lth)) F) := by
  intro v
  let M : Fin dy → Mat ks kth R := fun i => mMul (mMul (trp Ls) (F i)) Lth
  have h_entry : ∀ i j, outputContraction (mMul Ls (trp Ls)) (mMul Lth (trp Lth)) F i j =
      finSum kth (fun b => finSum ks (fun a => M i a b * M j a b)) := by
    intro i j
    simp only [outputContraction]
    have h_cyc : trace (mMul (mMul (mMul (trp (F i)) (mMul Ls (trp Ls))) (F j)) (mMul Lth (trp Lth))) =
                 trace (mMul (trp (M i)) (M j)) := by
      rw [← mMul_assoc _ Lth (trp Lth), trace_mul_comm _ (trp Lth)]
      have h_ass : mMul (trp Lth) (mMul (mMul (mMul (trp (F i)) (mMul Ls (trp Ls))) (F j)) Lth) =
                   mMul (trp (M i)) (M j) := by
        simp only [M, trp_mul, trp_trp]
        rw [← mMul_assoc (trp (F i)) Ls (trp Ls),
            mMul_assoc (mMul (trp (F i)) Ls) (trp Ls) (F j),
            mMul_assoc (mMul (trp (F i)) Ls) (mMul (trp Ls) (F j)) Lth,
            ← mMul_assoc (trp Lth) (mMul (trp (F i)) Ls) _,
            ← mMul_assoc (trp Lth) (trp (F i)) Ls]
      rw [h_ass]
    rw [h_cyc]
    rfl
  have h_sum_sq : quadForm v (outputContraction (mMul Ls (trp Ls)) (mMul Lth (trp Lth)) F) =
      finSum kth (fun b => finSum ks (fun a =>
        (finSum dy (fun i => v i * M i a b)) * (finSum dy (fun j => v j * M j a b)))) := by
    simp only [quadForm, dot, mulVec]
    apply Eq.trans (b := finSum dy (fun i => finSum kth (fun b => finSum ks (fun a =>
            (v i * M i a b) * finSum dy (fun j => v j * M j a b)))))
    · congr; funext i
      have hj : (fun j => outputContraction (mMul Ls (trp Ls)) (mMul Lth (trp Lth)) F i j * v j) =
                (fun j => finSum kth (fun b => finSum ks (fun a => M i a b * (v j * M j a b)))) := by
        funext j
        rw [h_entry i j, finSum_mul_right]
        congr; funext b; rw [finSum_mul_right]; congr; funext a
        rw [CommRing.mul_assoc (M i a b) (M j a b) (v j), CommRing.mul_comm (M j a b) (v j)]
      rw [hj, finSum_comm, finSum_mul_left]
      congr; funext b
      rw [finSum_comm, finSum_mul_left]
      congr; funext a
      rw [← finSum_mul_left, ← CommRing.mul_assoc (v i) (M i a b) _]
    · rw [finSum_comm]
      congr; funext b
      rw [finSum_comm]
      congr; funext a
      rw [← finSum_mul_right]
  rw [h_sum_sq]
  exact finSum_nonneg kth _ (fun b => finSum_nonneg ks _ (fun a => OrderedCommRing.sq_nonneg _))

theorem inputContraction_zero_V {dy dx dθ : Nat} (W : Mat dy dy R) (F : Fin dy → Mat dx dθ R) :
    inputContraction W (mZero dθ dθ) F = mZero dx dx := by
  funext k l
  simp only [inputContraction, mZero]
  have hi : (fun i : Fin dy => finSum dy (fun j => W i j * mMul (mMul (F i) (mZero dθ dθ)) (trp (F j)) k l)) =
            (fun _ => 0) := by
    funext i
    have hj : (fun j : Fin dy => W i j * mMul (mMul (F i) (mZero dθ dθ)) (trp (F j)) k l) = (fun _ => 0) := by
      funext j
      rw [mMul_zero_right, mMul_zero_left]
      simp [mZero, mul_zero]
    rw [hj, finSum_zero_fn]
  rw [hi, finSum_zero_fn]

theorem outputContraction_add_S {dy dx dθ : Nat} (S1 S2 : Mat dx dx R) (Vθ : Mat dθ dθ R)
    (F : Fin dy → Mat dx dθ R) :
    outputContraction (mAdd S1 S2) Vθ F = mAdd (outputContraction S1 Vθ F) (outputContraction S2 Vθ F) := by
  funext i j
  simp only [outputContraction, mAdd]
  rw [mMul_add_right, mMul_add_left, mMul_add_left, trace_add]

/-- Lemma 1e (Quadratic Input Decomposition):
`(A + ΔK(δ))ᵀ W (A + ΔK(δ)) = Aᵀ W A + Aᵀ W ΔK(δ) + ΔK(δ)ᵀ W A + U(W, δ δᵀ)`. -/
theorem quad_input_pointwise {dy dx dθ : Nat} (A : Mat dy dx R) (W : Mat dy dy R)
    (F : Fin dy → Mat dx dθ R) (δ : Vec dθ R) :
    mMul (trp (mAdd A (deltaK F δ))) (mMul W (mAdd A (deltaK F δ))) =
    mAdd (mAdd (mMul (trp A) (mMul W A))
               (mAdd (mMul (trp A) (mMul W (deltaK F δ)))
                     (mMul (trp (deltaK F δ)) (mMul W A))))
         (inputContraction W (outer δ δ) F) := by
  rw [trp_add, mMul_add_right W, mMul_add_left, mMul_add_right (trp A), mMul_add_right (trp (deltaK F δ))]
  rw [mAdd_assoc (mMul (trp A) (mMul W A)),
      ← mAdd_assoc (mMul (trp A) (mMul W (deltaK F δ))) (mMul (trp (deltaK F δ)) (mMul W A)),
      ← mAdd_assoc (mMul (trp A) (mMul W A))]
  congr 1
  funext k l
  show finSum dy (fun i => deltaK F δ i k * finSum dy (fun j => W i j * deltaK F δ j l)) =
       finSum dy (fun i => finSum dy (fun j => W i j * mMul (mMul (F i) (outer δ δ)) (trp (F j)) k l))
  have h_pull : (fun i : Fin dy => deltaK F δ i k * finSum dy (fun j => W i j * deltaK F δ j l)) =
                (fun i : Fin dy => finSum dy (fun j => deltaK F δ i k * (W i j * deltaK F δ j l))) := by
    funext i; exact finSum_mul_left dy _ _
  rw [h_pull]
  congr 1; funext i
  congr 1; funext j
  have h_delta : mMul (mMul (F i) (outer δ δ)) (trp (F j)) k l =
                 deltaK F δ i k * deltaK F δ j l := by
    have h_left : ∀ q : Fin dθ, mMul (F i) (outer δ δ) k q = deltaK F δ i k * δ q := by
      intro q
      simp only [mMul, outer, deltaK, mulVec]
      rw [finSum_mul_right]
      congr 1; funext p
      exact (CommRing.mul_assoc (F i k p) (δ p) (δ q)).symm
    show finSum dθ (fun q => mMul (F i) (outer δ δ) k q * F j l q) = deltaK F δ i k * deltaK F δ j l
    have h_q : (fun q : Fin dθ => mMul (F i) (outer δ δ) k q * F j l q) =
               (fun q : Fin dθ => deltaK F δ i k * (F j l q * δ q)) := by
      funext q
      rw [h_left q, CommRing.mul_assoc, CommRing.mul_comm (δ q) (F j l q)]
    rw [h_q, ← finSum_mul_left]
    rfl
  rw [h_delta]
  rw [← CommRing.mul_assoc (deltaK F δ i k) (W i j) _,
      CommRing.mul_comm (deltaK F δ i k) (W i j),
      CommRing.mul_assoc]

/-- Lemma 1f (Quadratic Output Decomposition):
`(A + ΔK(δ)) S (A + ΔK(δ))ᵀ = A S Aᵀ + A S ΔK(δ)ᵀ + ΔK(δ) S Aᵀ + Q(S, δ δᵀ)`. -/
theorem quad_output_pointwise {dy dx dθ : Nat} (A : Mat dy dx R) (S : Mat dx dx R)
    (F : Fin dy → Mat dx dθ R) (δ : Vec dθ R) :
    mMul (mMul (mAdd A (deltaK F δ)) S) (trp (mAdd A (deltaK F δ))) =
    mAdd (mAdd (mMul (mMul A S) (trp A))
               (mAdd (mMul (mMul A S) (trp (deltaK F δ)))
                     (mMul (mMul (deltaK F δ) S) (trp A))))
         (outputContraction S (outer δ δ) F) := by
  rw [trp_add, mMul_add_left A (deltaK F δ) S, mMul_add_left,
      mMul_add_right (mMul A S), mMul_add_right (mMul (deltaK F δ) S)]
  rw [mAdd_assoc (mMul (mMul A S) (trp A)),
      ← mAdd_assoc (mMul (mMul A S) (trp (deltaK F δ))) (mMul (mMul (deltaK F δ) S) (trp A)),
      ← mAdd_assoc (mMul (mMul A S) (trp A))]
  congr 1
  funext i j
  show mMul (mMul (deltaK F δ) S) (trp (deltaK F δ)) i j =
       trace (mMul (mMul (mMul (trp (F i)) S) (F j)) (outer δ δ))
  symm
  rw [trace_mul_outer, mulVec_mMul, mulVec_mMul, dot_mulVec_trp, trp_trp]
  simp only [dot, mulVec, mMul, deltaK, trp]
  symm
  have h1 : (fun l => finSum dx (fun k => finSum dθ (fun p => F i k p * δ p) * S k l) *
                      finSum dθ (fun q => F j l q * δ q)) =
            (fun l => finSum dx (fun k => finSum dθ (fun p => F i k p * δ p) *
                      (S k l * finSum dθ (fun q => F j l q * δ q)))) := by
    funext l
    rw [finSum_mul_right]
    congr; funext k; exact CommRing.mul_assoc _ _ _
  rw [h1, finSum_comm]
  congr; funext k
  rw [← finSum_mul_left]

/-- Lemma 1g (Predictive Covariance State–Parameter Interaction `Q(V_x, V_θ)`):
`A V_x Aᵀ + Q(m_x m_xᵀ + V_x, V_θ) = A V_x Aᵀ + Q(m_x m_xᵀ, V_θ) + Q(V_x, V_θ)`. -/
theorem predictive_cov_interaction {dy dx dθ : Nat} (A : Mat dy dx R)
    (Vx : Mat dx dx R) (mx : Vec dx R) (Vθ : Mat dθ dθ R) (F : Fin dy → Mat dx dθ R) :
    mAdd (mMul (mMul A Vx) (trp A)) (outputContraction (mAdd (outer mx mx) Vx) Vθ F) =
    mAdd (mAdd (mMul (mMul A Vx) (trp A)) (outputContraction (outer mx mx) Vθ F))
         (outputContraction Vx Vθ F) := by
  rw [outputContraction_add_S, mAdd_assoc]

end Contractions

/-! ## 2. Inversion-Free Schur Closure & Companion-Noise-Free VAR(p) (Proposition 1 & Corollary 1) -/

section Proposition1
variable {R : Type u} [CommRing R]

/-- Inversion-free backward effective precision `T_y = W - W G W`, where `G = (R_y + W)⁻¹`. -/
def backwardPrecision {dy : Nat} (W G : Mat dy dy R) : Mat dy dy R :=
  mSub W (mMul (mMul W G) W)

/-- Proposition 1a: `T_y` is symmetric whenever `W` and `G = (R_y + W)⁻¹` are symmetric. -/
theorem backward_precision_isSymm {dy : Nat} (W G : Mat dy dy R)
    (hW : IsSymm W) (hG : IsSymm G) : IsSymm (backwardPrecision W G) := by
  unfold IsSymm at hW hG ⊢
  simp only [backwardPrecision, trp_sub, trp_mul]
  rw [hW, hG, mMul_assoc]

/-- Proposition 1b (Woodbury / Schur Equivalence):
When `W` and `R_y` are invertible (`W⁻¹ W = W W⁻¹ = I`, `R_y R_y⁻¹ = I`) and `G (R_y + W) = I`,
the inversion-free formula `T_y = W - W G W` satisfies `T_y (W⁻¹ + R_y⁻¹) = I`, proving it coincides
with `(W⁻¹ + R_y⁻¹)⁻¹` while avoiding `R_y⁻¹` and `A⁻¹`. -/
theorem schur_precision_equivalence {dy : Nat} (W WInv Ry RyInv G : Mat dy dy R)
    (hWl : mMul WInv W = mEye dy) (hWr : mMul W WInv = mEye dy)
    (hRyr : mMul Ry RyInv = mEye dy) (hG : mMul G (mAdd Ry W) = mEye dy) :
    mMul (backwardPrecision W G) (mAdd WInv RyInv) = mEye dy := by
  simp only [backwardPrecision]
  have h_sum : mAdd WInv RyInv = mMul (mMul WInv (mAdd Ry W)) RyInv := by
    rw [mMul_add_right, mMul_add_left, mMul_assoc WInv Ry RyInv, hRyr, mul_mEye,
        hWl, mEye_mul]
  have h_first : mMul W (mAdd WInv RyInv) = mMul (mAdd Ry W) RyInv := by
    rw [h_sum, ← mMul_assoc W (mMul WInv (mAdd Ry W)) RyInv,
        ← mMul_assoc W WInv (mAdd Ry W), hWr, mEye_mul]
  have h_second : mMul (mMul (mMul W G) W) (mAdd WInv RyInv) = mMul W RyInv := by
    rw [mMul_assoc (mMul W G) W _, h_first,
        ← mMul_assoc (mMul W G) (mAdd Ry W) RyInv,
        mMul_assoc W G (mAdd Ry W), hG, mul_mEye]
  rw [mMul_sub_left, h_first, h_second, mMul_add_left, mAdd_sub_cancel_right, hRyr]

/-- Corollary 1: Rank-`d` companion process covariance `blkdiag(Σ, 0)` on `Fin (d + lags)`. -/
def varCompanionCov (d lags : Nat) (Sigma : Mat d d R) : Mat (d + lags) (d + lags) R :=
  fun i j =>
    if hi : i.val < d then
      if hj : j.val < d then Sigma ⟨i.val, hi⟩ ⟨j.val, hj⟩ else 0
    else 0

theorem var_companion_top_block {d lags : Nat} (Sigma : Mat d d R) (i j : Fin d) :
    varCompanionCov d lags Sigma
      ⟨i.val, Nat.lt_add_right lags i.isLt⟩
      ⟨j.val, Nat.lt_add_right lags j.isLt⟩ = Sigma i j := by
  simp [varCompanionCov, i.isLt, j.isLt]

theorem var_companion_lag_row {d lags : Nat} (Sigma : Mat d d R)
    (i j : Fin (d + lags)) (hi : d ≤ i.val) :
    varCompanionCov d lags Sigma i j = 0 := by
  have h : ¬ i.val < d := Nat.not_lt.mpr hi
  simp [varCompanionCov, h]

theorem var_companion_lag_col {d lags : Nat} (Sigma : Mat d d R)
    (i j : Fin (d + lags)) (hj : d ≤ j.val) :
    varCompanionCov d lags Sigma i j = 0 := by
  have h : ¬ j.val < d := Nat.not_lt.mpr hj
  by_cases hi : i.val < d <;> simp [varCompanionCov, hi, h]

theorem var_companion_isSymm {d lags : Nat} (Sigma : Mat d d R) (hS : IsSymm Sigma) :
    IsSymm (varCompanionCov d lags Sigma) := by
  funext j i
  simp only [trp, varCompanionCov]
  by_cases hi : i.val < d <;> by_cases hj : j.val < d <;> simp [hi, hj]
  exact (congrFun (congrFun hS ⟨i.val, hi⟩) ⟨j.val, hj⟩).symm

/-- Expected residual outer product `S = E[(y - K x)(y - K x)ᵀ]` for canonical Wishart update. -/
def wishartSecondMoment {dy dx dθ : Nat} (Eyy : Mat dy dy R) (Exx : Mat dx dx R)
    (Eyx : Mat dy dx R) (A : Mat dy dx R) (Vθ : Mat dθ dθ R) (F : Fin dy → Mat dx dθ R) :
    Mat dy dy R :=
  mAdd (mAdd (mSub Eyy (mAdd (mMul A (trp Eyx)) (mMul Eyx (trp A))))
             (mMul (mMul A Exx) (trp A)))
       (outputContraction Exx Vθ F)

theorem SecondMoment_isSymm {dy dx dθ : Nat} (Eyy : Mat dy dy R) (Exx : Mat dx dx R)
    (Eyx : Mat dy dx R) (A : Mat dy dx R) (Vθ : Mat dθ dθ R) (F : Fin dy → Mat dx dθ R)
    (hY : IsSymm Eyy) (hX : IsSymm Exx) (hV : IsSymm Vθ) :
    IsSymm (wishartSecondMoment Eyy Exx Eyx A Vθ F) := by
  simp only [IsSymm, wishartSecondMoment, trp_add, trp_sub, trp_mul, trp_trp]
  have hQ : trp (outputContraction Exx Vθ F) = outputContraction Exx Vθ F := Q_isSymm Exx Vθ F hX hV
  have hCross : mAdd (mMul Eyx (trp A)) (mMul A (trp Eyx)) =
                mAdd (mMul A (trp Eyx)) (mMul Eyx (trp A)) := mAdd_comm _ _
  have hAXA : mMul A (mMul (trp Exx) (trp A)) = mMul (mMul A Exx) (trp A) := by
    rw [hX, mMul_assoc]
  rw [hY, hCross, hAXA, hQ]

theorem wishart_inv_scale_acc {dy : Nat} (Psi0 S1 S2 : Mat dy dy R) :
    mAdd (mAdd Psi0 S1) S2 = mAdd Psi0 (mAdd S1 S2) :=
  mAdd_assoc Psi0 S1 S2

end Proposition1

/-! ## 3. Exact Endpoint-Factorization Gap (Proposition 2) -/

section Proposition2
variable {R : Type u} [CommRing R]

/-- Joint structured Gaussian linear mean equations on `(y, x)`. -/
def JointMeanEq {dy dx : Nat} (Jyy : Mat dy dy R) (Jyx : Mat dy dx R)
    (Jxy : Mat dx dy R) (Jxx : Mat dx dx R) (hy : Vec dy R) (hx : Vec dx R)
    (my : Vec dy R) (mx : Vec dx R) : Prop :=
  vAdd (mulVec Jyy my) (mulVec Jyx mx) = hy ∧
  vAdd (mulVec Jxy my) (mulVec Jxx mx) = hx

/-- Converged endpoint mean-field stationary equations `q(y) q(x)` with `Vyy = Jyy⁻¹`, `Vxx = Jxx⁻¹`. -/
def MeanFieldStationary {dy dx : Nat} (Vyy : Mat dy dy R) (Vxx : Mat dx dx R)
    (Jyx : Mat dy dx R) (Jxy : Mat dx dy R) (hy : Vec dy R) (hx : Vec dx R)
    (my : Vec dy R) (mx : Vec dx R) : Prop :=
  my = mulVec Vyy (vSub hy (mulVec Jyx mx)) ∧
  mx = mulVec Vxx (vSub hx (mulVec Jxy my))

/-- Proposition 2a: Converged endpoint mean-field stationary points satisfy the exact same linear
mean system as the joint structured Gaussian factor `q(y, x)`. -/
theorem mean_field_stationary_iff_joint {dy dx : Nat}
    (Jyy Vyy : Mat dy dy R) (Jxx Vxx : Mat dx dx R)
    (Jyx : Mat dy dx R) (Jxy : Mat dx dy R) (hy : Vec dy R) (hx : Vec dx R)
    (hJyy_l : mMul Vyy Jyy = mEye dy) (hJyy_r : mMul Jyy Vyy = mEye dy)
    (hJxx_l : mMul Vxx Jxx = mEye dx) (hJxx_r : mMul Jxx Vxx = mEye dx)
    (my : Vec dy R) (mx : Vec dx R) :
    MeanFieldStationary Vyy Vxx Jyx Jxy hy hx my mx ↔
    JointMeanEq Jyy Jyx Jxy Jxx hy hx my mx := by
  constructor
  · intro ⟨hmy, hmx⟩
    constructor
    · have h1 := congrArg (mulVec Jyy) hmy
      rw [← mulVec_mMul, hJyy_r, mulVec_mEye] at h1
      rw [h1, vSub_add_cancel]
    · have h2 := congrArg (mulVec Jxx) hmx
      rw [← mulVec_mMul, hJxx_r, mulVec_mEye] at h2
      rw [h2, vAdd_comm, vSub_add_cancel]
  · intro ⟨hj1, hj2⟩
    constructor
    · have h1 : mulVec Jyy my = vSub hy (mulVec Jyx mx) := by
        rw [← hj1, vAdd_sub_cancel_right]
      have h1' := congrArg (mulVec Vyy) h1
      rw [← mulVec_mMul, hJyy_l, mulVec_mEye] at h1'
      exact h1'
    · have h2 : mulVec Jxx mx = vSub hx (mulVec Jxy my) := by
        rw [← hj2, vAdd_sub_cancel_left]
      have h2' := congrArg (mulVec Vxx) h2
      rw [← mulVec_mMul, hJxx_l, mulVec_mEye] at h2'
      exact h2'

/-- Proposition 2b: Block Gaussian Schur elimination proves `m^MF = m^S` uniquely whenever the
diagonal block `Jyy` and Schur complement `Jxx - Jxy Jyy⁻¹ Jyx` are invertible. -/
theorem mean_field_unique_eq_structured {dy dx : Nat}
    (Jyy Vyy : Mat dy dy R) (Jxx Vxx SInv : Mat dx dx R)
    (Jyx : Mat dy dx R) (Jxy : Mat dx dy R) (hy : Vec dy R) (hx : Vec dx R)
    (hJyy_l : mMul Vyy Jyy = mEye dy) (hJyy_r : mMul Jyy Vyy = mEye dy)
    (hJxx_l : mMul Vxx Jxx = mEye dx) (hJxx_r : mMul Jxx Vxx = mEye dx)
    (hSchur : mMul SInv (mSub Jxx (mMul (mMul Jxy Vyy) Jyx)) = mEye dx)
    (my_mf : Vec dy R) (mx_mf : Vec dx R) (my_s : Vec dy R) (mx_s : Vec dx R)
    (hMF : MeanFieldStationary Vyy Vxx Jyx Jxy hy hx my_mf mx_mf)
    (hS  : JointMeanEq Jyy Jyx Jxy Jxx hy hx my_s mx_s) :
    my_mf = my_s ∧ mx_mf = mx_s := by
  have hMF_j := (mean_field_stationary_iff_joint Jyy Vyy Jxx Vxx Jyx Jxy hy hx
                  hJyy_l hJyy_r hJxx_l hJxx_r my_mf mx_mf).mp hMF
  have hS_mf := (mean_field_stationary_iff_joint Jyy Vyy Jxx Vxx Jyx Jxy hy hx
                  hJyy_l hJyy_r hJxx_l hJxx_r my_s mx_s).mpr hS
  let dy_v := vSub my_mf my_s
  let dx_v := vSub mx_mf mx_s
  have h_dy : dy_v = vNeg (mulVec (mMul Vyy Jyx) dx_v) := by
    simp only [dy_v, dx_v]
    rw [hMF.1, hS_mf.1, ← mulVec_sub, mulVec_mMul]
    have h_inner : vSub (vSub hy (mulVec Jyx mx_mf)) (vSub hy (mulVec Jyx mx_s)) =
                   vNeg (mulVec Jyx (vSub mx_mf mx_s)) := by
      funext i
      simp only [vSub, vNeg]
      have hsub : (hy i - mulVec Jyx mx_mf i) - (hy i - mulVec Jyx mx_s i) =
                  -(mulVec Jyx mx_mf i - mulVec Jyx mx_s i) := by
        rw [CommRing.sub_eq_add_neg (hy i) (mulVec Jyx mx_mf i),
            CommRing.sub_eq_add_neg (hy i) (mulVec Jyx mx_s i),
            CommRing.sub_eq_add_neg, neg_add_distrib, neg_neg,
            CommRing.add_assoc (hy i) (-mulVec Jyx mx_mf i) _,
            ← CommRing.add_assoc (-mulVec Jyx mx_mf i) (-hy i) (mulVec Jyx mx_s i),
            CommRing.add_comm (-mulVec Jyx mx_mf i) (-hy i),
            CommRing.add_assoc (-hy i) (-mulVec Jyx mx_mf i) _,
            ← CommRing.add_assoc (hy i) (-hy i) _, add_neg, CommRing.zero_add,
            CommRing.sub_eq_add_neg, neg_add_distrib, neg_neg]
      have hmv : mulVec Jyx mx_mf i - mulVec Jyx mx_s i = mulVec Jyx (vSub mx_mf mx_s) i := by
        have h := congrFun (mulVec_sub Jyx mx_mf mx_s) i
        exact h.symm
      rw [hsub, hmv]
    rw [h_inner, mulVec_neg]
  have h_eq2 : vAdd (mulVec Jxy dy_v) (mulVec Jxx dx_v) = vZero dx := by
    have hdiff : vSub (vAdd (mulVec Jxy my_mf) (mulVec Jxx mx_mf))
                      (vAdd (mulVec Jxy my_s) (mulVec Jxx mx_s)) = vSub hx hx := by
      rw [hMF_j.2, hS.2]
    have h_lhs : vSub (vAdd (mulVec Jxy my_mf) (mulVec Jxx mx_mf))
                      (vAdd (mulVec Jxy my_s) (mulVec Jxx mx_s)) =
                 vAdd (mulVec Jxy dy_v) (mulVec Jxx dx_v) := by
      funext i
      simp only [dy_v, dx_v, vSub, vAdd]
      rw [CommRing.sub_eq_add_neg, neg_add_distrib,
          CommRing.add_assoc (mulVec Jxy my_mf i) (mulVec Jxx mx_mf i) _,
          ← CommRing.add_assoc (mulVec Jxx mx_mf i) (-mulVec Jxy my_s i) _,
          CommRing.add_comm (mulVec Jxx mx_mf i) (-mulVec Jxy my_s i),
          CommRing.add_assoc (-mulVec Jxy my_s i) (mulVec Jxx mx_mf i) _,
          ← CommRing.add_assoc (mulVec Jxy my_mf i) (-mulVec Jxy my_s i) _,
          ← CommRing.sub_eq_add_neg, ← CommRing.sub_eq_add_neg]
      have h1 := congrFun (mulVec_sub Jxy my_mf my_s) i
      have h2 := congrFun (mulVec_sub Jxx mx_mf mx_s) i
      simp only [vSub] at h1 h2
      rw [← h1, ← h2]
    have h_rhs : vSub hx hx = vZero dx := by funext i; exact sub_self _
    rw [h_lhs, h_rhs] at hdiff
    exact hdiff
  have h_schur_zero : mulVec (mSub Jxx (mMul (mMul Jxy Vyy) Jyx)) dx_v = vZero dx := by
    rw [mulVec_sub_mat, mMul_assoc Jxy Vyy Jyx, mulVec_mMul]
    have h_sub : vAdd (mulVec Jxy (vNeg (mulVec (mMul Vyy Jyx) dx_v))) (mulVec Jxx dx_v) =
                 vSub (mulVec Jxx dx_v) (mulVec Jxy (mulVec (mMul Vyy Jyx) dx_v)) := by
      rw [mulVec_neg]
      funext i
      simp only [vAdd, vNeg, vSub]
      rw [CommRing.add_comm, ← CommRing.sub_eq_add_neg]
    rw [h_dy] at h_eq2
    rw [← h_sub]
    exact h_eq2
  have h_dx_zero : dx_v = vZero dx := by
    have h := congrArg (mulVec SInv) h_schur_zero
    rw [← mulVec_mMul, hSchur, mulVec_mEye, mulVec_zero] at h
    exact h
  have h_mx : mx_mf = mx_s := vEq_of_vSub_eq_zero mx_mf mx_s h_dx_zero
  have h_dy_zero : dy_v = vZero dy := by
    rw [h_dy, h_dx_zero, mulVec_zero]
    funext i; simp [vNeg, vZero, neg_zero]
  exact ⟨vEq_of_vSub_eq_zero my_mf my_s h_dy_zero, h_mx⟩

/-- Upward Gaussian natural precision message to `θ`: `R_θ = ∑_{i,j} W_{ij} F_iᵀ E[x xᵀ] F_j`. -/
def paramPrecision {dy dx dθ : Nat} (W : Mat dy dy R) (Exx : Mat dx dx R)
    (F : Fin dy → Mat dx dθ R) : Mat dθ dθ R :=
  fun p q =>
    finSum dy (fun i =>
      finSum dy (fun j =>
        W i j * mMul (mMul (trp (F i)) Exx) (F j) p q))

/-- Upward Gaussian natural information vector to `θ`:
`η_θ(p) = ∑_{i,j} W_{ij} ∑_k F_{i,k,p} (E[y xᵀ] - C E[x xᵀ]ᵀ)_{j,k}`. -/
def paramNatMean {dy dx dθ : Nat} (W : Mat dy dy R) (Exx : Mat dx dx R) (Eyx : Mat dy dx R)
    (C : Mat dy dx R) (F : Fin dy → Mat dx dθ R) : Vec dθ R :=
  let Mdiff := mSub Eyx (mMul C (trp Exx))
  fun p =>
    finSum dy (fun i =>
      finSum dy (fun j =>
        W i j * finSum dx (fun k => F i k p * Mdiff j k)))

/-- Proposition 2c (General Affine Precision Gap):
Mean outer products `m_x m_xᵀ` cancel identically between structured and endpoint mean-field updates,
leaving `R_θ^S - R_θ^MF = paramPrecision W (V_x^S - V_x^MF) F`. -/
theorem factorization_gap_R {dy dx dθ : Nat} (W : Mat dy dy R)
    (VxS VxMF : Mat dx dx R) (mx : Vec dx R) (F : Fin dy → Mat dx dθ R) :
    mSub (paramPrecision W (mAdd (outer mx mx) VxS) F)
         (paramPrecision W (mAdd (outer mx mx) VxMF) F) =
    paramPrecision W (mSub VxS VxMF) F := by
  funext p q
  simp only [mSub, paramPrecision]
  rw [← finSum_sub]
  congr; funext i
  rw [← finSum_sub]
  congr; funext j
  rw [← mul_sub]
  congr 1
  have hdiff : mSub (mAdd (outer mx mx) VxS) (mAdd (outer mx mx) VxMF) = mSub VxS VxMF := by
    funext k l
    simp only [mSub, mAdd]
    rw [CommRing.sub_eq_add_neg, neg_add_distrib,
        CommRing.add_assoc (outer mx mx k l) (VxS k l) _,
        ← CommRing.add_assoc (VxS k l) (-outer mx mx k l) _,
        CommRing.add_comm (VxS k l) (-outer mx mx k l),
        CommRing.add_assoc (-outer mx mx k l) (VxS k l) _,
        ← CommRing.add_assoc (outer mx mx k l) (-outer mx mx k l) _,
        add_neg, CommRing.zero_add, ← CommRing.sub_eq_add_neg]
  rw [← hdiff, mMul_sub_right (trp (F i)), mMul_sub_left]
  rfl

/-- Proposition 2d (General Affine Natural-Mean Gap):
When endpoint means `(m_y, m_x)` coincide, `m_y m_xᵀ` cancels identically, leaving the exact
cross-covariance term `V_yx^S` and intercept-covariance correction `-C (V_x^S - V_x^MF)ᵀ`. -/
theorem factorization_gap_eta {dy dx dθ : Nat} (W : Mat dy dy R)
    (VxS VxMF : Mat dx dx R) (VyxS : Mat dy dx R) (my : Vec dy R) (mx : Vec dx R)
    (C : Mat dy dx R) (F : Fin dy → Mat dx dθ R) :
    vSub (paramNatMean W (mAdd (outer mx mx) VxS) (mAdd (outer my mx) VyxS) C F)
         (paramNatMean W (mAdd (outer mx mx) VxMF) (outer my mx) C F) =
    paramNatMean W (mSub VxS VxMF) VyxS C F := by
  funext p
  simp only [vSub, paramNatMean]
  rw [← finSum_sub]
  congr; funext i
  rw [← finSum_sub]
  congr; funext j
  rw [← mul_sub, ← finSum_sub]
  congr 1; congr; funext k
  rw [← mul_sub]
  congr 1
  have h_exx : mSub (mAdd (outer mx mx) VxS) (mAdd (outer mx mx) VxMF) = mSub VxS VxMF := by
    funext a b
    simp only [mSub, mAdd]
    rw [CommRing.sub_eq_add_neg, neg_add_distrib,
        CommRing.add_assoc (outer mx mx a b) (VxS a b) _,
        ← CommRing.add_assoc (VxS a b) (-outer mx mx a b) _,
        CommRing.add_comm (VxS a b) (-outer mx mx a b),
        CommRing.add_assoc (-outer mx mx a b) (VxS a b) _,
        ← CommRing.add_assoc (outer mx mx a b) (-outer mx mx a b) _,
        add_neg, CommRing.zero_add, ← CommRing.sub_eq_add_neg]
  have h_trp : mSub (mMul C (trp (mAdd (outer mx mx) VxS))) (mMul C (trp (mAdd (outer mx mx) VxMF))) =
               mMul C (trp (mSub VxS VxMF)) := by
    rw [← mMul_sub_right, ← trp_sub, h_exx]
  have h_jk := congrFun (congrFun h_trp j) k
  simp only [mSub, mAdd] at h_jk ⊢
  rw [← h_jk]
  let a := outer my mx j k
  let b := VyxS j k
  let c := mMul C (trp (mAdd (outer mx mx) VxS)) j k
  let d := mMul C (trp (mAdd (outer mx mx) VxMF)) j k
  change ((a + b) - c) - (a - d) = b - (c - d)
  rw [CommRing.sub_eq_add_neg (a + b) c, CommRing.sub_eq_add_neg ((a + b) + (-c)) (a - d),
      neg_sub, CommRing.add_assoc (a + b) (-c) ((-a) + d),
      CommRing.add_comm a b, CommRing.add_assoc b a _,
      ← CommRing.add_assoc (-c) (-a) d, CommRing.add_comm (-c) (-a),
      CommRing.add_assoc (-a) (-c) d, ← CommRing.add_assoc a (-a) ((-c) + d),
      add_neg, CommRing.zero_add, ← neg_sub c d, ← CommRing.sub_eq_add_neg]

/-! ### Exact Kronecker Specialization (`K = reshape(θ)`, `dθ = dx * dy`) -/

theorem pair_idx_lt {dx dy : Nat} (k : Fin dx) (i : Fin dy) : k.val * dy + i.val < dx * dy := by
  have h1 : k.val * dy + i.val < k.val * dy + dy := Nat.add_lt_add_left i.isLt (k.val * dy)
  have h2 : k.val * dy + dy = (k.val + 1) * dy := by rw [Nat.succ_mul]
  have h3 : (k.val + 1) * dy ≤ dx * dy := Nat.mul_le_mul_right dy (Nat.succ_le_of_lt k.isLt)
  exact Nat.lt_of_lt_of_le (h2 ▸ h1) h3

/-- Column-major vectorization index `(k, i) ↦ k * dy + i ∈ Fin (dx * dy)`. -/
def vecIdx {dx dy : Nat} (k : Fin dx) (i : Fin dy) : Fin (dx * dy) :=
  ⟨k.val * dy + i.val, pair_idx_lt k i⟩

theorem vecIdx_inj {dx dy : Nat} (k1 k2 : Fin dx) (i1 i2 : Fin dy)
    (h : vecIdx k1 i1 = vecIdx k2 i2) : k1 = k2 ∧ i1 = i2 := by
  have hv : k1.val * dy + i1.val = k2.val * dy + i2.val := congrArg Fin.val h
  have hk : k1.val = k2.val := by
    by_cases hlt : k1.val < k2.val
    · have hle : (k1.val + 1) * dy ≤ k2.val * dy := Nat.mul_le_mul_right dy (Nat.succ_le_of_lt hlt)
      rw [Nat.succ_mul] at hle
      have hstrict : k1.val * dy + i1.val < k2.val * dy + i2.val :=
        Nat.lt_of_lt_of_le (Nat.add_lt_add_left i1.isLt _) (Nat.le_trans hle (Nat.le_add_right _ _))
      exact False.elim (Nat.ne_of_lt hstrict hv)
    · by_cases hgt : k2.val < k1.val
      · have hle : (k2.val + 1) * dy ≤ k1.val * dy := Nat.mul_le_mul_right dy (Nat.succ_le_of_lt hgt)
        rw [Nat.succ_mul] at hle
        have hstrict : k2.val * dy + i2.val < k1.val * dy + i1.val :=
          Nat.lt_of_lt_of_le (Nat.add_lt_add_left i2.isLt _) (Nat.le_trans hle (Nat.le_add_right _ _))
        exact False.elim (Nat.ne_of_lt hstrict hv.symm)
      · omega
  have hi : i1.val = i2.val := by rw [hk] at hv; omega
  exact ⟨Fin.ext hk, Fin.ext hi⟩

/-- Row Jacobians for rectangular matrix reshape `K_{i,k} = θ_{vecIdx k i}`. -/
def reshapeF (dy dx : Nat) : Fin dy → Mat dx (dx * dy) R :=
  fun i k p => if p = vecIdx k i then 1 else 0

theorem reshapeF_eval {dy dx : Nat} (i i0 : Fin dy) (k k0 : Fin dx) :
    (reshapeF dy dx i k (vecIdx k0 i0) : R) =
    (if i = i0 then (1 : R) else 0) * (if k = k0 then (1 : R) else 0) := by
  simp only [reshapeF]
  by_cases hi : i = i0
  · subst hi
    by_cases hk : k = k0
    · subst hk
      simp only [↓reduceIte, CommRing.one_mul]
    · have hne : vecIdx k0 i ≠ vecIdx k i :=
        fun heq => hk (vecIdx_inj k0 k i i heq).1.symm
      simp only [hne, hk, ↓reduceIte, mul_zero]
  · have hne : vecIdx k0 i0 ≠ vecIdx k i :=
      fun heq => hi (vecIdx_inj k0 k i0 i heq).2.symm
    simp only [hne, hi, ↓reduceIte, zero_mul]

/-- Proposition 2e (Exact Kronecker Precision Gap):
`R_θ^S - R_θ^MF = (V_x^S - V_x^MF) ⊗ W`, verified at every column-major entry `(vecIdx k0 i0, vecIdx l0 j0)`. -/
theorem factorization_gap_kronecker_R {dy dx : Nat} (W : Mat dy dy R)
    (VxS VxMF : Mat dx dx R) (mx : Vec dx R) (k0 l0 : Fin dx) (i0 j0 : Fin dy) :
    mSub (paramPrecision W (mAdd (outer mx mx) VxS) (reshapeF dy dx))
         (paramPrecision W (mAdd (outer mx mx) VxMF) (reshapeF dy dx))
         (vecIdx k0 i0) (vecIdx l0 j0) =
    mSub VxS VxMF k0 l0 * W i0 j0 := by
  rw [factorization_gap_R]
  simp only [paramPrecision]
  have h_collapse : ∀ i j : Fin dy,
      mMul (mMul (trp (reshapeF dy dx i)) (mSub VxS VxMF)) (reshapeF dy dx j) (vecIdx k0 i0) (vecIdx l0 j0) =
      (if i = i0 then (1 : R) else 0) * ((if j = j0 then (1 : R) else 0) * mSub VxS VxMF k0 l0) := by
    intro i j
    simp only [mMul, trp]
    have h1 : (fun l : Fin dx =>
                finSum dx (fun k => reshapeF dy dx i k (vecIdx k0 i0) * mSub VxS VxMF k l) *
                reshapeF dy dx j l (vecIdx l0 j0)) =
              (fun l : Fin dx =>
                (if l = l0 then (1 : R) else 0) *
                ((if i = i0 then (1 : R) else 0) * ((if j = j0 then (1 : R) else 0) * mSub VxS VxMF k0 l))) := by
      funext l
      have hk : (fun k : Fin dx => reshapeF dy dx i k (vecIdx k0 i0) * mSub VxS VxMF k l) =
                (fun k : Fin dx => (if k = k0 then (1 : R) else 0) *
                  ((if i = i0 then (1 : R) else 0) * mSub VxS VxMF k l)) := by
        funext k
        rw [reshapeF_eval i i0 k k0]
        rw [CommRing.mul_comm (if i = i0 then (1 : R) else 0) (if k = k0 then (1 : R) else 0),
            CommRing.mul_assoc]
      rw [hk, finSum_ite_eq k0, reshapeF_eval j j0 l l0]
      rw [CommRing.mul_comm ((if i = i0 then (1 : R) else 0) * mSub VxS VxMF k0 l) _,
          CommRing.mul_comm (if j = j0 then (1 : R) else 0) (if l = l0 then (1 : R) else 0),
          CommRing.mul_assoc (if l = l0 then (1 : R) else 0),
          ← CommRing.mul_assoc (if j = j0 then (1 : R) else 0) (if i = i0 then (1 : R) else 0) _,
          CommRing.mul_comm (if j = j0 then (1 : R) else 0) (if i = i0 then (1 : R) else 0),
          CommRing.mul_assoc (if i = i0 then (1 : R) else 0)]
    rw [h1, finSum_ite_eq l0]
  have hi : (fun i : Fin dy => finSum dy (fun j =>
      W i j * mMul (mMul (trp (reshapeF dy dx i)) (mSub VxS VxMF)) (reshapeF dy dx j) (vecIdx k0 i0) (vecIdx l0 j0))) =
      (fun i : Fin dy => (if i = i0 then (1 : R) else 0) * (W i j0 * mSub VxS VxMF k0 l0)) := by
    funext i
    have hj : (fun j : Fin dy => W i j * mMul (mMul (trp (reshapeF dy dx i)) (mSub VxS VxMF)) (reshapeF dy dx j) (vecIdx k0 i0) (vecIdx l0 j0)) =
              (fun j : Fin dy => (if j = j0 then (1 : R) else 0) * ((if i = i0 then (1 : R) else 0) * (W i j * mSub VxS VxMF k0 l0))) := by
      funext j
      rw [h_collapse i j]
      rw [← CommRing.mul_assoc (W i j) (if i = i0 then (1 : R) else 0) _,
          CommRing.mul_comm (W i j) (if i = i0 then (1 : R) else 0),
          CommRing.mul_assoc (if i = i0 then (1 : R) else 0) (W i j) _,
          ← CommRing.mul_assoc (W i j) (if j = j0 then (1 : R) else 0) _,
          CommRing.mul_comm (W i j) (if j = j0 then (1 : R) else 0),
          CommRing.mul_assoc (if j = j0 then (1 : R) else 0),
          ← CommRing.mul_assoc (if i = i0 then (1 : R) else 0) (if j = j0 then (1 : R) else 0) _,
          CommRing.mul_comm (if i = i0 then (1 : R) else 0) (if j = j0 then (1 : R) else 0),
          CommRing.mul_assoc (if j = j0 then (1 : R) else 0)]
    rw [hj, finSum_ite_eq j0]
  rw [hi, finSum_ite_eq i0, CommRing.mul_comm]

/-- Proposition 2f (Exact Vectorized Cross-Covariance Natural-Mean Gap):
For linear reshape (`C = 0`), `η_θ^S - η_θ^MF = vec(W V_yx^S)` at every entry `vecIdx k0 i0`. -/
theorem factorization_gap_kronecker_eta {dy dx : Nat} (W : Mat dy dy R)
    (VxS VxMF : Mat dx dx R) (VyxS : Mat dy dx R) (my : Vec dy R) (mx : Vec dx R)
    (k0 : Fin dx) (i0 : Fin dy) :
    vSub (paramNatMean W (mAdd (outer mx mx) VxS) (mAdd (outer my mx) VyxS) (mZero dy dx) (reshapeF dy dx))
         (paramNatMean W (mAdd (outer mx mx) VxMF) (outer my mx) (mZero dy dx) (reshapeF dy dx))
         (vecIdx k0 i0) =
    mMul W VyxS i0 k0 := by
  rw [factorization_gap_eta]
  simp only [paramNatMean, mMul_zero_left]
  have hm0 : mSub VyxS (mZero dy dx) = VyxS := by funext j k; exact sub_zero _
  rw [hm0]
  have hi : (fun i : Fin dy => finSum dy (fun j =>
      W i j * finSum dx (fun k => reshapeF dy dx i k (vecIdx k0 i0) * VyxS j k))) =
      (fun i : Fin dy => (if i = i0 then (1 : R) else 0) * mMul W VyxS i k0) := by
    funext i
    have hj : (fun j : Fin dy => W i j * finSum dx (fun k => reshapeF dy dx i k (vecIdx k0 i0) * VyxS j k)) =
              (fun j : Fin dy => (if i = i0 then (1 : R) else 0) * (W i j * VyxS j k0)) := by
      funext j
      have hk : (fun k : Fin dx => reshapeF dy dx i k (vecIdx k0 i0) * VyxS j k) =
                (fun k : Fin dx => (if k = k0 then (1 : R) else 0) * ((if i = i0 then (1 : R) else 0) * VyxS j k)) := by
        funext k
        rw [reshapeF_eval i i0 k k0,
            CommRing.mul_comm (if i = i0 then (1 : R) else 0) (if k = k0 then (1 : R) else 0),
            CommRing.mul_assoc]
      rw [hk, finSum_ite_eq k0,
          ← CommRing.mul_assoc (W i j) (if i = i0 then (1 : R) else 0) _,
          CommRing.mul_comm (W i j) (if i = i0 then (1 : R) else 0),
          CommRing.mul_assoc]
    rw [hj, ← finSum_mul_left]
    rfl
  rw [hi, finSum_ite_eq i0]

end Proposition2

/-! ## 4. Linear-Response Missing-Information Calibration (Proposition 3) -/

section Proposition3
variable {R : Type u} [CommRing R]

/-- Proposition 3a: Unique fixed-point sensitivity solution `(I - J) S = V_c ⟹ S = (I - J)⁻¹ V_c`. -/
theorem linear_response_unique {dθ : Nat} (J Linv S Vc : Mat dθ dθ R)
    (hLinv : mMul Linv (mSub (mEye dθ) J) = mEye dθ)
    (hEq : mMul (mSub (mEye dθ) J) S = Vc) :
    S = mMul Linv Vc := by
  calc S = mMul (mEye dθ) S := (mEye_mul S).symm
    _ = mMul (mMul Linv (mSub (mEye dθ) J)) S := by rw [hLinv]
    _ = mMul Linv (mMul (mSub (mEye dθ) J) S) := mMul_assoc _ _ _
    _ = mMul Linv Vc := by rw [hEq]

/-- Proposition 3b (Exact Block-Gaussian Schur-Complement Recovery):
For any joint Gaussian precision `[[R_ss, -R_sθ], [-R_θs, R_θθ]]`, let `V_c = R_θθ⁻¹` be the
complete-data VMP covariance, `V_ss = R_ss⁻¹`, and `J = V_c R_θs V_ss R_sθ` be the one-cycle
VMP fixed-point Jacobian. Then any exact Schur-complement marginal posterior covariance `V_marg`
satisfying `(R_θθ - R_θs V_ss R_sθ) V_marg = I` obeys `(I - J) V_marg = V_c` (hence `V_LR = V_marg`). -/
theorem linear_response_recovers_exact_schur {ds dθ : Nat}
    (Vss : Mat ds ds R) (Rsθ : Mat ds dθ R) (Rθs : Mat dθ ds R)
    (Rθθ Vc Vmarg : Mat dθ dθ R)
    (hVc : mMul Vc Rθθ = mEye dθ)
    (hSchur : mMul (mSub Rθθ (mMul (mMul Rθs Vss) Rsθ)) Vmarg = mEye dθ) :
    let J := mMul (mMul (mMul Vc Rθs) Vss) Rsθ
    mMul (mSub (mEye dθ) J) Vmarg = Vc := by
  intro J
  have h_fac : mSub (mEye dθ) J = mMul Vc (mSub Rθθ (mMul (mMul Rθs Vss) Rsθ)) := by
    simp only [J]
    rw [mMul_sub_right, hVc, ← mMul_assoc Vc (mMul Rθs Vss) Rsθ, ← mMul_assoc Vc Rθs Vss]
  rw [h_fac, mMul_assoc, hSchur, mul_mEye]

/-- Proposition 3c (Jacobian Perturbation Identity):
If `(I - J) V = V_c` and `(I - (J + ΔJ)) V' = V_c`, then `(I - (J + ΔJ)) (V' - V) = ΔJ V`. -/
theorem linear_response_perturbation {dθ : Nat} (J dJ V V' Vc : Mat dθ dθ R)
    (hV  : mMul (mSub (mEye dθ) J) V = Vc)
    (hV' : mMul (mSub (mEye dθ) (mAdd J dJ)) V' = Vc) :
    mMul (mSub (mEye dθ) (mAdd J dJ)) (mSub V' V) = mMul dJ V := by
  rw [mMul_sub_right, hV']
  have h_split : mSub (mEye dθ) (mAdd J dJ) = mSub (mSub (mEye dθ) J) dJ := by
    funext i j; exact sub_sub_eq_sub_add _ _ _
  rw [h_split, mMul_sub_left, hV, mSub_sub_self_cancel]

end Proposition3

/-! ## 5. Value-Convolved Backward Control Messages & Epistemic Caution (Proposition 4) -/

section Proposition4
variable {R : Type u} [CommRing R]

/-- Value-convolved backward covariance `Σ_t + V_{t+1}^←`. -/
def convolvedBackwardCov {ds : Nat} (Sigma Vnext : Mat ds ds R) : Mat ds ds R :=
  mAdd Sigma Vnext

/-- Proposition 4a (Zero-Noise Well-Posedness):
In the deterministic-plant limit `Σ_t = 0`, the convolved covariance equals `V_{t+1}^←`, remaining
strictly positive definite whenever the backward cost-to-go covariance `V_{t+1}^←` is nonsingular. -/
theorem value_convolved_zero_noise {ds : Nat} (Vnext : Mat ds ds R) :
    convolvedBackwardCov (mZero ds ds) Vnext = Vnext :=
  mZero_add Vnext

/-- Certainty-equivalent backward action curvature `J_uu^CE = R_u + B̄ᵀ Ω_t B̄`. -/
def actionCurvatureCE {ds du : Nat} (Ru : Mat du du R) (B : Mat ds du R)
    (Omega : Mat ds ds R) : Mat du du R :=
  mAdd Ru (mMul (mMul (trp B) Omega) B)

/-- Uncertainty-aware backward action curvature `J_uu^unc = R_u + B̄ᵀ Ω_t B̄ + U_uu(Ω_t, V_θ)`. -/
def actionCurvatureUnc {ds du dθ : Nat} (Ru : Mat du du R) (B : Mat ds du R)
    (Omega : Mat ds ds R) (Vθ : Mat dθ dθ R) (Fu : Fin ds → Mat du dθ R) : Mat du du R :=
  mAdd (actionCurvatureCE Ru B Omega) (inputContraction Omega Vθ Fu)

/-- Proposition 4b: Exact epistemic action-curvature gap `J_uu^unc - J_uu^CE = U_uu(Ω_t, V_θ)`. -/
theorem epistemic_caution_gap {ds du dθ : Nat} (Ru : Mat du du R) (B : Mat ds du R)
    (Omega : Mat ds ds R) (Vθ : Mat dθ dθ R) (Fu : Fin ds → Mat du dθ R) :
    mSub (actionCurvatureUnc Ru B Omega Vθ Fu) (actionCurvatureCE Ru B Omega) =
    inputContraction Omega Vθ Fu :=
  mAdd_sub_cancel_left _ _

/-- Proposition 4c: Symmetry of uncertainty-aware action curvature. -/
theorem epistemic_caution_isSymm {ds du dθ : Nat} (Ru : Mat du du R) (B : Mat ds du R)
    (Omega : Mat ds ds R) (Vθ : Mat dθ dθ R) (Fu : Fin ds → Mat du dθ R)
    (hRu : IsSymm Ru) (hOm : IsSymm Omega) (hV : IsSymm Vθ) :
    IsSymm (actionCurvatureUnc Ru B Omega Vθ Fu) := by
  simp only [IsSymm, actionCurvatureUnc, actionCurvatureCE, trp_add, trp_mul, trp_trp]
  have hB : mMul (trp B) (mMul (trp Omega) B) = mMul (mMul (trp B) Omega) B := by
    rw [hOm, mMul_assoc]
  have hU : trp (inputContraction Omega Vθ Fu) = inputContraction Omega Vθ Fu :=
    U_isSymm Omega Vθ Fu hOm hV
  rw [hRu, hB, hU]

/-- Proposition 4d: Positive semidefiniteness of the epistemic caution term `J_uu^unc - J_uu^CE ⪰ 0`. -/
theorem epistemic_caution_isPSD {R : Type u} [OrderedCommRing R] {ds du dθ kw kth : Nat}
    (Ru : Mat du du R) (B : Mat ds du R)
    (Lw : Mat ds kw R) (Lth : Mat dθ kth R) (Fu : Fin ds → Mat du dθ R) :
    IsPSD (mSub (actionCurvatureUnc Ru B (mMul Lw (trp Lw)) (mMul Lth (trp Lth)) Fu)
                (actionCurvatureCE Ru B (mMul Lw (trp Lw)))) := by
  rw [epistemic_caution_gap]
  exact U_isPSD_factorized Lw Lth Fu

/-- Proposition 4e (Loewner Dominance of Epistemic Action Curvature):
`uᵀ J_uu^CE u ≤ uᵀ J_uu^unc u` for all action vectors `u ∈ R^du`. -/
theorem epistemic_caution_dominates {R : Type u} [OrderedCommRing R] {ds du dθ kw kth : Nat}
    (Ru : Mat du du R) (B : Mat ds du R)
    (Lw : Mat ds kw R) (Lth : Mat dθ kth R) (Fu : Fin ds → Mat du dθ R) (u : Vec du R) :
    quadForm u (actionCurvatureCE Ru B (mMul Lw (trp Lw))) ≤
    quadForm u (actionCurvatureUnc Ru B (mMul Lw (trp Lw)) (mMul Lth (trp Lth)) Fu) := by
  simp only [actionCurvatureUnc]
  rw [quadForm_add]
  have h_nonneg : (0 : R) ≤ quadForm u (inputContraction (mMul Lw (trp Lw)) (mMul Lth (trp Lth)) Fu) :=
    U_isPSD_factorized Lw Lth Fu u
  have h_le := OrderedCommRing.add_le_add
    (quadForm u (actionCurvatureCE Ru B (mMul Lw (trp Lw))))
    (quadForm u (actionCurvatureCE Ru B (mMul Lw (trp Lw))))
    0
    (quadForm u (inputContraction (mMul Lw (trp Lw)) (mMul Lth (trp Lth)) Fu))
    (OrderedCommRing.le_refl _)
    h_nonneg
  rw [CommRing.add_zero] at h_le
  exact h_le

/-- Proposition 4f (Certainty-Equivalence Limit):
When parameter covariance vanishes (`V_θ = 0`), uncertainty-aware control reduces identically
to certainty-equivalent control (`J_uu^unc = J_uu^CE`). -/
theorem epistemic_caution_vanishes_at_certainty {ds du dθ : Nat}
    (Ru : Mat du du R) (B : Mat ds du R) (Omega : Mat ds ds R) (Fu : Fin ds → Mat du dθ R) :
    actionCurvatureUnc Ru B Omega (mZero dθ dθ) Fu = actionCurvatureCE Ru B Omega := by
  simp only [actionCurvatureUnc, inputContraction_zero_V, mAdd_zero]

end Proposition4

/-! ## 6. Concrete Inhabitation Witness (`OrderedCommRing Int`) -/

section ConcreteWitness

instance : CommRing Int where
  add_assoc := Int.add_assoc
  add_comm  := Int.add_comm
  zero_add  := Int.zero_add
  add_zero  := Int.add_zero
  neg_add   := Int.add_left_neg
  sub_eq_add_neg := fun _ _ => Int.sub_eq_add_neg
  mul_assoc := Int.mul_assoc
  mul_comm  := Int.mul_comm
  one_mul   := Int.one_mul
  mul_one   := Int.mul_one
  left_distrib  := Int.mul_add
  right_distrib := Int.add_mul

private theorem int_sq_nonneg (a : Int) : (0 : Int) ≤ a * a := by
  by_cases h : (0 : Int) ≤ a
  · exact Int.mul_nonneg h h
  · have hneg : (0 : Int) ≤ -a := by omega
    have hmul : (0 : Int) ≤ (-a) * (-a) := Int.mul_nonneg hneg hneg
    rw [Int.neg_mul_neg] at hmul
    exact hmul

instance : OrderedCommRing Int where
  le_refl    := Int.le_refl
  le_trans   := fun _ _ _ => Int.le_trans
  add_le_add := fun _ _ _ _ => Int.add_le_add
  sq_nonneg  := int_sq_nonneg

/-- Concrete end-to-end instantiation check confirming non-vacuity of the algebraic hierarchy. -/
theorem witness_U_psd_int (Lw : Mat 2 2 Int) (Lth : Mat 6 3 Int)
    (F : Fin 2 → Mat 3 6 Int) (v : Vec 3 Int) :
    (0 : Int) ≤ quadForm v (inputContraction (mMul Lw (trp Lw)) (mMul Lth (trp Lth)) F) :=
  U_isPSD_factorized Lw Lth F v

end ConcreteWitness

end CTransition
