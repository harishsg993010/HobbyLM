//! hobby-det — a fully deterministic, integer-only CPU inference engine for the
//! HobbyLM sparse-MoE transformer.
//!
//! Between input token ids and i32 logits there is not one floating-point
//! operation: every matmul, RMSNorm, SiLU/SwiGLU, softmax, rotary embedding,
//! router sigmoid, top-k selection and residual add is exact integer
//! arithmetic on dyadic (`m / 2^k`) scales. Floats appear only in
//! [`prepare`] (the one-time offline float -> int artifact build) and in
//! analysis code that reads the integer logits back out.
//!
//! The point is determinism, not compression. The same artifact must produce
//! bit-identical logits regardless of:
//!
//! * repeated runs on the same machine,
//! * how many rayon threads are used (1 vs all cores),
//! * which dot-product kernel runs (scalar vs AVX2),
//! * how the prompt is split (one prefill, N chunks, or token-by-token decode),
//! * and what CPU/ISA it runs on.
//!
//! Floating-point inference guarantees none of these, because float addition
//! is not associative and every one of those knobs changes the summation
//! order. Integer addition is associative, so the arithmetic simply has no
//! freedom left to disagree.
//!
//! The extra twist versus a dense model: this is a Mixture-of-Experts network.
//! In float MoE, routing is a *discrete* function of noisy scores, so a
//! last-bit wobble does not perturb the output slightly — it swaps which
//! expert runs and changes the answer outright. See [`router`].

pub mod artifact;
pub mod bench;
pub mod dyadic;
pub mod gemm;
pub mod intmath;
pub mod model;
pub mod ops;
pub mod prepare;
pub mod router;
pub mod sha256;
pub mod synth;

pub use artifact::Artifact;
pub use gemm::Kernel;
pub use model::{DetModel, KvCache};

