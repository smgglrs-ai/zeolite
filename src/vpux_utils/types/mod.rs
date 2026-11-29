//! core/type/* — the software float types
//! (float16.cpp:31-192, bfloat16.cpp:31-94, float8_e4m3.cpp:19-150,
//! float8_e5m2.cpp:19-96, float8_e8m0.cpp:19-84, float4_e2m1.cpp:19-118).
//!
//! Every bit conversion is a line-for-line port of the C++ bit twiddling
//! (NOT a shortcut through half::f16 or Rust f32 ops) so the encodings are
//! pinned byte-exact against the C++.

pub mod bfloat16;
pub mod float16;
pub mod float4_e2m1;
pub mod float8_e4m3;
pub mod float8_e5m2;
pub mod float8_e8m0;
