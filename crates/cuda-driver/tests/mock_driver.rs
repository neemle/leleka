#![cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]

use leleka_cuda_driver::Driver;
use std::{fs, path::PathBuf, process::Command};

#[path = "mock_driver/isolated_cpu_elf_matrix.rs"]
mod isolated_cpu_elf_matrix;

#[path = "mock_driver/trace.rs"]
mod trace;
use trace::bootstrap_child;
use trace::bootstrap_load_failure;
use trace::cuda_errors;
use trace::run_fixture_case;
use trace::trace;
use trace::valid_context_trace;
#[path = "mock_driver/bootstrap_copies.rs"]
mod bootstrap_copies;
use bootstrap_copies::bootstrap_close;
use bootstrap_copies::bootstrap_copies;
use bootstrap_copies::bootstrap_copy_trace;
use bootstrap_copies::bootstrap_final_trace;
use bootstrap_copies::bootstrap_release;
use bootstrap_copies::vector_call;
use bootstrap_copies::vector_child;
#[path = "mock_driver/vector_bounds.rs"]
mod vector_bounds;
use vector_bounds::vector_bounds;
use vector_bounds::vector_close;
use vector_bounds::vector_error;
use vector_bounds::vector_poison_refusals;
use vector_bounds::vector_success;
use vector_bounds::vector_trace;
#[path = "mock_driver/vector_module_context_trace.rs"]
mod vector_module_context_trace;
use vector_module_context_trace::check_f32_output;
use vector_module_context_trace::f32_bytes;
use vector_module_context_trace::matvec_arithmetic;
use vector_module_context_trace::matvec_call;
use vector_module_context_trace::matvec_child;
use vector_module_context_trace::matvec_oracle;
use vector_module_context_trace::vector_module_context_trace;
#[path = "mock_driver/check_matvec_lengths.rs"]
mod check_matvec_lengths;
use check_matvec_lengths::check_matvec_close;
use check_matvec_lengths::check_matvec_error;
use check_matvec_lengths::check_matvec_lengths;
use check_matvec_lengths::check_matvec_trace;
use check_matvec_lengths::check_poison_trace;
use check_matvec_lengths::matvec_poison_refusals;
use check_matvec_lengths::matvec_success;
use check_matvec_lengths::release_poisoned_fixture;
#[path = "mock_driver/matvec_launch_count.rs"]
mod matvec_launch_count;
use matvec_launch_count::check_launch_sync;
use matvec_launch_count::check_matvec_both_cleanup;
use matvec_launch_count::check_matvec_geometry;
use matvec_launch_count::matvec_launch_count;

#[path = "mock_driver/row_types.rs"]
mod row_types;
use row_types::ARITHMETIC_FIXTURES;
use row_types::COPY_POISON;
use row_types::Row;
use row_types::SCENARIO_FAILURES;
use row_types::SCENARIOS;
use row_types::VECTOR_ERRORS;
use row_types::VECTOR_EXECUTION_FAILURES;
use row_types::VECTOR_POISON;
use row_types::VectorFixture;
use row_types::WRONG_POP;
#[path = "mock_driver/matvec_execution_failures_types.rs"]
mod matvec_execution_failures_types;
use matvec_execution_failures_types::MATVEC_ERRORS;
use matvec_execution_failures_types::MATVEC_EXECUTION_FAILURES;
use matvec_execution_failures_types::MATVEC_POISON;
use matvec_execution_failures_types::MatvecFixture;
