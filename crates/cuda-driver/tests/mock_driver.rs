#![cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]

use leleka_cuda_driver::Driver;
use std::{fs, path::PathBuf, process::Command};

#[path = "mock_driver/isolated_cpu_elf_matrix.rs"]
mod isolated_cpu_elf_matrix;

#[path = "mock_driver/trace.rs"]
mod trace;
#[allow(unused_imports)]
use trace::bootstrap_allocation_bounds;
#[allow(unused_imports)]
use trace::bootstrap_buffer_bounds;
#[allow(unused_imports)]
use trace::bootstrap_buffer_path;
#[allow(unused_imports)]
use trace::bootstrap_child;
#[allow(unused_imports)]
use trace::bootstrap_create;
#[allow(unused_imports)]
use trace::bootstrap_early_fault;
#[allow(unused_imports)]
use trace::bootstrap_load_failure;
#[allow(unused_imports)]
use trace::configure_faults;
#[allow(unused_imports)]
use trace::cuda_errors;
#[allow(unused_imports)]
use trace::run_fixture_case;
#[allow(unused_imports)]
use trace::scenario_command;
#[allow(unused_imports)]
use trace::scenario_failure;
#[allow(unused_imports)]
use trace::trace;
#[allow(unused_imports)]
use trace::valid_context_trace;
#[path = "mock_driver/bootstrap_copies.rs"]
mod bootstrap_copies;
#[allow(unused_imports)]
use bootstrap_copies::bootstrap_close;
#[allow(unused_imports)]
use bootstrap_copies::bootstrap_copies;
#[allow(unused_imports)]
use bootstrap_copies::bootstrap_copy_errors;
#[allow(unused_imports)]
use bootstrap_copies::bootstrap_copy_trace;
#[allow(unused_imports)]
use bootstrap_copies::bootstrap_dtoh_fault;
#[allow(unused_imports)]
use bootstrap_copies::bootstrap_failed_copy_sync;
#[allow(unused_imports)]
use bootstrap_copies::bootstrap_final_trace;
#[allow(unused_imports)]
use bootstrap_copies::bootstrap_htod_fault;
#[allow(unused_imports)]
use bootstrap_copies::bootstrap_pending_trace;
#[allow(unused_imports)]
use bootstrap_copies::bootstrap_release;
#[allow(unused_imports)]
use bootstrap_copies::vector_call;
#[allow(unused_imports)]
use bootstrap_copies::vector_child;
#[allow(unused_imports)]
use bootstrap_copies::vector_count;
#[allow(unused_imports)]
use bootstrap_copies::vector_fixture;
#[path = "mock_driver/vector_bounds.rs"]
mod vector_bounds;
#[allow(unused_imports)]
use vector_bounds::vector_bounds;
#[allow(unused_imports)]
use vector_bounds::vector_cache_trace;
#[allow(unused_imports)]
use vector_bounds::vector_close;
#[allow(unused_imports)]
use vector_bounds::vector_error;
#[allow(unused_imports)]
use vector_bounds::vector_expected;
#[allow(unused_imports)]
use vector_bounds::vector_fault_trace;
#[allow(unused_imports)]
use vector_bounds::vector_launch_sync;
#[allow(unused_imports)]
use vector_bounds::vector_poison_refusals;
#[allow(unused_imports)]
use vector_bounds::vector_second_context;
#[allow(unused_imports)]
use vector_bounds::vector_success;
#[allow(unused_imports)]
use vector_bounds::vector_successful_cache_trace;
#[allow(unused_imports)]
use vector_bounds::vector_trace;
#[path = "mock_driver/vector_module_context_trace.rs"]
mod vector_module_context_trace;
#[allow(unused_imports)]
use vector_module_context_trace::check_arithmetic_fixture;
#[allow(unused_imports)]
use vector_module_context_trace::check_f32_output;
#[allow(unused_imports)]
use vector_module_context_trace::check_matvec_dimensions;
#[allow(unused_imports)]
use vector_module_context_trace::check_matvec_foreign;
#[allow(unused_imports)]
use vector_module_context_trace::f32_bytes;
#[allow(unused_imports)]
use vector_module_context_trace::matvec_arithmetic;
#[allow(unused_imports)]
use vector_module_context_trace::matvec_bounds;
#[allow(unused_imports)]
use vector_module_context_trace::matvec_call;
#[allow(unused_imports)]
use vector_module_context_trace::matvec_child;
#[allow(unused_imports)]
use vector_module_context_trace::matvec_fixture;
#[allow(unused_imports)]
use vector_module_context_trace::matvec_oracle;
#[allow(unused_imports)]
use vector_module_context_trace::matvec_rows;
#[allow(unused_imports)]
use vector_module_context_trace::rounded_add;
#[allow(unused_imports)]
use vector_module_context_trace::rounded_product;
#[allow(unused_imports)]
use vector_module_context_trace::vector_module_context_trace;
#[path = "mock_driver/check_matvec_lengths.rs"]
mod check_matvec_lengths;
#[allow(unused_imports)]
use check_matvec_lengths::check_matvec_bad_length;
#[allow(unused_imports)]
use check_matvec_lengths::check_matvec_cache_trace;
#[allow(unused_imports)]
use check_matvec_lengths::check_matvec_close;
#[allow(unused_imports)]
use check_matvec_lengths::check_matvec_error;
#[allow(unused_imports)]
use check_matvec_lengths::check_matvec_lengths;
#[allow(unused_imports)]
use check_matvec_lengths::check_matvec_trace;
#[allow(unused_imports)]
use check_matvec_lengths::check_poison_trace;
#[allow(unused_imports)]
use check_matvec_lengths::matvec_interleave;
#[allow(unused_imports)]
use check_matvec_lengths::matvec_poison_refusals;
#[allow(unused_imports)]
use check_matvec_lengths::matvec_second_context;
#[allow(unused_imports)]
use check_matvec_lengths::matvec_success;
#[allow(unused_imports)]
use check_matvec_lengths::release_poisoned_fixture;
#[path = "mock_driver/matvec_launch_count.rs"]
mod matvec_launch_count;
#[allow(unused_imports)]
use matvec_launch_count::check_launch_sync;
#[allow(unused_imports)]
use matvec_launch_count::check_matvec_both_cleanup;
#[allow(unused_imports)]
use matvec_launch_count::check_matvec_geometry;
#[allow(unused_imports)]
use matvec_launch_count::matvec_launch_count;

#[path = "mock_driver/row_types.rs"]
mod row_types;
#[allow(unused_imports)]
use row_types::ARITHMETIC_FIXTURES;
#[allow(unused_imports)]
use row_types::COPY_POISON;
#[allow(unused_imports)]
use row_types::Row;
#[allow(unused_imports)]
use row_types::SCENARIO_FAILURES;
#[allow(unused_imports)]
use row_types::SCENARIOS;
#[allow(unused_imports)]
use row_types::VECTOR_ERRORS;
#[allow(unused_imports)]
use row_types::VECTOR_EXECUTION_FAILURES;
#[allow(unused_imports)]
use row_types::VECTOR_POISON;
#[allow(unused_imports)]
use row_types::VectorFixture;
#[allow(unused_imports)]
use row_types::WRONG_POP;
#[path = "mock_driver/matvec_execution_failures_types.rs"]
mod matvec_execution_failures_types;
#[allow(unused_imports)]
use matvec_execution_failures_types::MATVEC_ERRORS;
#[allow(unused_imports)]
use matvec_execution_failures_types::MATVEC_EXECUTION_FAILURES;
#[allow(unused_imports)]
use matvec_execution_failures_types::MATVEC_POISON;
#[allow(unused_imports)]
use matvec_execution_failures_types::MatvecFixture;
