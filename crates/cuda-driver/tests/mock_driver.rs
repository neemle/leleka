#![cfg(all(any(target_os = "linux", target_os = "windows"), target_pointer_width = "64"))]

use leleka_cuda_driver::Driver;
use std::{fs, path::PathBuf, process::Command};

#[path = "mock_driver/isolated_cpu_elf_matrix.rs"]
mod isolated_cpu_elf_matrix;

#[path = "mock_driver/trace_fn.rs"]
mod trace_fn;
#[allow(unused_imports)]
use trace_fn::bootstrap_allocation_bounds;
#[allow(unused_imports)]
use trace_fn::bootstrap_buffer_bounds;
#[allow(unused_imports)]
use trace_fn::bootstrap_buffer_path;
#[allow(unused_imports)]
use trace_fn::bootstrap_child;
#[allow(unused_imports)]
use trace_fn::bootstrap_create;
#[allow(unused_imports)]
use trace_fn::bootstrap_early_fault;
#[allow(unused_imports)]
use trace_fn::bootstrap_load_failure;
#[allow(unused_imports)]
use trace_fn::configure_faults;
#[allow(unused_imports)]
use trace_fn::cuda_errors;
#[allow(unused_imports)]
use trace_fn::run_fixture_case;
#[allow(unused_imports)]
use trace_fn::scenario_command;
#[allow(unused_imports)]
use trace_fn::scenario_failure;
#[allow(unused_imports)]
use trace_fn::trace;
#[allow(unused_imports)]
use trace_fn::valid_context_trace;
#[path = "mock_driver/bootstrap_copies_fn.rs"]
mod bootstrap_copies_fn;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_close;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_copies;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_copy_errors;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_copy_trace;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_dtoh_fault;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_failed_copy_sync;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_final_trace;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_htod_fault;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_pending_trace;
#[allow(unused_imports)]
use bootstrap_copies_fn::bootstrap_release;
#[allow(unused_imports)]
use bootstrap_copies_fn::vector_call;
#[allow(unused_imports)]
use bootstrap_copies_fn::vector_child;
#[allow(unused_imports)]
use bootstrap_copies_fn::vector_count;
#[allow(unused_imports)]
use bootstrap_copies_fn::vector_fixture;
#[path = "mock_driver/vector_bounds_fn.rs"]
mod vector_bounds_fn;
#[allow(unused_imports)]
use vector_bounds_fn::vector_bounds;
#[allow(unused_imports)]
use vector_bounds_fn::vector_cache_trace;
#[allow(unused_imports)]
use vector_bounds_fn::vector_close;
#[allow(unused_imports)]
use vector_bounds_fn::vector_error;
#[allow(unused_imports)]
use vector_bounds_fn::vector_expected;
#[allow(unused_imports)]
use vector_bounds_fn::vector_fault_trace;
#[allow(unused_imports)]
use vector_bounds_fn::vector_launch_sync;
#[allow(unused_imports)]
use vector_bounds_fn::vector_poison_refusals;
#[allow(unused_imports)]
use vector_bounds_fn::vector_second_context;
#[allow(unused_imports)]
use vector_bounds_fn::vector_success;
#[allow(unused_imports)]
use vector_bounds_fn::vector_successful_cache_trace;
#[allow(unused_imports)]
use vector_bounds_fn::vector_trace;
#[path = "mock_driver/vector_module_context_trace_fn.rs"]
mod vector_module_context_trace_fn;
#[allow(unused_imports)]
use vector_module_context_trace_fn::check_arithmetic_fixture;
#[allow(unused_imports)]
use vector_module_context_trace_fn::check_f32_output;
#[allow(unused_imports)]
use vector_module_context_trace_fn::check_matvec_dimensions;
#[allow(unused_imports)]
use vector_module_context_trace_fn::check_matvec_foreign;
#[allow(unused_imports)]
use vector_module_context_trace_fn::f32_bytes;
#[allow(unused_imports)]
use vector_module_context_trace_fn::matvec_arithmetic;
#[allow(unused_imports)]
use vector_module_context_trace_fn::matvec_bounds;
#[allow(unused_imports)]
use vector_module_context_trace_fn::matvec_call;
#[allow(unused_imports)]
use vector_module_context_trace_fn::matvec_child;
#[allow(unused_imports)]
use vector_module_context_trace_fn::matvec_fixture;
#[allow(unused_imports)]
use vector_module_context_trace_fn::matvec_oracle;
#[allow(unused_imports)]
use vector_module_context_trace_fn::matvec_rows;
#[allow(unused_imports)]
use vector_module_context_trace_fn::rounded_add;
#[allow(unused_imports)]
use vector_module_context_trace_fn::rounded_product;
#[allow(unused_imports)]
use vector_module_context_trace_fn::vector_module_context_trace;
#[path = "mock_driver/check_matvec_lengths_fn.rs"]
mod check_matvec_lengths_fn;
#[allow(unused_imports)]
use check_matvec_lengths_fn::check_matvec_bad_length;
#[allow(unused_imports)]
use check_matvec_lengths_fn::check_matvec_cache_trace;
#[allow(unused_imports)]
use check_matvec_lengths_fn::check_matvec_close;
#[allow(unused_imports)]
use check_matvec_lengths_fn::check_matvec_error;
#[allow(unused_imports)]
use check_matvec_lengths_fn::check_matvec_lengths;
#[allow(unused_imports)]
use check_matvec_lengths_fn::check_matvec_trace;
#[allow(unused_imports)]
use check_matvec_lengths_fn::check_poison_trace;
#[allow(unused_imports)]
use check_matvec_lengths_fn::matvec_interleave;
#[allow(unused_imports)]
use check_matvec_lengths_fn::matvec_poison_refusals;
#[allow(unused_imports)]
use check_matvec_lengths_fn::matvec_second_context;
#[allow(unused_imports)]
use check_matvec_lengths_fn::matvec_success;
#[allow(unused_imports)]
use check_matvec_lengths_fn::release_poisoned_fixture;
#[path = "mock_driver/matvec_launch_count_fn.rs"]
mod matvec_launch_count_fn;
#[allow(unused_imports)]
use matvec_launch_count_fn::check_launch_sync;
#[allow(unused_imports)]
use matvec_launch_count_fn::check_matvec_both_cleanup;
#[allow(unused_imports)]
use matvec_launch_count_fn::check_matvec_geometry;
#[allow(unused_imports)]
use matvec_launch_count_fn::matvec_launch_count;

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
