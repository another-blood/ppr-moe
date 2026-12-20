# PPR zero-model CTest regression suite (opt-in via -DPPR_BUILD_TESTS=ON; C++17 strict).
# All tests link directly against ppr-source and run cleanly without model weights or external test harnesses.

function(ppr_add_unit_test target src)
    add_executable(${target} ${src})
    target_link_libraries(${target} PRIVATE ppr-source)
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_definitions(${target} PRIVATE
        PPR_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    add_test(NAME ${target} COMMAND ${target})
endfunction()

ppr_add_unit_test(ppr_test_runtime_config         test_runtime_config.cpp)
ppr_add_unit_test(ppr_test_spec_and_batch_controls test_spec_and_batch_controls.cpp)
ppr_add_unit_test(ppr_test_kv_budget_and_elastic  test_kv_budget_and_elastic.cpp)
ppr_add_unit_test(ppr_test_kv_b3_and_spill        test_kv_b3_and_spill.cpp)
ppr_add_unit_test(ppr_test_streaming_kv           test_streaming_kv.cpp)
ppr_add_unit_test(ppr_test_aos_and_hotspot        test_aos_and_hotspot.cpp)
