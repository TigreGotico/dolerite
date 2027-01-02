# src/models/mladsa/mladsa.cmake - the MLA-DSA model library (DeepSeek V3.2 style) and its kernels and unit tests.
# Included from cmake/model_libs.cmake under `if(BASALT_MODEL_MLADSA)`.
add_library(model_mladsa STATIC src/models/mladsa/adapter.cpp src/models/mladsa/pack.cpp
                                src/models/mladsa/model.cpp src/models/mladsa/session.cpp
                                src/models/mladsa/session_head.cpp
                                src/models/mladsa/session_prompt.cpp
                                src/models/mladsa/kernels/mla.cu)
target_include_directories(model_mladsa PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(model_mladsa PUBLIC model tokenizer core kernels session_core expert_tier expert_prompt mmq ${_gpu_runtime_target} warnings)
if(BUILD_TESTING)
  # the mladsa kernels against double CPU references (GPU)
  add_executable(mladsa_parity tests/models/mladsa/mla_parity.cpp)
  target_include_directories(mladsa_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(mladsa_parity PRIVATE model_mladsa ${_gpu_runtime_target})
  basalt_gpu_test(NAME mladsa_parity COMMAND mladsa_parity)
  # the pack's logits for token ids (tests/models/gqamoe/logits.cpp)
  add_executable(mladsa_logits tests/models/gqamoe/logits.cpp)
  target_link_libraries(mladsa_logits PRIVATE models ${_gpu_runtime_target} warnings)
  basalt_embed_manifest(mladsa_logits)
  find_package(Python3 3.12 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    # a long prompt over a tiny pack (GPU; needs numpy, else skipped); llama.cpp's ggml, if found, adds the mixed types
    find_library(BASALT_TEST_GGML ggml-base)
    set(_ggml "")
    if(BASALT_TEST_GGML)
      set(_ggml --ggml-lib ${BASALT_TEST_GGML})
    endif()
    basalt_gpu_test(NAME mladsa_long_request
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/mladsa/long_request.py
                            $<TARGET_FILE:mladsa_logits> ${_ggml})
    basalt_gpu_test(NAME mladsa_penalty_request
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/mladsa/penalty_request.py
                            $<TARGET_FILE:penalty_window> $<TARGET_FILE:basalt>)
    set_tests_properties(mladsa_long_request mladsa_penalty_request PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
  endif()
endif()
