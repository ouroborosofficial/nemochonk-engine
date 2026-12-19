# src/models/nemochonk/nemochonk.cmake - the NemoChonk model library and its host tests.
# Included from cmake/model_libs.cmake under `if(BASALT_MODEL_NEMOCHONK)`.
#
# The forward path is the width-one serial integration of the validated kernel lanes: K1 GDP (gdp_decode.cu),
# K2 experts (expert_ffn.cu), K3 DSA (dsa_decode.cu), K5 router (router.cu), K6 dense FFN/GEMV (dense_ffn.cu),
# K7 embed/head (embed_head.cu) plus the small glue of nemochonk_ops.cu (wide-residual reads/writes, indexer
# quantization, cache writes).  K4 is not a separate artifact here: its read/write rounding contract is the
# glue's, documented in include/basalt/models/nemochonk/wide_residual.hpp.

add_library(nemochonk_kernels STATIC
    src/models/nemochonk/kernels/nemochonk_ops.cu
    src/models/nemochonk/kernels/gdp_decode.cu
    src/models/nemochonk/kernels/dsa_decode.cu
    src/models/nemochonk/kernels/expert_ffn.cu
    src/models/nemochonk/kernels/router.cu
    src/models/nemochonk/kernels/dense_ffn.cu
    src/models/nemochonk/kernels/embed_head.cu
)
target_include_directories(nemochonk_kernels
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(nemochonk_kernels PUBLIC ${_gpu_runtime_target})

add_library(model_nemochonk STATIC
    src/models/nemochonk/adapter.cpp
    src/models/nemochonk/pretok_tekken.cpp
    src/models/nemochonk/graph.cpp
    src/models/nemochonk/forward_plan.cpp
    src/models/nemochonk/pack.cpp
    src/models/nemochonk/model.cpp
    src/models/nemochonk/expert_stream.cpp
    src/models/nemochonk/cpu_moe.cpp
    src/models/nemochonk/memory_plan.cpp
    src/models/nemochonk/session.cpp
    src/models/nemochonk/session_forward.cpp
    src/models/nemochonk/session_mtp.cpp
    src/models/nemochonk/session_vision.cpp
)
target_include_directories(model_nemochonk
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
    PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer
)
target_link_libraries(model_nemochonk PUBLIC
    model
    tokenizer
    model_file
    nemochonk_kernels
    kernels
    kernels_cpu
    mmq
    core
    vision_cuda
    ${_gpu_runtime_target}
)

if(BUILD_TESTING)
    # the hybrid-pattern parse, the per-block tensor inventory against the converter's census, and the forward
    # plan's op sequence (no GPU)
    add_executable(nemochonk_graph_test
        src/models/nemochonk/graph_test.cpp
        src/models/nemochonk/graph.cpp
        src/models/nemochonk/forward_plan.cpp
    )
    target_include_directories(nemochonk_graph_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    basalt_cpu_test(NAME nemochonk_graph COMMAND nemochonk_graph_test)

    # the tekken pre-tokenizer against the regex's documented behaviors (no GPU)
    add_executable(nemochonk_pretok_test
        src/models/nemochonk/pretok_test.cpp
        src/models/nemochonk/pretok_tekken.cpp
    )
    target_include_directories(nemochonk_pretok_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(nemochonk_pretok_test PRIVATE tokenizer)
    basalt_cpu_test(NAME nemochonk_pretok COMMAND nemochonk_pretok_test)

    # the pack meta of the real converted pack, when NEMOCHONK_PACK points at one (no GPU: header, meta and
    # layout sections only)
    add_executable(nemochonk_pack_test
        src/models/nemochonk/pack_test.cpp
        src/models/nemochonk/graph.cpp
        src/models/nemochonk/pack.cpp
    )
    target_include_directories(nemochonk_pack_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(nemochonk_pack_test PRIVATE model_file platform)
    basalt_cpu_test(NAME nemochonk_pack COMMAND nemochonk_pack_test)
endif()
