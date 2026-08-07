llama_add_compile_flags()

set(TARGET radix-server)

add_executable(${TARGET} radix_server.cpp)

# needs llama-hparams.h/llama-kv-cache.h/llama-memory-hybrid.h/llama-model.h (internal llama headers)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(${TARGET} PRIVATE radixkv-http llama)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if (LLAMA_TESTS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
