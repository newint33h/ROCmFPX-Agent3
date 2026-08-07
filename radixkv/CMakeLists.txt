llama_add_compile_flags()

add_library(radixkv STATIC
    radix_forest.h
    radix_forest.cpp
    state_store.h
    state_store.cpp
    radix_cache.h
    radix_cache.cpp
    radix_scheduler.h
    radix_scheduler.cpp
)

target_include_directories(radixkv PUBLIC .)
# radix_cache.cpp needs llama-kv-cache.h, an internal (non-installed) llama header.
target_include_directories(radixkv PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(radixkv PUBLIC llama)
target_compile_features(radixkv PRIVATE cxx_std_17)

if (BUILD_SHARED_LIBS)
    set_target_properties(radixkv PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
