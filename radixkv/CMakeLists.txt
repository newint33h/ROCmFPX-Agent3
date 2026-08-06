llama_add_compile_flags()

add_library(radixkv STATIC
    radix_forest.h
    radix_forest.cpp
)

target_include_directories(radixkv PUBLIC .)
target_link_libraries(radixkv PUBLIC llama)
target_compile_features(radixkv PRIVATE cxx_std_17)

if (BUILD_SHARED_LIBS)
    set_target_properties(radixkv PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
