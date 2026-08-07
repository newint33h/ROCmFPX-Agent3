llama_add_compile_flags()

add_library(radixkv-http STATIC
    radix_http.h
    radix_http.cpp
)

target_include_directories(radixkv-http PUBLIC .)
# radix_http.cpp needs llama-hparams.h/llama-model.h (internal llama headers,
# for the fragment byte-size estimate) and vendor/ (for <cpp-httplib/httplib.h>).
target_include_directories(radixkv-http PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/vendor)
target_link_libraries(radixkv-http PUBLIC radixkv llama-common cpp-httplib)
target_compile_features(radixkv-http PRIVATE cxx_std_17)

if (BUILD_SHARED_LIBS)
    set_target_properties(radixkv-http PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
